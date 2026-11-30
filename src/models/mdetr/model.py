"""MDETR-style multi-view VQA (Kamath et al., 2021), with a classification head.

    8 views ── frozen DINOv2 ──► 8 x 256 patch tokens (384) ─► Linear+LN ─┐ + view, patch
                                                                          │   and modality
    question ── frozen BERT ──► L token embeddings (768) ───► Linear+LN ─┤   embeddings
                                                                          ▼
                              fusion encoder: self-attention over [image ; text]
                                         (padded text tokens masked)
                                                                          │ memory
    [ANSWER] query + object queries ──► decoder (self-attn, cross-attn) ──┘
                                                                          │
                       [ANSWER] output ──► LayerNorm + Linear ──► logits over every answer

Early fusion as in MDETR: image and text tokens attend to each other in every
encoder layer. Unlike MDETR there is no box/contrastive loss and no
answer-type heads: one linear layer classifies over the global answer
vocabulary. The object queries receive no direct supervision (kept for a
later detection loss); only the answer cross-entropy trains the model.
"""
import torch
from torch import nn
from torch.nn import functional as F

from ..blocks import AttentionBlock, CrossAttention, MLP, SelfAttention
from .config import MDETRConfig


class FeatureResizer(nn.Module):
    """MDETR's projection of a frozen encoder's features: Linear, LayerNorm, dropout."""

    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.ln(self.fc(x)))


class DecoderBlock(nn.Module):
    """Pre-LN DETR decoder layer: query self-attention, cross-attention to the memory, MLP."""

    def __init__(self, d_model, n_head, dropout):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.self_attn = SelfAttention(d_model, n_head)
        self.ln_2 = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttention(d_model, n_head)
        self.ln_3 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, memory, memory_mask=None):
        queries = queries + self.dropout(self.self_attn(self.ln_1(queries)))
        queries = queries + self.dropout(self.cross_attn(self.ln_2(queries), memory, attn_mask=memory_mask))
        return queries + self.dropout(self.mlp(self.ln_3(queries)))


class MDETR(nn.Module):
    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        model = cls(MDETRConfig(**checkpoint['config']))
        model.load_state_dict(checkpoint['model'])
        return model.to(device).eval()

    def __init__(self, config: MDETRConfig):
        super().__init__()
        self.config = c = config
        self.visual_proj = FeatureResizer(c.visual_dim, c.d_model, c.dropout)
        self.text_proj = FeatureResizer(c.text_dim, c.d_model, c.dropout)
        self.view_emb = nn.Embedding(c.n_views, c.d_model)
        self.patch_emb = nn.Embedding(c.patches_per_view, c.d_model)
        self.modality_emb = nn.Embedding(2, c.d_model)  # 0 = image, 1 = text
        self.encoder = nn.ModuleList([AttentionBlock(c.d_model, c.n_head, c.dropout)
                                      for _ in range(c.n_encoder_layers)])
        self.encoder_ln = nn.LayerNorm(c.d_model)
        self.queries = nn.Embedding(1 + c.n_object_queries, c.d_model)  # query 0 = [ANSWER]
        self.decoder = nn.ModuleList([DecoderBlock(c.d_model, c.n_head, c.dropout)
                                      for _ in range(c.n_decoder_layers)])
        self.answer_head = nn.Sequential(nn.LayerNorm(c.d_model), nn.Linear(c.d_model, len(c.answers)))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def embed_image(self, patches):
        """(S, V, P, visual_dim) frozen patch tokens of S scenes -> (S, V*P, d_model)."""
        S, V, P, _ = patches.shape
        if V > self.config.n_views or P > self.config.patches_per_view:
            raise ValueError(f'expected at most {self.config.n_views} views of at most '
                             f'{self.config.patches_per_view} patches, got {V} x {P}')
        if V == 0:  # blind control: no image token at all
            return patches.new_zeros(S, 0, self.config.d_model)
        device = patches.device
        x = self.visual_proj(patches)
        x = x + self.view_emb(torch.arange(V, device=device))[None, :, None]
        x = x + self.patch_emb(torch.arange(P, device=device))[None, None]
        x = x + self.modality_emb.weight[0]
        return x.reshape(S, V * P, self.config.d_model)

    def forward(self, patches, text, text_mask, scene_index=None):
        """Answer logits (N, n_answers) for N questions.

        patches: (S, V, P, visual_dim) frozen DINO patch tokens of S scenes.
        text: (N, L, text_dim) frozen BERT embeddings of N questions.
        text_mask: (N, L) boolean, True on real tokens.
        scene_index: (N,) scene of each question (default: question i <-> scene i).
            The image projection runs once per scene, then is shared by its questions.
        """
        image = self.embed_image(patches)
        if scene_index is not None:
            image = image[scene_index]
        if image.shape[0] != text.shape[0]:
            raise ValueError('one scene per question is required (or pass scene_index)')
        words = self.text_proj(text) + self.modality_emb.weight[1]
        x = torch.cat([image, words], dim=1)
        keep = torch.cat([torch.ones(image.shape[:2], dtype=torch.bool, device=x.device),
                          text_mask.bool()], dim=1)
        mask = keep[:, None, None, :]  # (N, 1, 1, tokens): padded words are never attended
        for block in self.encoder:
            x = block(x, attn_mask=mask)
        memory = self.encoder_ln(x)
        queries = self.queries.weight.unsqueeze(0).expand(x.shape[0], -1, -1)
        for block in self.decoder:
            queries = block(queries, memory, memory_mask=mask)
        return self.answer_head(queries[:, 0])

    def loss(self, logits, answer_ids):
        return F.cross_entropy(logits.float(), answer_ids)
