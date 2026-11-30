import torch
import torch.nn as nn
from ..blocks import AttentionBlock

class MultiViewEncoder(nn.Module):
    """Self-attention over the tokens of all views (or of each view alone).

    Ablation switches (MultiViewConfig): ``attention='per_view'`` runs the same
    blocks on each view separately, so views only meet in the decoders;
    ``camera_embedding=False`` drops the learned view-slot embedding; zero layers
    leaves the projected DINO tokens plus embeddings.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mvconfig = config.multiview

        self.camera_emb = nn.Embedding(self.mvconfig.n_cameras, config.d_model)
        self.positional_emb = nn.Embedding(self.mvconfig.max_tokens_per_view, config.d_model)
        self.blocks = nn.ModuleList([
            AttentionBlock(config.d_model, self.mvconfig.n_head, self.mvconfig.dropout)
            for _ in range(self.mvconfig.n_layers)
        ])

    def forward(self, x, view_ids=None):
        """x: (B, V, T, C). view_ids: optional (B, V) camera slots of the given views
        (default: 0..V-1), so a subset of the views keeps its camera embeddings."""
        B, V, T, C = x.shape # B = batch, V = num of views, T = length of sequence (16*16), C = d_model

        if T > self.positional_emb.num_embeddings:
            raise ValueError(
                f"Received {T} tokens per view, but multiview.max_tokens_per_view "
                f"is {self.positional_emb.num_embeddings}. Increase it for larger images."
            )

        if self.mvconfig.camera_embedding:
            if view_ids is None:
                view_ids = torch.arange(V, device=x.device).expand(B, V)
            x = x + self.camera_emb(view_ids)[:, :, None, :]

        pos = torch.arange(0, T, dtype=torch.long, device=x.device)
        pos_emb = self.positional_emb(pos) # (T, d_model)
        x = x + pos_emb[None, None, :, :]

        if self.mvconfig.attention == 'per_view':
            x = x.reshape(B * V, T, C)
        else:
            x = x.reshape(B, V*T, C)

        for block in self.blocks:
            x = block(x)

        return x.reshape(B, V*T, C)
