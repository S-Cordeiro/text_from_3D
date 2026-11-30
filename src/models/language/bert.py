"""BERT-style bidirectional encoder trained by masked language modeling (MLM).

Pre-LayerNorm blocks with a SwiGLU feedforward, bidirectional attention and
rotary position embeddings (RoPE, no learned position table). The default size
(8 layers, width 512) has 51M parameters, half of them in the tied embedding.
The GPT-2 BPE vocabulary is reused as is, with two extra tokens appended:
[MASK] and [PAD]. The embedding table is padded to a multiple of 64.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..blocks import AttentionBlock, RotaryEmbedding, SwiGLU

GPT2_VOCAB = 50257  # token ids 0..50256; 50256 is <|endoftext|>
EOT_TOKEN = 50256
MASK_TOKEN = 50257
PAD_TOKEN = 50258


@dataclass
class BertConfig:
    block_size: int = 256
    vocab_size: int = 50304  # 50257 GPT-2 tokens + [MASK] + [PAD], padded to a multiple of 64
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.0
    rope_base: float = 10000.0

    def __post_init__(self):
        for name in ('block_size', 'n_layer', 'n_head', 'n_embd'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.vocab_size <= PAD_TOKEN:
            raise ValueError(f'vocab_size must exceed {PAD_TOKEN} to hold [MASK] and [PAD]')
        if self.n_embd % self.n_head or (self.n_embd // self.n_head) % 2:
            raise ValueError('n_embd must be divisible by n_head, with an even head dimension')
        if not 0 <= self.dropout < 1:
            raise ValueError('dropout must be in [0, 1)')


class Block(AttentionBlock):
    def __init__(self, config):
        super().__init__(config.n_embd, config.n_head, config.dropout,
                         is_causal=False, feedforward=SwiGLU(config.n_embd))
        self.attn.c_proj.SCALE_INIT = 1
        self.mlp.c_proj.SCALE_INIT = 1


class MLMHead(nn.Module):
    """BERT's prediction head: dense + GELU + LayerNorm, then the tied embedding matrix."""

    def __init__(self, config, embedding):
        super().__init__()
        self.dense = nn.Linear(config.n_embd, config.n_embd)
        self.ln = nn.LayerNorm(config.n_embd)
        self.embedding = embedding
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden):
        x = self.ln(F.gelu(self.dense(hidden)))
        return F.linear(x, self.embedding.weight, self.bias)


class BERT(nn.Module):
    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        """Load configuration and weights from a train_bert checkpoint, in eval mode."""
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = cls(BertConfig(**checkpoint['config']))
        model.load_state_dict(checkpoint['model'])
        return model.to(device).eval()

    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.rotary = RotaryEmbedding(config.n_embd // config.n_head, config.block_size, config.rope_base)
        self.h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.mlm_head = MLMHead(config, self.wte)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def encode(self, idx, attention_mask=None):
        """Contextual token embeddings (B, T, n_embd).

        attention_mask: optional boolean (B, T), True on real tokens and False
        on padding; padded keys are never attended.
        """
        B, T = idx.shape
        if not 0 < T <= self.config.block_size:
            raise ValueError(f'Sequence length must be in [1, {self.config.block_size}]')
        mask = None
        if attention_mask is not None:
            if attention_mask.shape != (B, T):
                raise ValueError('attention_mask must have the shape of idx')
            mask = attention_mask.bool()[:, None, None, :]
        x = self.wte(idx)
        rotary = self.rotary(T)
        for block in self.h:
            x = block(x, attn_mask=mask, rotary=rotary)
        return self.ln_f(x)

    def forward(self, idx, labels=None, attention_mask=None):
        """Returns (hidden, loss, accuracy).

        labels: (B, T), the original token at masked positions and -100
        elsewhere. The vocabulary projection runs only on masked positions.
        """
        hidden = self.encode(idx, attention_mask)
        if labels is None:
            return hidden, None, None
        selected = labels != -100
        logits = self.mlm_head(hidden[selected])
        targets = labels[selected]
        loss = F.cross_entropy(logits.float(), targets)
        accuracy = (logits.argmax(-1) == targets).float().mean()
        return hidden, loss, accuracy

    def muon_parameters(self):
        """The hidden 2D matrices: attention and feedforward weights of every
        block, and the dense layer of the MLM head. The tied embedding / output
        matrix is not one of them."""
        matrices = [p for p in self.h.parameters() if p.ndim == 2] + [self.mlm_head.dense.weight]
        return [p for p in matrices if p.requires_grad]

    def configure_optimizers(self, adam_lr, muon_lr, weight_decay=0.01, muon_momentum=0.95,
                             muon_weight_decay=0.0, betas=(0.9, 0.98), optimizer='muon'):
        """Returns (muon, adamw). AdamW gets the embedding (also the output
        matrix, tied), biases and LayerNorm gains; weight decay on the embedding only.

        optimizer='adamw' is the ablation baseline: returns (adamw,), the hidden
        matrices joining AdamW at adam_lr with muon_weight_decay, so that only the
        update rule of those matrices differs from the Muon run."""
        if optimizer not in ('muon', 'adamw'):
            raise ValueError(f'Unknown optimizer {optimizer!r}')
        muon_params = self.muon_parameters()
        muon_ids = {id(p) for p in muon_params}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in muon_ids]
        groups = [
            {'params': [p for p in rest if p.ndim >= 2], 'weight_decay': weight_decay},
            {'params': [p for p in rest if p.ndim < 2], 'weight_decay': 0.0},
        ]
        if optimizer == 'adamw':
            groups.append({'params': muon_params, 'weight_decay': muon_weight_decay})
        fused = all(p.is_cuda for g in groups for p in g['params'])
        adamw = torch.optim.AdamW(groups, lr=adam_lr, betas=betas, eps=1e-6, fused=fused)
        if optimizer == 'adamw':
            for group in adamw.param_groups:
                group['initial_lr'] = group['lr']
            return (adamw,)
        # torch.optim.Muon (PyTorch >= 2.9): Nesterov momentum, then 5 Newton-Schulz
        # iterations in bfloat16 orthogonalize the update; 'original' scales it by
        # sqrt(max(1, rows / cols)) as in Keller Jordan's reference implementation.
        muon = torch.optim.Muon(muon_params, lr=muon_lr, momentum=muon_momentum, nesterov=True,
                                weight_decay=muon_weight_decay, adjust_lr_fn='original')
        for optimizer in (muon, adamw):
            for group in optimizer.param_groups:
                group['initial_lr'] = group['lr']  # the schedule scales this value
        return muon, adamw

def mask_tokens(tokens, generator, mask_prob=0.3, vocab_size=GPT2_VOCAB):
    """BERT masking: choose mask_prob of the tokens (never <|endoftext|>);
    replace 80% of them by [MASK], 10% by a random token, keep 10%.

    Returns (inputs, labels) with labels = -100 on unchosen positions.
    The generator must live on the same device as tokens.
    """
    device = tokens.device
    draw = torch.rand(tokens.shape, generator=generator, device=device)
    chosen = (draw < mask_prob) & (tokens != EOT_TOKEN)
    labels = torch.where(chosen, tokens, torch.full_like(tokens, -100))
    action = torch.rand(tokens.shape, generator=generator, device=device)
    random_tokens = torch.randint(0, vocab_size, tokens.shape, generator=generator, device=device)
    inputs = torch.where(chosen & (action < 0.8), torch.full_like(tokens, MASK_TOKEN), tokens)
    inputs = torch.where(chosen & (action >= 0.8) & (action < 0.9), random_tokens, inputs)
    return inputs, labels


def pad_batch(token_lists, device='cpu'):
    """Right-pad token lists with [PAD]; returns (idx, attention_mask)."""
    length = max(len(t) for t in token_lists)
    idx = torch.full((len(token_lists), length), PAD_TOKEN, dtype=torch.long)
    mask = torch.zeros((len(token_lists), length), dtype=torch.bool)
    for row, tokens in enumerate(token_lists):
        idx[row, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        mask[row, :len(tokens)] = True
    return idx.to(device), mask.to(device)
