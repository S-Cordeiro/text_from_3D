import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):

    def __init__(self, d_model, n_head):
        super().__init__()

        assert d_model % n_head == 0

        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        self.c_attn_q = nn.Linear(d_model, d_model)
        self.c_attn_k = nn.Linear(d_model, d_model)
        self.c_attn_v = nn.Linear(d_model, d_model)

        self.c_proj = nn.Linear(d_model, d_model)

    def forward(self, queries, visual_tokens, attn_mask=None):
        """attn_mask: optional boolean (B, 1, 1, Tk), True where a key may be attended."""

        B, Tq, C = queries.shape
        _, Tk, _ = visual_tokens.shape

        q = self.c_attn_q(queries)
        k = self.c_attn_k(visual_tokens)
        v = self.c_attn_v(visual_tokens)

        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, Tq, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, Tk, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, Tk, self.n_head, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        # (B, n_head, Tq, head_dim) -> (B, Tq, C)
        y = y.transpose(1, 2).contiguous().view(B, Tq, C)

        return self.c_proj(y)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding tables (RoFormer, Su et al. 2021).

    Each pair of channels (i, i + head_dim/2) of a query or key at position t is
    rotated by the angle t * base^(-2i/head_dim), so that q_m . k_n depends on
    the positions only through m - n.
    """

    def __init__(self, head_dim, max_len, base=10000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError('RoPE needs an even head dimension')
        inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)  # (max_len, head_dim/2)
        self.register_buffer('cos', angles.cos(), persistent=False)
        self.register_buffer('sin', angles.sin(), persistent=False)

    def forward(self, T):
        if T > self.cos.shape[0]:
            raise ValueError(f'RoPE tables hold {self.cos.shape[0]} positions, got {T}')
        return self.cos[:T], self.sin[:T]


def apply_rotary(x, cos, sin):
    """Rotate x (B, n_head, T, head_dim) by the (T, head_dim/2) tables, in float32."""
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).type_as(x)


class SelfAttention(nn.Module):

    def __init__(self, d_model, n_head, is_causal=False):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        self.is_causal = is_causal
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)

    def forward(self, x, attn_mask=None, rotary=None):
        """attn_mask: optional boolean (B, 1, 1, T), True where a key may be attended.
        Used for padded sequences; incompatible with is_causal.

        rotary: optional (cos, sin) tables of RotaryEmbedding, applied to q and k.
        """
        if attn_mask is not None and self.is_causal:
            raise ValueError('attn_mask is only supported for bidirectional attention')
        B, T, C = x.shape

        qkv = self.c_attn(x)
        q = qkv[:, :, :self.d_model]
        k = qkv[:, :, self.d_model:2*self.d_model]
        v = qkv[:, :, 2*self.d_model:]

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if rotary is not None:
            q, k = apply_rotary(q, *rotary), apply_rotary(k, *rotary)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=self.is_causal)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.c_proj(y)

        return out


class MLP(nn.Module):
    def __init__(self, d_model, approximate="none"):
        super().__init__()
        self.c_fc = nn.Linear(d_model, d_model*4)
        self.gelu = nn.GELU(approximate=approximate)
        self.c_proj = nn.Linear(d_model*4, d_model)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class SwiGLU(nn.Module):
    """Gated feedforward: project SiLU(gate(x)) * value(x) back to d_model."""

    def __init__(self, d_model, hidden_dim=None):
        super().__init__()
        # Three projections instead of two: 8/3 keeps the parameter count
        # close to a standard MLP with a 4*d_model hidden dimension.
        hidden_dim = hidden_dim if hidden_dim is not None else 8 * d_model // 3
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError('d_model and hidden_dim must be positive')
        self.c_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.c_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


class AttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1, is_causal=False, approximate="none", feedforward=None):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_head, is_causal=is_causal)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = feedforward if feedforward is not None else MLP(d_model, approximate=approximate)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, rotary=None):
        x = x + self.dropout(self.attn(self.ln_1(x), attn_mask=attn_mask, rotary=rotary))
        x = x + self.dropout(self.mlp(self.ln_2(x)))

        return x
