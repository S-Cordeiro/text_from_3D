"""
light wrapper around a frozen DINO ViT-S backbone: DINOv2 ViT-S/14 or DINOv3 ViT-S/16
"""

import torch
import torch.nn as nn
from transformers import AutoModel

# Both backbones expect the same ImageNet mean/std normalization.
BACKBONES = {
    # Hugging Face transformers, 14 px patches, 1 CLS token.
    'dinov2_small': 'facebook/dinov2-small',
    # Official timm conversion of Meta's ViT-S/16 (LVD-1689M), not gated unlike
    # facebook/dinov3-vits16-pretrain-lvd1689m. 16 px patches, CLS + 4 registers, RoPE.
    'dinov3_small': 'timm/vit_small_patch16_dinov3.lvd1689m',
}


class Dinov3Backbone(nn.Module):
    """timm DINOv3 with the attribute names used by VisualEncoder."""

    def __init__(self, name):
        super().__init__()
        import timm  # Only needed for this backbone.

        self.model = timm.create_model(f'hf-hub:{name}', pretrained=True, num_classes=0,
                                       dynamic_img_size=True)
        self.hidden_size = self.model.num_features
        self.num_prefix_tokens = self.model.num_prefix_tokens
        self.blocks = self.model.blocks
        self.final_norm = self.model.norm

    def forward(self, x):
        # forward_features applies the final norm; drop CLS and register tokens.
        return self.model.forward_features(x)[:, self.num_prefix_tokens:, :]


class VisualEncoder(nn.Module):
    def __init__(self, d_model, unfreeze_blocks=0, backbone='dinov2_small', feature_dim=384):
        """
        Freeze the backbone except for the requested final blocks and layer norm.

        backbone='precomputed' holds no DINO at all: forward then receives cached
        tokens (B, V, T, feature_dim) from scripts/extract_dino_features.py.
        """
        super().__init__()

        if backbone == 'precomputed':
            self.backbone, self.dino, self.unfreeze_blocks = backbone, None, 0
            self.proj = nn.Linear(feature_dim, d_model)
            return
        if backbone not in BACKBONES:
            raise ValueError(f'Unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}')
        self.backbone = backbone
        if backbone == 'dinov2_small':
            # Keep the original module layout so existing checkpoints load unchanged.
            self.dino = AutoModel.from_pretrained(BACKBONES[backbone])
            blocks, final_norm = self.dino.encoder.layer, self.dino.layernorm
            hidden_size = self.dino.config.hidden_size
        else:
            self.dino = Dinov3Backbone(BACKBONES[backbone])
            blocks, final_norm = self.dino.blocks, self.dino.final_norm
            hidden_size = self.dino.hidden_size
        self.dino.requires_grad_(False)
        self.dino.eval()
        self.unfreeze_blocks = unfreeze_blocks
        if unfreeze_blocks:
            for block in blocks[-unfreeze_blocks:]:
                block.requires_grad_(True)
            final_norm.requires_grad_(True)

        self.proj = nn.Linear(
            hidden_size,  # 384 for both ViT-S
            d_model
        )

    def train(self, mode=True):
        """
        To ensure dino stays in eval even if the model recursively puts it in train mode
        """
        super().train(mode)
        if self.dino is not None:
            self.dino.eval()
        return self

    def forward(self, x):
        """
        x: (B, V (number of views), C, H, W), or cached tokens (B, V, T, F) when precomputed
        """
        if self.dino is None:
            return self.proj(x)

        B, V, C, H, W = x.shape

        x = x.reshape(B * V, C, H, W) # (B, V, C, H, W) -> (B*V, C, H, W)

        with torch.set_grad_enabled(torch.is_grad_enabled() and self.unfreeze_blocks > 0):
            if self.backbone == 'dinov2_small':
                x = self.dino(pixel_values=x).last_hidden_state[:, 1:, :] # (B*V, N_tokens, 384)
            else:
                x = self.dino(x) # (B*V, N_tokens, 384)

        x = self.proj(x) # projection 384 -> n_embd

        x = x.reshape(B, V, x.shape[1], x.shape[2]) # (B*V, N_tokens, n_embd) -> (B, V, N_tokens, n_embd)

        return x
