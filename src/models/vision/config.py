from dataclasses import dataclass, field

@dataclass
class MultiViewConfig:
    n_head : int = 4
    n_layers : int = 4

    n_cameras : int = 8
    max_tokens_per_view : int = 256  # 16 x 16 patches, independent of d_model
    dropout : float = 0.1
    attention : str = 'full'  # 'full': all views attend to each other; 'per_view': no cross-view attention
    camera_embedding : bool = True  # learned view-slot embedding added to every token of the view

@dataclass
class ObjectDecoderConfig:
    n_head : int = 4
    n_layers : int = 2

    n_objects : int = 5
    dropout : float = 0.1

@dataclass
class CameraDecoderConfig:
    n_head : int = 4
    n_layers : int = 1
    dropout : float = 0.1

@dataclass
class SceneModelConfig:
    d_model : int = 256
    dino_unfreeze_blocks : int = 0
    backbone : str = 'dinov2_small'  # see visual_encoder.BACKBONES; old checkpoints lack it
    # 'precomputed' only: width of the cached DINO tokens (384 per cached layer, concatenated).
    feature_dim : int = 384

    multiview : MultiViewConfig = field(default_factory=MultiViewConfig)
    object_decoder : ObjectDecoderConfig = field(default_factory=ObjectDecoderConfig)

    n_classes : int = 2
    camera_decoder : CameraDecoderConfig = field(default_factory=CameraDecoderConfig)

    def __post_init__(self):
        if self.multiview.attention not in ('full', 'per_view'):
            raise ValueError("multiview.attention must be 'full' or 'per_view'")
        if self.backbone == 'precomputed' and self.dino_unfreeze_blocks:
            raise ValueError('Precomputed features cannot unfreeze DINO blocks')
        if not 0 <= self.dino_unfreeze_blocks <= 12:
            raise ValueError('dino_unfreeze_blocks must be between 0 and 12')
        for name in ("multiview", "object_decoder", "camera_decoder"):
            n_head = getattr(self, name).n_head
            if n_head <= 0 or self.d_model % n_head != 0:
                raise ValueError(f"d_model ({self.d_model}) must be divisible by {name}.n_head ({n_head})")
