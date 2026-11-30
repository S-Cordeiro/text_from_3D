from dataclasses import dataclass, field


@dataclass
class MDETRConfig:
    """Trainable part of the MDETR-style VQA model.

    The two input encoders are frozen and live outside this module:
    DINOv2 ViT-S/14 gives `visual_dim`-wide patch tokens (256 per 224 px view),
    our BERT gives `text_dim`-wide question tokens.
    """
    answers: list = field(default_factory=list)  # global answer vocabulary, index = class id
    d_model: int = 256
    n_head: int = 8
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    # Unsupervised extra decoder queries (MDETR's object queries); the answer
    # is read from one dedicated [ANSWER] query.
    n_object_queries: int = 5
    dropout: float = 0.1
    visual_dim: int = 384
    text_dim: int = 768
    n_views: int = 8
    patches_per_view: int = 256  # 16 x 16 patches of 14 px for 224 px images

    def __post_init__(self):
        if not self.answers:
            raise ValueError('answers must list the answer vocabulary')
        if len(set(self.answers)) != len(self.answers):
            raise ValueError('answers must be unique')
        for name in ('d_model', 'n_head', 'n_encoder_layers', 'n_decoder_layers', 'visual_dim',
                     'text_dim', 'n_views', 'patches_per_view'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.n_object_queries < 0:
            raise ValueError('n_object_queries must be >= 0')
        if self.d_model % self.n_head:
            raise ValueError('d_model must be divisible by n_head')
        if not 0 <= self.dropout < 1:
            raise ValueError('dropout must be in [0, 1)')
