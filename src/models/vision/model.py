import torch
import torch.nn as nn
import torch.nn.functional as F

from .multi_view_encoder import MultiViewEncoder
from .object_decoder import ObjectDecoder, ObjectPredictionHead
from .config import (
    SceneModelConfig, MultiViewConfig, ObjectDecoderConfig, CameraDecoderConfig,
)
from .visual_encoder import VisualEncoder
from .camera_decoder import CameraDecoder, CameraPredictionHead

def without_scale_head(state_dict):
    """Drop the scale head of checkpoints trained before sizes were fixed."""
    return {k: v for k, v in state_dict.items() if '.scale_head.' not in k}


class SceneModel(nn.Module):

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        """Load a src.train checkpoint in eval mode, without optimizer state.

        Construction uses the configured pretrained DINO backbone (cached locally
        or downloaded by Transformers), then restores all checkpoint weights.
        """
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = cls(cls.config_from_checkpoint(checkpoint))
        model.load_state_dict(without_scale_head(checkpoint['model_state_dict']))
        return model.to(device).eval()

    @staticmethod
    def config_from_checkpoint(checkpoint):
        """SceneModelConfig stored in a loaded src.train checkpoint."""
        config = dict(checkpoint['config']['model'])
        for name, config_type in (
            ('multiview', MultiViewConfig),
            ('object_decoder', ObjectDecoderConfig),
            ('camera_decoder', CameraDecoderConfig),
        ):
            config[name] = config_type(**config[name])
        return SceneModelConfig(**config)

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.visual_encoder = VisualEncoder(config.d_model, config.dino_unfreeze_blocks, config.backbone,
                                            config.feature_dim)
        self.multi_view_encoder = MultiViewEncoder(config)

        self.object_decoder = ObjectDecoder(config)
        self.object_prediction = ObjectPredictionHead(config)

        self.camera_decoder = CameraDecoder(config)
        self.camera_prediction = CameraPredictionHead(config)

    def forward(self, pixel_values, view_ids=None, aux=False):
        """pixel_values: images (B, V, 3, H, W), or cached tokens with a precomputed backbone.

        view_ids (B, V): camera slots of the given views when only some are passed.
        Cameras are still predicted for all slots. aux=True adds "aux_objects", the
        shared object heads applied after each earlier decoder block.
        """
        visual_tokens = self.visual_encoder(pixel_values)
        mv_tokens = self.multi_view_encoder(visual_tokens, view_ids)

        x_obj = self.object_decoder(mv_tokens, return_intermediate=True)
        out_obj = self.object_prediction(x_obj[-1])

        x_cam = self.camera_decoder(mv_tokens)
        out_cam = self.camera_prediction(x_cam)

        out = {
            "objects": out_obj,
            "cameras": out_cam,
        }
        if aux:
            out["aux_objects"] = [self.object_prediction(x) for x in x_obj[:-1]]
        return out
