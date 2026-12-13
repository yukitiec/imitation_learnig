"""Independent camera-specific LeRobot DiffusionRgbEncoder instances."""
from __future__ import annotations
from torch import nn

class LeRobotVisionEncoder(nn.Module):
    def __init__(self, image_size=(512, 512), backbone='resnet18',
                 pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1',
                 use_group_norm=False, spatial_softmax_num_keypoints=32):
        super().__init__()
        from lerobot.configs.types import (
            FeatureType,
            PolicyFeature,
        )
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
        height, width = map(int, image_size)
        config = DiffusionConfig(
            input_features={
                'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(6,)),
                'observation.images.camera': PolicyFeature(type=FeatureType.VISUAL,
                                                           shape=(3, height, width)),
            },
            output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
            vision_backbone=backbone,
            pretrained_backbone_weights=pretrained_backbone_weights,
            use_group_norm=use_group_norm,
            spatial_softmax_num_keypoints=spatial_softmax_num_keypoints,
            use_separate_rgb_encoder_per_camera=True,
        )
        self.encoder = DiffusionRgbEncoder(config)
        self.feature_dim = int(self.encoder.feature_dim)

    def forward(self, images):
        return self.encoder(images)
