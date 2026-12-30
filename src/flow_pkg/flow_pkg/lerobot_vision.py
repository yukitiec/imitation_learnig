"""LeRobot DiffusionRgbEncoder wrapper for shared or per-camera visual encoding."""
from __future__ import annotations

import torch
from torch import Tensor, nn

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
SUPPORTED_IMAGE_NORMALIZATIONS: tuple[str, str] = ("none", "imagenet")


class LeRobotVisionEncoder(nn.Module):
    """Wrap LeRobot's ``DiffusionRgbEncoder`` (ResNet + SpatialSoftmax) with optional ImageNet norm.

    ImageNet normalization buffers are registered as ``persistent=False`` so
    they follow ``.to(device)`` cleanly without altering ``state_dict`` keys
    for legacy checkpoints.
    """

    def __init__(
        self,
        image_size: tuple[int, int] = (512, 512),
        backbone: str = "resnet18",
        pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1",
        use_group_norm: bool = False,
        spatial_softmax_num_keypoints: int = 32,
        image_normalization: str = "none",
    ) -> None:
        super().__init__()
        if len(image_size) != 2:
            raise ValueError(f"image_size must be (height, width), got {image_size!r}")
        height, width = int(image_size[0]), int(image_size[1])
        if height < 1 or width < 1:
            raise ValueError(f"image_size entries must be positive, got {(height, width)}")

        norm_mode = str(image_normalization).strip().lower()
        if norm_mode not in SUPPORTED_IMAGE_NORMALIZATIONS:
            raise ValueError(
                f"image_normalization must be one of {SUPPORTED_IMAGE_NORMALIZATIONS}, "
                f"got {image_normalization!r}"
            )
        self.image_normalization = norm_mode
        self.image_size = (height, width)

        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder

        config = DiffusionConfig(
            input_features={
                "observation.state": PolicyFeature(
                    type=FeatureType.STATE, shape=(6,)
                ),
                "observation.images.camera": PolicyFeature(
                    type=FeatureType.VISUAL, shape=(3, height, width)
                ),
            },
            output_features={
                "action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))
            },
            vision_backbone=backbone,
            pretrained_backbone_weights=pretrained_backbone_weights,
            use_group_norm=use_group_norm,
            spatial_softmax_num_keypoints=spatial_softmax_num_keypoints,
            use_separate_rgb_encoder_per_camera=True,
        )
        self.encoder = DiffusionRgbEncoder(config)
        self.feature_dim = int(self.encoder.feature_dim)

        self.register_buffer(
            "_imagenet_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_imagenet_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward(self, images: Tensor) -> Tensor:
        """Encode ``(N, 3, H, W)`` images in ``[0, 1]`` into ``(N, feature_dim)`` features."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                f"Expected image tensor [N, 3, H, W], got {tuple(images.shape)}"
            )
        if tuple(images.shape[2:]) != self.image_size:
            raise ValueError(
                f"Expected image resolution {self.image_size}, "
                f"got {tuple(images.shape[2:])}"
            )
        if self.image_normalization == "imagenet":
            mean = self._imagenet_mean.to(dtype=images.dtype)
            std = self._imagenet_std.to(dtype=images.dtype)
            images = (images - mean) / std
        return self.encoder(images)