"""DIS dense optical flow utilities shared by offline conversion and ROS runtime.

Both input and output frames are RGB ``uint8`` arrays with shape ``(H, W, 3)``.
The RGB output encodes flow direction in Hue and clipped flow magnitude in Value,
matching the exact encoding used during offline dataset conversion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np

VALID_DIS_PRESETS = ("ULTRAFAST", "FAST", "MEDIUM")
VALID_IMAGE_METHODS = ("none", "dis")


@dataclass(frozen=True)
class DISConfig:
    """Configuration for OpenCV DIS dense optical flow computation."""

    enabled: bool = False
    baseline_frames: int = 3
    preset: str = "MEDIUM"
    max_visual_motion_px: float = 20.0

    def __post_init__(self) -> None:
        preset_upper = str(self.preset).upper()
        if self.baseline_frames < 1:
            raise ValueError(f"baseline_frames must be >= 1, got {self.baseline_frames}")
        if preset_upper not in VALID_DIS_PRESETS:
            raise ValueError(
                f"DIS preset must be one of {VALID_DIS_PRESETS}, got {self.preset!r}"
            )
        if not np.isfinite(self.max_visual_motion_px) or self.max_visual_motion_px <= 0.0:
            raise ValueError(
                f"max_visual_motion_px must be finite and positive, got {self.max_visual_motion_px}"
            )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> DISConfig:
        mapping = dict(data or {})
        unknown = set(mapping) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown DISConfig keys: {sorted(unknown)}")
        return cls(**mapping)


class DISProcessor:
    """Stateful wrapper around an OpenCV DISOpticalFlow instance (not thread-safe)."""

    def __init__(self, config: DISConfig) -> None:
        self.config = config
        preset_attr = f"DISOPTICAL_FLOW_PRESET_{config.preset.upper()}"
        self._engine = cv2.DISOpticalFlow_create(getattr(cv2, preset_attr))

    @staticmethod
    def _validate_rgb_pair(baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> None:
        if baseline_rgb.ndim != 3 or baseline_rgb.shape[2] != 3:
            raise ValueError(f"Expected HWC RGB baseline image, got shape {baseline_rgb.shape}")
        if baseline_rgb.shape != current_rgb.shape:
            raise ValueError(
                f"RGB pair shape mismatch: baseline={baseline_rgb.shape}, current={current_rgb.shape}"
            )
        if baseline_rgb.dtype != np.uint8 or current_rgb.dtype != np.uint8:
            raise ValueError(
                f"RGB images must be uint8, got {baseline_rgb.dtype} and {current_rgb.dtype}"
            )

    def compute_vectors(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        """Compute raw 2D optical flow vectors ``(H, W, 2)`` from baseline to current."""
        self._validate_rgb_pair(baseline_rgb, current_rgb)
        gray_prev = cv2.cvtColor(baseline_rgb, cv2.COLOR_RGB2GRAY)
        gray_curr = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
        return self._engine.calc(gray_prev, gray_curr, None)

    def process(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        """Compute an HSV-encoded RGB visualization of dense optical flow.

        Mapping (must stay identical between dataset conversion and runtime):
          - Hue   : flow angle / 2 wrapped to [0, 180)
          - Sat   : 255
          - Value : clip(magnitude / max_visual_motion_px * 255, 0, 255)
        """
        flow = self.compute_vectors(baseline_rgb, current_rgb)
        magnitude, angle_deg = cv2.cartToPolar(
            flow[..., 0], flow[..., 1], angleInDegrees=True
        )

        hsv = np.empty((*magnitude.shape, 3), dtype=np.uint8)
        hsv[..., 0] = np.mod(angle_deg * 0.5, 180.0).astype(np.uint8)
        hsv[..., 1] = 255
        scaled_mag = (magnitude / self.config.max_visual_motion_px) * 255.0
        hsv[..., 2] = np.clip(scaled_mag, 0.0, 255.0).astype(np.uint8)

        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def resolve_image_processing(dataset_config: Mapping[str, Any]) -> tuple[str, DISConfig]:
    """Resolve image processing settings shared by converter, evaluator, and runtime."""
    mapping = dataset_config.get("image_processing", {}) or {}
    method = str(mapping.get("method", "none")).lower()
    if not mapping.get("enabled", False):
        method = "none"
    if method not in VALID_IMAGE_METHODS:
        raise ValueError(
            f"image_processing.method must be one of {VALID_IMAGE_METHODS}, got {method!r}"
        )
    dis_cfg = DISConfig.from_mapping(mapping.get("dis"))
    return method, dis_cfg


def flow_feature_names() -> tuple[str, str]:
    """Canonical LeRobot feature names for left/right DIS optical flow images."""
    return ("observation.images.left_flow", "observation.images.right_flow")