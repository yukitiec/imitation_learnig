"""DIS dense optical flow utilities shared by offline conversion and ROS runtime.

Both input and output frames are RGB ``uint8`` arrays with shape ``(H, W, 3)``.
The RGB output encodes flow direction in Hue and clipped flow magnitude in Value.
Keep the HSV-to-RGB encoding identical across dataset conversion, evaluation,
and live ROS inference so train/eval/runtime distributions match exactly.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

VALID_DIS_PRESETS: tuple[str, ...] = ("ULTRAFAST", "FAST", "MEDIUM")
VALID_IMAGE_METHODS: tuple[str, ...] = ("none", "dis")
FLOW_FEATURE_NAMES: tuple[str, str] = (
    "observation.images.left_flow",
    "observation.images.right_flow",
)


@dataclass(frozen=True)
class DISConfig:
    """Configuration for OpenCV DIS dense optical flow computation."""

    enabled: bool = False
    baseline_frames: int = 3
    preset: str = "MEDIUM"
    max_visual_motion_px: float = 20.0

    def __post_init__(self) -> None:
        if isinstance(self.baseline_frames, bool) or not isinstance(
            self.baseline_frames, int
        ):
            raise TypeError(
                f"baseline_frames must be an integer, got {type(self.baseline_frames).__name__}"
            )
        if self.baseline_frames < 1:
            raise ValueError(
                f"baseline_frames must be >= 1, got {self.baseline_frames}"
            )

        preset_upper = str(self.preset).upper()
        if preset_upper not in VALID_DIS_PRESETS:
            raise ValueError(
                f"DIS preset must be one of {VALID_DIS_PRESETS}, got {self.preset!r}"
            )

        motion_scale = float(self.max_visual_motion_px)
        if not np.isfinite(motion_scale) or motion_scale <= 0.0:
            raise ValueError(
                "max_visual_motion_px must be finite and positive, "
                f"got {self.max_visual_motion_px}"
            )

        # Canonicalize fields on the frozen dataclass for consistent serialization.
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "preset", preset_upper)
        object.__setattr__(self, "max_visual_motion_px", motion_scale)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> DISConfig:
        """Construct a validated ``DISConfig`` from a YAML/dict mapping."""
        mapping = dict(data or {})
        unknown = set(mapping) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown DISConfig keys: {sorted(unknown)}")
        return cls(**mapping)


class DISProcessor:
    """Stateful wrapper around an OpenCV DISOpticalFlow instance (not thread-safe).

    Create one instance per camera stream and per episode to avoid cross-camera
    or cross-episode state contamination.
    """

    def __init__(self, config: DISConfig) -> None:
        self.config = config
        preset_enum = getattr(cv2, f"DISOPTICAL_FLOW_PRESET_{config.preset}")
        create_fn = getattr(cv2, "DISOpticalFlow_create", None)
        if create_fn is None:
            create_fn = cv2.DISOpticalFlow.create
        self._engine = create_fn(preset_enum)

    @staticmethod
    def _validate_rgb_pair(baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> None:
        if baseline_rgb.ndim != 3 or baseline_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected HWC RGB baseline image, got shape {baseline_rgb.shape}"
            )
        if baseline_rgb.shape != current_rgb.shape:
            raise ValueError(
                f"RGB pair shape mismatch: baseline={baseline_rgb.shape}, "
                f"current={current_rgb.shape}"
            )
        if baseline_rgb.dtype != np.uint8 or current_rgb.dtype != np.uint8:
            raise ValueError(
                f"RGB images must be uint8, got {baseline_rgb.dtype} and {current_rgb.dtype}"
            )

    def compute_vectors(
        self,
        baseline_rgb: np.ndarray,
        current_rgb: np.ndarray,
    ) -> np.ndarray:
        """Compute raw 2D optical flow vectors ``(H, W, 2)`` from baseline to current."""
        self._validate_rgb_pair(baseline_rgb, current_rgb)
        gray_prev = cv2.cvtColor(baseline_rgb, cv2.COLOR_RGB2GRAY)
        gray_curr = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
        return self._engine.calc(gray_prev, gray_curr, None)

    def process(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        """Encode dense optical flow as an RGB ``uint8`` image via HSV mapping.

        Encoding contract (identical across conversion, evaluation, and runtime):
          * Hue   : flow angle / 2 wrapped to ``[0, 180)`` (OpenCV uint8 Hue range)
          * Sat   : constant ``255``
          * Value : ``clip(magnitude / max_visual_motion_px * 255, 0, 255)``
        """
        flow = self.compute_vectors(baseline_rgb, current_rgb)
        magnitude, angle_deg = cv2.cartToPolar(
            flow[..., 0], flow[..., 1], angleInDegrees=True
        )

        hsv = np.empty((*magnitude.shape, 3), dtype=np.uint8)
        hsv[..., 0] = np.mod(angle_deg * 0.5, 180.0).astype(np.uint8)
        hsv[..., 1] = 255
        scaled_magnitude = (magnitude / self.config.max_visual_motion_px) * 255.0
        hsv[..., 2] = np.clip(scaled_magnitude, 0.0, 255.0).astype(np.uint8)

        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def resolve_image_processing(
    dataset_config: Mapping[str, Any],
) -> tuple[str, DISConfig]:
    """Resolve image-processing mode and DIS settings from a dataset config.

    ``image_processing.enabled`` acts as the master switch: when ``false`` (or
    omitted), the returned mode is always ``"none"`` (2 raw RGB cameras only).
    """
    section = dataset_config.get("image_processing") or {}
    method = str(section.get("method", "none")).lower()
    if not section.get("enabled", False):
        method = "none"
    if method not in VALID_IMAGE_METHODS:
        raise ValueError(
            f"image_processing.method must be one of {VALID_IMAGE_METHODS}, "
            f"got {method!r}"
        )

    dis_config = DISConfig.from_mapping(section.get("dis"))
    return method, dis_config


def flow_feature_names() -> tuple[str, str]:
    """Return canonical LeRobot feature keys for left/right DIS optical flow."""
    return FLOW_FEATURE_NAMES