"""Validate image modalities and shared visual backbone for LeRobot Diffusion Policy.

Supports two image regimes produced by ``act_pkg`` / ``touch_pkg`` converters:
  * ``none``: 2 raw RGB streams (left, right) at 512x512.
  * ``dis``:  2 raw RGB + 2 real-time DIS optical-flow streams (left_flow, right_flow).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.nn as nn

RAW: tuple[str, str] = (
    "observation.images.left",
    "observation.images.right",
)
FLOW: tuple[str, str] = (
    "observation.images.left_flow",
    "observation.images.right_flow",
)
SUPPORTED_MODES: tuple[str, str] = ("none", "dis")
ALLOWED_IMAGE_SHAPES: tuple[list[int], list[int]] = ([3, 512, 512], [512, 512, 3])


def resolve_image_mode(dataset_cfg: Mapping[str, Any]) -> str:
    """Parse ``dataset.image_processing`` into ``'none'`` or ``'dis'``."""
    processing = dataset_cfg.get("image_processing", {})
    if processing is None:
        return "none"
    if not isinstance(processing, Mapping):
        raise ValueError("dataset.image_processing must be a YAML mapping")

    enabled = processing.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(
            f"dataset.image_processing.enabled must be boolean, got {enabled!r}"
        )
    if not enabled:
        return "none"

    method = str(processing.get("method", "none")).strip().lower()
    if method not in SUPPORTED_MODES:
        raise ValueError(
            f"Supported image_processing.method values are {SUPPORTED_MODES}, got {method!r}"
        )
    return method


def validate_dataset_images(
    root: str | Path,
    *,
    expected_mode: str | None = None,
    shared_encoder: bool = True,
) -> dict[str, Any]:
    """Validate LeRobot dataset camera/flow streams and tensor shapes in ``meta/info.json``."""
    if expected_mode is not None and expected_mode not in SUPPORTED_MODES:
        raise ValueError(
            f"expected_mode must be one of {SUPPORTED_MODES} or None, got {expected_mode!r}"
        )
    if not shared_encoder:
        raise ValueError("This integration only supports shared visual encoder weights")

    info_path = Path(root) / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot dataset metadata not found: {info_path}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = info.get("features", {})
    if not isinstance(features, Mapping):
        raise ValueError(f"Invalid features table in {info_path}")

    image_keys = {key for key in features if key.startswith("observation.images.")}
    if image_keys == set(RAW + FLOW):
        mode = "dis"
    elif image_keys == set(RAW):
        mode = "none"
    else:
        raise ValueError(
            f"Unexpected image features in {info_path}: {sorted(image_keys)}. "
            f"Expected either {sorted(RAW)} (none) or {sorted(RAW + FLOW)} (dis)."
        )

    if expected_mode is not None and mode != expected_mode:
        raise ValueError(
            f"Dataset image mode is '{mode}' ({sorted(image_keys)}), "
            f"but config expects '{expected_mode}'"
        )

    for key in sorted(image_keys):
        shape = features[key].get("shape")
        if not isinstance(shape, (list, tuple)) or list(shape) not in ALLOWED_IMAGE_SHAPES:
            raise ValueError(
                f"Unexpected image shape for {key}: {shape!r} "
                f"(expected one of {ALLOWED_IMAGE_SHAPES})"
            )

    return {
        "mode": mode,
        "image_features": sorted(image_keys),
        "shared_encoder_required": True,
    }


def assert_shared_diffusion_encoder(policy: Any) -> None:
    """Fail closed if the installed LeRobot DiffusionPolicy uses per-camera encoders."""
    model = getattr(policy, "diffusion", None)
    rgb_encoder = getattr(model, "rgb_encoder", None)
    if model is None or not isinstance(rgb_encoder, nn.Module):
        raise RuntimeError(
            "Cannot verify shared DiffusionRgbEncoder on policy.diffusion.rgb_encoder"
        )
    if any(hasattr(model, name) for name in ("rgb_encoders", "camera_encoders")):
        raise RuntimeError(
            "Installed LeRobot DiffusionModel appears to use per-camera encoders, "
            "which contradicts shared_image_encoder=true"
        )