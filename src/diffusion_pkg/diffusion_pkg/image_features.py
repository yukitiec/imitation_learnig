"""Validate image modalities and shared visual backbone for LeRobot Diffusion."""
from __future__ import annotations
import json
from pathlib import Path

RAW = ("observation.images.left", "observation.images.right")
FLOW = ("observation.images.left_flow", "observation.images.right_flow")


def validate_dataset_images(root: str | Path, *, expected_mode: str | None = None,
                            shared_encoder: bool = True) -> dict:
    info = json.loads((Path(root) / "meta" / "info.json").read_text(encoding="utf-8"))
    features = info.get("features", {})
    image_keys = {key for key in features if key.startswith("observation.images.")}
    mode = "dis" if image_keys == set(RAW + FLOW) else "none" if image_keys == set(RAW) else "invalid"
    if mode == "invalid":
        raise ValueError(f"Unexpected image features: {sorted(image_keys)}")
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(f"Dataset image mode={mode}, expected={expected_mode}")
    for key in image_keys:
        shape = features[key].get("shape")
        if list(shape) not in ([3, 512, 512], [512, 512, 3]):
            raise ValueError(f"Unexpected image shape for {key}: {shape}")
    if not shared_encoder:
        raise ValueError("This integration only supports shared visual encoder weights")
    return {"mode": mode, "image_features": sorted(image_keys), "shared_encoder_required": True}


def assert_shared_diffusion_encoder(policy) -> None:
    """Fail closed when the installed LeRobot policy has per-camera encoders."""
    model = getattr(policy, "diffusion", None)
    if model is None or not hasattr(model, "rgb_encoder"):
        raise RuntimeError("Cannot verify shared DiffusionRgbEncoder in installed LeRobot")
    if any(hasattr(model, name) for name in ("rgb_encoders", "camera_encoders")):
        raise RuntimeError("Installed LeRobot appears to use per-camera encoders")
