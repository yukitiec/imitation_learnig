from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

MODEL_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)


def resolve_pretrained_model(path: str | Path) -> Path:
    """Resolve a local LeRobot policy directory without Hub fallback."""
    candidate = Path(path).expanduser().resolve()
    search = (candidate, candidate / "pretrained_model")
    for directory in search:
        if directory.is_dir() and any((directory / name).is_file() for name in MODEL_FILENAMES):
            config_candidates = (directory / "config.json", directory / "policy_config.json")
            if not any(value.is_file() for value in config_candidates):
                # LeRobot releases differ in configuration filename. We still
                # let from_pretrained report its precise error if weights exist.
                pass
            return directory
    raise FileNotFoundError(
        f"No local LeRobot pretrained policy found under {candidate}. "
        f"Expected one of {MODEL_FILENAMES}, optionally inside pretrained_model/."
    )


class DiffusionPolicyAdapter:
    """Load one or more local LeRobot Diffusion Policy checkpoints."""

    def __init__(self, checkpoints: Iterable[str | Path], device: str = "cuda") -> None:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is false")
        self.items: list[tuple[Any, Any, Any, Path]] = []
        for raw_path in checkpoints:
            checkpoint = resolve_pretrained_model(raw_path)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config,
                checkpoint,
            )
            self.items.append((policy, preprocessor, postprocessor, checkpoint))
        if not self.items:
            raise ValueError("At least one diffusion checkpoint is required")

    @property
    def expected_state_dim(self) -> int:
        dimensions = set()
        for policy, _, _, _ in self.items:
            feature = policy.config.input_features.get("observation.state")
            dimensions.add(int(feature.shape[0]))
        if len(dimensions) != 1:
            raise ValueError(f"Ensemble checkpoints disagree on state dimensions: {dimensions}")
        return dimensions.pop()

    def reset(self) -> None:
        for policy, _, _, _ in self.items:
            policy.reset()

    @torch.inference_mode()
    def predict_batch(self, batch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        state = batch.get("observation.state")
        if not torch.is_tensor(state) or state.ndim != 2:
            raise ValueError("observation.state must be a batched tensor [B,D]")
        if state.shape[1] != self.expected_state_dim:
            raise ValueError(
                f"Dataset state dimension {state.shape[1]} does not match checkpoint "
                f"dimension {self.expected_state_dim}"
            )

        predictions = []
        for policy, preprocessor, postprocessor, _ in self.items:
            local = {
                key: value.to(self.device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in batch.items()
                if key.startswith("observation.")
            }
            processed = preprocessor(local)
            processed = {
                key: value.to(self.device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in processed.items()
            }
            policy.reset()
            action = postprocessor(policy.select_action(processed))
            action = torch.as_tensor(action).detach().cpu().numpy()
            if action.ndim == 1:
                action = action[None, :]
            predictions.append(action)

        stacked = np.stack(predictions, axis=0)
        mean = stacked.mean(axis=0)
        uncertainty = (
            stacked.std(axis=0, ddof=1)
            if len(predictions) > 1
            else np.zeros_like(mean)
        )
        if mean.shape[-1] != 6 or not np.isfinite(mean).all() or not np.isfinite(uncertainty).all():
            raise RuntimeError("Diffusion ensemble produced invalid actions")
        return mean, uncertainty
