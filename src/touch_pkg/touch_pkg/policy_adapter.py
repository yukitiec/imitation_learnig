from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from act_pkg.policy_adapter import ACTPolicyAdapter
from act_pkg.observation_buffer import ObservationSnapshot


class ForceACTPolicyAdapter(ACTPolicyAdapter):
    """Deploys Step 7 or Step 8 checkpoints through the same ACT action path.

    Force-dreaming's auxiliary head is training-only. Deployment intentionally
    loads only `pretrained_model`, exactly like force-conditioned ACT.
    """

    SUPPORTED_MODES = {"force_conditioned", "force_dreaming"}

    def __init__(
        self,
        checkpoints: Iterable[str | Path],
        *,
        policy_mode: str,
        device: str = "cuda",
    ) -> None:
        if policy_mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"policy_mode must be one of {sorted(self.SUPPORTED_MODES)}"
            )
        self.policy_mode = policy_mode
        resolved = [self._deployment_checkpoint(Path(value), policy_mode) for value in checkpoints]
        super().__init__(resolved, device)
        for checkpoint, policy in zip(resolved, self.policies, strict=True):
            shapes = getattr(policy.config, "input_features", None)
            if shapes is not None:
                feature = shapes.get("observation.state")
                shape = getattr(feature, "shape", None)
                if shape is not None and tuple(shape) != (12,):
                    raise ValueError(
                        f"Checkpoint {checkpoint} expects state {shape}, not [12]"
                    )

    @staticmethod
    def _deployment_checkpoint(path: Path, mode: str) -> Path:
        path = path.expanduser().resolve()
        candidates = [path, path / "pretrained_model"]
        for candidate in candidates:
            if candidate.is_dir() and any(
                (candidate / name).is_file()
                for name in ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")
            ):
                if mode == "force_dreaming" and candidate.name != "pretrained_model":
                    nested = candidate / "pretrained_model"
                    if nested.is_dir():
                        return nested
                return candidate
        raise FileNotFoundError(f"No deployable ACT pretrained_model under {path}")

    def predict(self, observation: ObservationSnapshot) -> tuple[np.ndarray, np.ndarray]:
        if observation.state.shape != (12,):
            raise RuntimeError(
                f"Force ACT requires 12D [q_robot, ft] state; got {observation.state.shape}"
            )

        return super().predict(observation)
