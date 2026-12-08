from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .observation_buffer import ObservationSnapshot

DOF = 6


class ACTPolicyAdapter:
    """LeRobot ACT inference adapter for a single policy or seed ensemble."""

    def __init__(self, checkpoints: Iterable[str | Path], device: str = "cuda") -> None:
        from lerobot.policies.act.modeling_act import ACTPolicy

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.policies = []
        for value in checkpoints:
            checkpoint = self._resolve_checkpoint(Path(value))
            policy = ACTPolicy.from_pretrained(checkpoint)
            policy.eval().to(self.device)
            policy.reset()
            self.policies.append(policy)
        if not self.policies:
            raise ValueError("At least one ACT checkpoint is required")

    @staticmethod
    def _resolve_checkpoint(path: Path) -> Path:
        path = path.expanduser().resolve()
        candidates = (path, path / "pretrained_model")
        names = ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")
        for candidate in candidates:
            if candidate.is_dir() and any((candidate / name).is_file() for name in names):
                return candidate
        raise FileNotFoundError(f"No ACT weights under {path}")

    def reset(self) -> None:
        for policy in self.policies:
            policy.reset()

    def _image_tensor(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(
            self.device, dtype=torch.float32
        )
        return tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0)

    def _batch(self, observation: ObservationSnapshot) -> dict[str, torch.Tensor]:
        batch = {
            "observation.state": torch.as_tensor(
                observation.state, dtype=torch.float32, device=self.device
            ).unsqueeze(0),
            "observation.images.left": self._image_tensor(observation.left_rgb),
            "observation.images.right": self._image_tensor(observation.right_rgb),
        }
        if observation.ee_pose is not None:
            batch["observation.ee_pose"] = torch.as_tensor(
                observation.ee_pose, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        if observation.ee_twist is not None:
            batch["observation.ee_twist"] = torch.as_tensor(
                observation.ee_twist, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        if observation.force_torque is not None:
            batch["observation.ft"] = torch.as_tensor(
                observation.force_torque, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        return batch

    @torch.inference_mode()
    def predict(self, observation: ObservationSnapshot) -> tuple[np.ndarray, np.ndarray]:
        batch = self._batch(observation)
        predictions = []
        for policy in self.policies:
            action = policy.select_action(batch)
            action = action.detach().float().cpu().numpy().reshape(-1)
            if action.shape != (DOF,) or not np.all(np.isfinite(action)):
                raise RuntimeError(f"Invalid ACT action: shape={action.shape}")
            predictions.append(action)
        stacked = np.stack(predictions)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros(DOF)
        return mean.astype(np.float64), std.astype(np.float64)
