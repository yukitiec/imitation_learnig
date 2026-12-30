"""Dataset wrapper attaching future calibrated wrench chunks (t+1 .. t+H) to LeRobot ACT.

Wrench targets remain in calibrated physical units (N, N*m) here and are
standardized during training using the training split's ``observation.state[-6:]``
statistics so they share the exact normalization scale as the policy's wrench input.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .split_resolver import verify_lerobot_order


class ForceDreamingDataset(Dataset):
    """Wrap a LeRobotDataset and attach future calibrated 6-D wrench sequences."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        prepared_root: str | Path,
        horizon: int,
        fps: float,
        episode_names: list[str],
    ) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.horizon = int(horizon)
        if self.horizon < 1:
            raise ValueError(f"horizon must be positive, got {horizon}")

        fps_val = float(fps)
        if not math.isfinite(fps_val) or fps_val <= 0.0:
            raise ValueError(f"fps must be finite and positive, got {fps}")

        root_path = Path(root)
        prepared_path = Path(prepared_root)

        # Request action chunks [t, t+1, ..., t+H-1] from LeRobotDataset.
        delta_timestamps = {
            "action": [offset / fps_val for offset in range(self.horizon)]
        }
        self.base = LeRobotDataset(
            repo_id,
            root=root_path,
            delta_timestamps=delta_timestamps,
        )

        # Verify 1-to-1 episode ordering between LeRobotDataset and prepared NPZs.
        verify_lerobot_order(episode_names, root_path)

        info = json.loads((root_path / "meta" / "info.json").read_text(encoding="utf-8"))
        # Standard ACT shares its visual backbone across all present camera/flow keys.
        self.image_features: set[str] = set(info["features"])

        self.force_sequences: list[torch.Tensor] = []
        for name in episode_names:
            npz_path = prepared_path / f"{name}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing prepared wrench archive: {npz_path}")
            with np.load(npz_path, allow_pickle=False) as archive:
                ft = np.asarray(archive["observation_ft"], dtype=np.float32)
            if ft.ndim != 2 or ft.shape[1] != 6 or not np.isfinite(ft).all():
                raise ValueError(f"{npz_path}: observation_ft must be finite [T, 6]")
            self.force_sequences.append(torch.from_numpy(ft))

        if int(info["total_episodes"]) != len(self.force_sequences):
            raise ValueError(
                "Prepared/LeRobot episode count mismatch: "
                f"{len(self.force_sequences)} vs {info['total_episodes']}"
            )

    def __len__(self) -> int:
        return len(self.base)

    @staticmethod
    def _scalar(value: Any) -> int:
        if torch.is_tensor(value):
            return int(value.reshape(-1)[0].item())
        return int(np.asarray(value).reshape(-1)[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        episode_index = self._scalar(item["episode_index"])
        frame_index = self._scalar(item["frame_index"])

        if not 0 <= episode_index < len(self.force_sequences):
            raise IndexError(f"Invalid LeRobot episode_index: {episode_index}")
        sequence = self.force_sequences[episode_index]
        if not 0 <= frame_index < len(sequence):
            raise IndexError(
                f"Invalid frame_index {frame_index} for episode {episode_index} "
                f"(length {len(sequence)})"
            )

        target = torch.zeros((self.horizon, 6), dtype=torch.float32)
        pad = torch.ones(self.horizon, dtype=torch.bool)

        # Force Dreaming predicts future wrenches at t+1 .. t+H (strictly excluding
        # current frame t, which is already given in observation.state[-6:]).
        available = max(0, min(self.horizon, len(sequence) - frame_index - 1))
        if available > 0:
            target[:available] = sequence[frame_index + 1 : frame_index + 1 + available]
            pad[:available] = False

        item["future_ft"] = target
        item["future_ft_is_pad"] = pad
        return item