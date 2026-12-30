"""Dataset wrapper attaching future calibrated wrench chunks (t+1 .. t+H) for Diffusion.

Wrench targets remain in calibrated physical units (N, N*m) in this dataset and
are standardized in the training loop using the training split's
``observation.state[-6:]`` statistics. Frame ``t`` is strictly excluded because
it is already supplied in the observation conditioning history.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class ForceDreamingDataset(Dataset):
    """Attach future calibrated 6-D wrench sequences to a ``LeRobotDataset``."""

    def __init__(
        self,
        base: Any,
        prepared_root: str | Path,
        horizon: int,
        episode_names: Sequence[str],
    ) -> None:
        self.base = base
        self.horizon = int(horizon)
        if self.horizon < 1:
            raise ValueError(f"horizon must be positive, got {horizon}")

        names = list(episode_names)
        if not names:
            raise ValueError("episode_names must be non-empty")

        base_num_episodes = getattr(base, "num_episodes", None)
        if base_num_episodes is not None and int(base_num_episodes) != len(names):
            raise ValueError(
                f"Episode count mismatch: LeRobotDataset has {base_num_episodes}, "
                f"but {len(names)} prepared episodes were resolved"
            )

        prepared_dir = Path(prepared_root).expanduser().resolve()
        self.ft_sequences: list[torch.Tensor] = []
        for episode_name in names:
            npz_path = prepared_dir / f"{episode_name}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(
                    f"Missing prepared wrench archive: {npz_path}. "
                    "Run touch_runner prepare first."
                )
            with np.load(npz_path, allow_pickle=False) as archive:
                if "observation_ft" not in archive:
                    raise ValueError(f"{npz_path}: missing 'observation_ft' array")
                wrench = np.asarray(archive["observation_ft"], dtype=np.float32)

            if wrench.ndim != 2 or wrench.shape[1] != 6 or not np.isfinite(wrench).all():
                raise ValueError(
                    f"{npz_path}: observation_ft must be finite [T, 6], got {wrench.shape}"
                )
            self.ft_sequences.append(torch.from_numpy(wrench))

    def __len__(self) -> int:
        return len(self.base)

    @staticmethod
    def _scalar(value: Any) -> int:
        if torch.is_tensor(value):
            return int(value.reshape(-1)[0].item())
        return int(np.asarray(value).reshape(-1)[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        episode_idx = self._scalar(item["episode_index"])
        frame_idx = self._scalar(item["frame_index"])

        if not 0 <= episode_idx < len(self.ft_sequences):
            raise IndexError(
                f"Invalid LeRobot episode_index {episode_idx} "
                f"(expected 0..{len(self.ft_sequences) - 1})"
            )
        sequence = self.ft_sequences[episode_idx]
        if not 0 <= frame_idx < len(sequence):
            raise IndexError(
                f"Invalid frame_index {frame_idx} for episode {episode_idx} "
                f"(length {len(sequence)})"
            )

        target = torch.zeros((self.horizon, 6), dtype=torch.float32)
        is_pad = torch.ones(self.horizon, dtype=torch.bool)

        # Strictly future wrenches: t+1 .. t+horizon (zero-padded past episode end).
        available = max(0, min(self.horizon, len(sequence) - frame_idx - 1))
        if available > 0:
            target[:available] = sequence[frame_idx + 1 : frame_idx + 1 + available]
            is_pad[:available] = False

        item["future_ft"] = target
        item["future_ft_is_pad"] = is_pad
        return item