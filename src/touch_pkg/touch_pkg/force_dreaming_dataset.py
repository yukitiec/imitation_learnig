from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class ForceDreamingDataset(Dataset):
    """Attach future calibrated F/T chunks to a LeRobot ACT dataset."""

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
            raise ValueError("horizon must be positive")
        delta = {"action": [index / float(fps) for index in range(self.horizon)]}
        self.base = LeRobotDataset(repo_id, root=Path(root), delta_timestamps=delta)
        from .split_resolver import verify_lerobot_order
        verify_lerobot_order(episode_names, root)
        self.force_sequences: list[torch.Tensor] = []
        self.image_features = set(json.loads((Path(root) / 'meta' / 'info.json').read_text())['features'])
        # No custom image encoder is created here. ACT processes the four keys
        # with its standard shared visual backbone.
        prepared = Path(prepared_root)
        for name in episode_names:
            path = prepared / f"{name}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as archive:
                ft = np.asarray(archive["observation_ft"], dtype=np.float32)
            if ft.ndim != 2 or ft.shape[1] != 6 or not np.isfinite(ft).all():
                raise ValueError(f"{path}: observation_ft must be finite [T,6]")
            self.force_sequences.append(torch.from_numpy(ft))

        info = json.loads((Path(root) / "meta" / "info.json").read_text())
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
            raise IndexError(f"Invalid LeRobot episode_index {episode_index}")
        sequence = self.force_sequences[episode_index]
        if not 0 <= frame_index < len(sequence):
            raise IndexError(f"Invalid frame_index {frame_index} in episode {episode_index}")
        target = torch.zeros((self.horizon, 6), dtype=torch.float32)
        pad = torch.ones(self.horizon, dtype=torch.bool)
        # The paper predicts t+1 ... t+H, not the current wrench at t.
        available = max(0, min(self.horizon, len(sequence) - frame_index - 1))
        if available:
            target[:available] = sequence[frame_index + 1 : frame_index + 1 + available]
            pad[:available] = False
        item["future_ft"] = target
        item["future_ft_is_pad"] = pad
        return item
