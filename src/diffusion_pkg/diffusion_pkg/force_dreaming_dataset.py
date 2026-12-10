from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ForceDreamingDataset(Dataset):
    def __init__(self, base, prepared_root, horizon, episode_names):
        self.base = base
        self.horizon = horizon
        self.ft = []
        for n in episode_names:
            with np.load(
                Path(prepared_root) / f"{n}.npz", allow_pickle=False
            ) as a:
                x = np.asarray(a["observation_ft"], np.float32)
            if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all():
                raise ValueError(f"Invalid F/T: {n}")
            self.ft.append(torch.from_numpy(x))

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x = self.base[i]
        e = int(torch.as_tensor(x["episode_index"]).item())
        t = int(torch.as_tensor(x["frame_index"]).item())
        seq = self.ft[e]
        y = torch.zeros(self.horizon, 6)
        pad = torch.ones(self.horizon, dtype=torch.bool)
        n = max(0, min(self.horizon, len(seq) - t - 1))
        if n:
            y[:n] = seq[t + 1 : t + 1 + n]
            pad[:n] = False
        x["future_ft"] = y
        x["future_ft_is_pad"] = pad
        return x
