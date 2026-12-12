"""Streaming per-channel training-only statistics, excluding padded targets."""
from __future__ import annotations

import json
from pathlib import Path
import torch


class RunningStats:
    def __init__(self, channels):
        self.count = 0
        self.mean = torch.zeros(channels, dtype=torch.float64)
        self.m2 = torch.zeros(channels, dtype=torch.float64)

    def update(self, values, valid=None):
        x = torch.as_tensor(values, dtype=torch.float64).reshape(-1, self.mean.numel())
        if valid is not None:
            mask = torch.as_tensor(valid, dtype=torch.bool).reshape(-1)
            if len(mask) != len(x):
                raise ValueError("Validity mask length mismatch")
            x = x[mask]
        if not len(x):
            return
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite training data")
        n = len(x)
        batch_mean = x.mean(0)
        batch_m2 = (x - batch_mean).square().sum(0)
        total = self.count + n
        delta = batch_mean - self.mean
        self.m2 += batch_m2 + delta.square() * (self.count * n / total)
        self.mean += delta * (n / total)
        self.count = total

    def result(self):
        if self.count == 0:
            raise ValueError("No valid training samples")
        return self.mean.float(), (self.m2 / self.count).sqrt().clamp_min(1e-6).float()


def fit_training_stats(model, dataset):
    """Fit only on the provided training dataset; never pass validation data."""
    state = RunningStats(model.config.state_dim)
    action = RunningStats(model.config.action_dim)
    force = RunningStats(6)
    for index in range(len(dataset)):
        row = dataset[index]
        state.update(row["state"], row.get("state_valid"))
        action.update(row["action"], row.get("action_valid"))
        if model.config.force_dreaming:
            if "future_ft" not in row:
                raise ValueError("Missing future_ft for force-dreaming statistics")
            force.update(row["future_ft"], row.get("force_valid"))
    sm, ss = state.result()
    am, ast = action.result()
    fm, fs = force.result() if model.config.force_dreaming else (torch.zeros(6), torch.ones(6))
    model.normalizer.fit(state_mean=sm, state_std=ss, action_mean=am,
                         action_std=ast, force_mean=fm, force_std=fs)
    return {"state_mean": sm.tolist(), "state_std": ss.tolist(),
            "action_mean": am.tolist(), "action_std": ast.tolist(),
            "force_mean": fm.tolist(), "force_std": fs.tolist(),
            "state_count": state.count, "action_count": action.count,
            "force_count": force.count}


def write_stats(path, stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
