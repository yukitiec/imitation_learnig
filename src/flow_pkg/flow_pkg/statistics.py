"""Training-only per-channel statistics with optional padding masks."""
from __future__ import annotations
import json
from pathlib import Path
import torch

class RunningStats:
    def __init__(self, channels):
        self.count = 0
        self.mean = torch.zeros(channels, dtype=torch.float64)
        self.m2 = torch.zeros(channels, dtype=torch.float64)
        self.minimum = torch.full((channels,), float('inf'), dtype=torch.float64)
        self.maximum = torch.full((channels,), float('-inf'), dtype=torch.float64)

    def update(self, values, valid=None):
        x = torch.as_tensor(values, dtype=torch.float64).reshape(-1, self.mean.numel())
        if valid is not None:
            mask = torch.as_tensor(valid, dtype=torch.bool).reshape(-1)
            if mask.numel() != len(x):
                raise ValueError('Validity mask shape mismatch')
            x = x[mask]
        if not len(x):
            return
        if not torch.isfinite(x).all():
            raise ValueError('Nonfinite dataset feature')
        n = len(x)
        batch_mean = x.mean(0)
        delta = batch_mean-self.mean
        total = self.count+n
        self.m2 += (x-batch_mean).square().sum(0) + delta.square()*(self.count*n/total)
        self.mean += delta*n/total
        self.minimum = torch.minimum(self.minimum, x.min(0).values)
        self.maximum = torch.maximum(self.maximum, x.max(0).values)
        self.count = total

    def result(self):
        if not self.count:
            raise ValueError('Empty statistics')
        return self.mean.float(), (self.m2/self.count).sqrt().clamp_min(1e-6).float()


def fit_training_stats(model, dataset):
    state = RunningStats(model.config.state_dim)
    action = RunningStats(model.config.action_dim)
    force = RunningStats(6)
    for index in range(len(dataset)):
        row = dataset[index]
        state.update(row['state'], row.get('state_valid'))
        action.update(row['action'], row.get('action_valid'))
        if model.config.force_dreaming:
            if 'future_ft' not in row:
                raise ValueError('Missing future_ft for force dreaming')
            force.update(row['future_ft'], row.get('force_valid'))
    sm, ss = state.result()
    am, ast = action.result()
    fm, fs = force.result() if model.config.force_dreaming else (torch.zeros(6), torch.ones(6))
    model.normalizer.fit(state_mean=sm, state_std=ss, action_mean=am, action_std=ast,
                         state_min=state.minimum.float(), state_max=state.maximum.float(),
                         action_min=action.minimum.float(), action_max=action.maximum.float(),
                         force_mean=fm, force_std=fs)
    return {'normalization_mode': model.normalizer.mode,
            'state_mean': sm.tolist(), 'state_std': ss.tolist(),
            'state_min': state.minimum.tolist(), 'state_max': state.maximum.tolist(),
            'action_mean': am.tolist(), 'action_std': ast.tolist(),
            'action_min': action.minimum.tolist(), 'action_max': action.maximum.tolist(),
            'force_mean': fm.tolist(), 'force_std': fs.tolist(),
            'state_count': state.count, 'action_count': action.count, 'force_count': force.count}


def write_stats(path, stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding='utf-8')
