"""Per-channel MEAN_STD normalization persisted inside model.state_dict()."""
from __future__ import annotations

import torch
from torch import nn


class MeanStdNormalizer(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = float(epsilon)
        for name, size in (("state", state_dim), ("action", action_dim), ("force", 6)):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, *, state_mean, state_std, action_mean, action_std,
            force_mean=None, force_std=None):
        values = dict(state_mean=state_mean, state_std=state_std,
                      action_mean=action_mean, action_std=action_std)
        if force_mean is not None:
            values["force_mean"] = force_mean
        if force_std is not None:
            values["force_std"] = force_std
        for name, value in values.items():
            buffer = getattr(self, name)
            tensor = torch.as_tensor(value, dtype=buffer.dtype, device=buffer.device)
            if tensor.shape != buffer.shape or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid {name}: {tuple(tensor.shape)}")
            if name.endswith("_std"):
                tensor = tensor.clamp_min(self.epsilon)
            buffer.copy_(tensor)
        self.fitted.fill_(True)

    def require_fitted(self):
        if not bool(self.fitted.item()):
            raise RuntimeError("Missing fitted MEAN_STD statistics in checkpoint")

    def normalize_state(self, x):
        self.require_fitted()
        return (x - self.state_mean) / self.state_std

    def normalize_action(self, x):
        self.require_fitted()
        return (x - self.action_mean) / self.action_std

    def denormalize_action(self, x):
        self.require_fitted()
        return x * self.action_std + self.action_mean

    def normalize_force(self, x):
        self.require_fitted()
        return (x - self.force_mean) / self.force_std

    def denormalize_force(self, x):
        self.require_fitted()
        return x * self.force_std + self.force_mean
