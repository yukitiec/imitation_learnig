"""Image/state conditioned flow matching with checkpoint-owned normalization."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .normalization import MeanStdNormalizer


@dataclass
class FlowConfig:
    state_dim: int = 6
    action_dim: int = 6
    horizon: int = 30
    n_obs_steps: int = 2
    n_action_steps: int = 12
    hidden_dim: int = 256
    image_dim: int = 128
    layers: int = 4
    ode_steps: int = 8
    force_dreaming: bool = False

    def validate(self):
        if self.state_dim not in (6, 12) or self.action_dim != 6:
            raise ValueError("Expected state_dim=6/12 and action_dim=6")
        if not (1 <= self.n_action_steps <= self.horizon):
            raise ValueError("Invalid horizon or n_action_steps")
        if min(self.n_obs_steps, self.hidden_dim, self.image_dim, self.layers, self.ode_steps) < 1:
            raise ValueError("All network dimensions and ODE steps must be positive")


class ImageEncoder(nn.Module):
    def __init__(self, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.layers(x))


class FlowPolicy(nn.Module):
    """Public API accepts raw physical state/action and [0,1] RGB tensors."""
    def __init__(self, config: FlowConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.normalizer = MeanStdNormalizer(config.state_dim, config.action_dim)
        self.image_encoder = ImageEncoder(config.image_dim)
        cond_size = config.n_obs_steps * (config.state_dim + 2 * config.image_dim)
        self.condition = nn.Sequential(nn.Linear(cond_size, config.hidden_dim), nn.SiLU())
        self.input = nn.Linear(config.horizon * config.action_dim + config.hidden_dim + 1,
                               config.hidden_dim)
        self.blocks = nn.Sequential(*(ResidualBlock(config.hidden_dim) for _ in range(config.layers)))
        self.output = nn.Linear(config.hidden_dim, config.horizon * config.action_dim)
        self.force_head = (nn.Sequential(nn.Linear(config.hidden_dim, 512), nn.SiLU(),
                                         nn.Linear(512, 512), nn.SiLU(),
                                         nn.Linear(512, config.horizon * 6))
                           if config.force_dreaming else None)

    def encode(self, state, left, right):
        b, s, d = state.shape
        if (s, d) != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(f"Unexpected state shape {tuple(state.shape)}")
        if left.shape[:2] != (b, s) or right.shape[:2] != (b, s):
            raise ValueError("Image history and state history disagree")
        features = [state]
        for image in (left, right):
            if image.ndim != 5 or image.shape[2] != 3:
                raise ValueError(f"Expected [B,S,3,H,W], got {tuple(image.shape)}")
            features.append(self.image_encoder(image.reshape(-1, *image.shape[-3:])).reshape(b, s, -1))
        return self.condition(torch.cat(features, -1).reshape(b, -1))

    def velocity(self, x, t, cond):
        b = x.shape[0]
        h = self.input(torch.cat((x.reshape(b, -1), cond, t.reshape(b, 1)), -1))
        h = self.blocks(h)
        return self.output(h).reshape(b, self.config.horizon, self.config.action_dim)

    def forward(self, state, left, right, action, *, future_ft=None,
                force_weight=0.0, action_mask=None, force_mask=None):
        self.normalizer.require_fitted()
        action = self.normalizer.normalize_action(action)
        cond = self.encode(self.normalizer.normalize_state(state), left, right)
        x0 = torch.randn_like(action)
        t = torch.rand(action.shape[0], device=action.device, dtype=action.dtype)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * action
        sq = (self.velocity(xt, t, cond) - (action - x0)).square()
        if action_mask is None:
            flow_loss = sq.mean()
        else:
            mask = action_mask.to(sq.dtype).unsqueeze(-1)
            flow_loss = (sq * mask).sum() / (mask.sum() * sq.shape[-1]).clamp_min(1)
        force_loss = flow_loss.new_zeros(())
        if self.force_head is not None:
            if future_ft is None:
                raise ValueError("Force-dreaming requires future_ft targets")
            pred = self.force_head(cond).reshape(-1, self.config.horizon, 6)
            target = self.normalizer.normalize_force(future_ft)
            element_loss = F.smooth_l1_loss(pred, target, reduction="none")
            if force_mask is None:
                force_loss = element_loss.mean()
            else:
                mask = force_mask.to(element_loss.dtype).unsqueeze(-1)
                force_loss = (element_loss * mask).sum() / (mask.sum() * 6).clamp_min(1)
        return flow_loss + float(force_weight) * force_loss, flow_loss.detach(), force_loss.detach()

    def loss(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def sample(self, state, left, right, *, steps=None, noise=None):
        self.normalizer.require_fitted()
        cond = self.encode(self.normalizer.normalize_state(state), left, right)
        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        x = torch.randn(shape, device=state.device, dtype=state.dtype) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f"Noise shape {tuple(x.shape)} != {shape}")
        count = self.config.ode_steps if steps is None else int(steps)
        if count < 1:
            raise ValueError("ODE steps must be positive")
        for i in range(count):
            t = torch.full((shape[0],), i / count, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, cond) / count
        return self.normalizer.denormalize_action(x)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.normalizer.require_fitted()
        torch.save(self.state_dict(), directory / "model.pt")
        (directory / "config.json").write_text(json.dumps(asdict(self.config), indent=2))

    @classmethod
    def load(cls, directory, device="cpu"):
        directory = Path(directory)
        config = FlowConfig(**json.loads((directory / "config.json").read_text()))
        model = cls(config)
        model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True), strict=True)
        model.normalizer.require_fitted()
        return model.to(device).eval()
