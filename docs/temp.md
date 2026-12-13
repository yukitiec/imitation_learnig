Please fully implement these files​‌ by reflecting the above updates
- model.py
- normalization.py
- statistics.py
- lerobot_vision.py
- lerobot_backbone.py
- evaluate_figures.py

## flow_pkg/flow_pkg/model.py
```python
"""Conditional flow matching with temporal 1D U-Net and action-conditioned F/T head.

The U-Net uses the same broad architecture as LeRobot Diffusion Policy's
conditional temporal U-Net (1D residual down/up blocks and FiLM conditioning),
with an independent implementation to avoid relying on private LeRobot APIs.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math

import torch
from torch import nn
import torch.nn.functional as F

from .normalization import MeanStdNormalizer
from .lerobot_backbone import LeRobotConditionalUNet
from .lerobot_vision import LeRobotVisionEncoder


@dataclass
class FlowConfig:
    state_dim: int = 6
    action_dim: int = 6
    horizon: int = 32
    n_obs_steps: int = 2
    n_action_steps: int = 6
    hidden_dim: int = 256
    image_dim: int = 128
    layers: int = 4  # legacy config compatibility; not used by U-Net
    ode_steps: int = 16
    force_dreaming: bool = False
    architecture: str = 'lerobot_conditional_unet1d'
    unet_down_dims: tuple[int, ...] = (128, 256, 512)
    unet_kernel_size: int = 5
    unet_groups: int = 8
    time_embed_dim: int = 128
    force_hidden_dim: int = 256
    force_action_detach: bool = False
    normalization_mode: str = "MIN_MAX"
    vision_backbone: str = "resnet18"
    image_size: tuple[int, int] = (512, 512)

    def validate(self):
        if self.state_dim not in (6, 12) or self.action_dim != 6:
            raise ValueError('Expected 6/12 state dimensions and six action dimensions')
        if not (1 <= self.n_action_steps <= self.horizon):
            raise ValueError('Invalid horizon or execution length')
        if self.architecture not in ('conditional_unet1d', 'lerobot_conditional_unet1d'):
            raise ValueError('Only conditional_unet1d is supported')
        if len(self.unet_down_dims) < 2 or any(d < 8 or d % self.unet_groups for d in self.unet_down_dims):
            raise ValueError('U-Net channels must be divisible by group count')
        if self.unet_kernel_size % 2 != 1 or self.unet_kernel_size < 3:
            raise ValueError('U-Net kernel size must be odd and >= 3')
        if min(self.n_obs_steps, self.image_dim, self.ode_steps, self.time_embed_dim) < 1:
            raise ValueError('Invalid configuration')


class ImageEncoder(nn.Module):
    """Compact shared visual encoder. Swap for LeRobot RGB encoder for exact parity."""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, dim),
        )

    def forward(self, x):
        return self.net(x)


class SinusoidalTime(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        if half < 1:
            raise ValueError('time embedding too small')
        scales = torch.exp(torch.arange(half, device=t.device, dtype=t.dtype) *
                           (-math.log(10000) / max(half - 1, 1)))
        phase = t[:, None] * scales[None] * 1000.0
        result = torch.cat((phase.sin(), phase.cos()), dim=-1)
        return F.pad(result, (0, self.dim - result.shape[-1]))


class FiLMResBlock(nn.Module):
    def __init__(self, input_dim, output_dim, condition_dim, kernel, groups):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, output_dim, kernel, padding=kernel // 2)
        self.norm1 = nn.GroupNorm(groups, output_dim)
        self.cond = nn.Linear(condition_dim, output_dim * 2)
        self.conv2 = nn.Conv1d(output_dim, output_dim, kernel, padding=kernel // 2)
        self.norm2 = nn.GroupNorm(groups, output_dim)
        self.skip = nn.Conv1d(input_dim, output_dim, 1) if input_dim != output_dim else nn.Identity()

    def forward(self, x, condition):
        y = self.norm1(self.conv1(x))
        scale, shift = self.cond(condition).chunk(2, dim=-1)
        y = F.silu(y * (1 + scale[..., None]) + shift[..., None])
        y = self.norm2(self.conv2(y))
        return F.silu(y + self.skip(x))


class ConditionalUNet1D(nn.Module):
    def __init__(self, action_dim, condition_dim, channels, kernel, groups):
        super().__init__()
        self.down = nn.ModuleList()
        previous = action_dim
        for dim in channels:
            self.down.append(FiLMResBlock(previous, dim, condition_dim, kernel, groups))
            previous = dim
        self.middle = FiLMResBlock(channels[-1], channels[-1], condition_dim, kernel, groups)
        self.up = nn.ModuleList()
        previous = channels[-1]
        for dim in reversed(channels[:-1]):
            self.up.append(FiLMResBlock(previous + dim, dim, condition_dim, kernel, groups))
            previous = dim
        self.output = nn.Conv1d(previous, action_dim, 1)

    def forward(self, x, condition):
        # [B,H,A] -> [B,A,H]. Adaptive interpolation supports non-power-of-two horizons.
        y = x.transpose(1, 2)
        skips = []
        for index, block in enumerate(self.down):
            y = block(y, condition)
            if index < len(self.down) - 1:
                skips.append(y)
                y = F.avg_pool1d(y, kernel_size=2, stride=2, ceil_mode=True)
        y = self.middle(y, condition)
        for block in self.up:
            skip = skips.pop()
            y = F.interpolate(y, size=skip.shape[-1], mode='nearest')
            y = block(torch.cat((y, skip), dim=1), condition)
        return self.output(y).transpose(1, 2)


class ActionConditionedForceHead(nn.Module):
    """Predict future wrench from observation AND a candidate action trajectory."""
    def __init__(self, cond_dim, action_dim, hidden):
        super().__init__()
        self.action_encoder = nn.Sequential(nn.Conv1d(action_dim, hidden, 3, padding=1),
                                            nn.SiLU(), nn.Conv1d(hidden, hidden, 3, padding=1))
        self.condition = nn.Linear(cond_dim, hidden)
        self.head = nn.Sequential(nn.Conv1d(hidden, hidden, 3, padding=1), nn.SiLU(),
                                  nn.Conv1d(hidden, 6, 1))

    def forward(self, condition, normalized_action):
        x = self.action_encoder(normalized_action.transpose(1, 2))
        x = x + self.condition(condition)[..., None]
        return self.head(F.silu(x)).transpose(1, 2)


class FlowPolicy(nn.Module):
    def __init__(self, config: FlowConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.normalizer = MeanStdNormalizer(config.state_dim, config.action_dim, mode=config.normalization_mode)
        self.image_encoder = LeRobotVisionEncoder(
            image_size=tuple(config.image_size), backbone=config.vision_backbone
        )
        visual_dim = self.image_encoder.feature_dim
        cond_dim = config.n_obs_steps * (config.state_dim + 2 * visual_dim)
        self.observation_encoder = nn.Sequential(nn.Linear(cond_dim, config.hidden_dim), nn.SiLU())
        self.time_embedding = nn.Sequential(SinusoidalTime(config.time_embed_dim),
                                            nn.Linear(config.time_embed_dim, config.hidden_dim), nn.SiLU(),
                                            nn.Linear(config.hidden_dim, config.hidden_dim))
        if config.architecture == 'lerobot_conditional_unet1d':
            self.unet = LeRobotConditionalUNet(
                action_dim=config.action_dim, global_cond_dim=config.hidden_dim,
                horizon=config.horizon, n_obs_steps=config.n_obs_steps,
                n_action_steps=config.n_action_steps,
                down_dims=tuple(config.unet_down_dims),
                kernel_size=config.unet_kernel_size, n_groups=config.unet_groups,
                time_embed_dim=config.time_embed_dim,
            )
        else:
            self.unet = ConditionalUNet1D(
                config.action_dim, config.hidden_dim, tuple(config.unet_down_dims),
                config.unet_kernel_size, config.unet_groups,
            )
        self.force_head = (ActionConditionedForceHead(config.hidden_dim, config.action_dim,
                                                     config.force_hidden_dim)
                           if config.force_dreaming else None)

    def encode(self, state, left, right):
        b, s, d = state.shape
        if (s, d) != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(f'Invalid state shape {tuple(state.shape)}')
        parts = [state]
        for image in (left, right):
            if image.ndim != 5 or image.shape[:3] != (b, s, 3):
                raise ValueError(f'Invalid RGB history {tuple(image.shape)}')
            parts.append(self.image_encoder(image.reshape(-1, *image.shape[-3:])).reshape(b, s, -1))
        return self.observation_encoder(torch.cat(parts, dim=-1).reshape(b, -1))

    def velocity(self, x, t, condition):
        if self.config.architecture == 'lerobot_conditional_unet1d':
            return self.unet(x, t, condition)
        return self.unet(x, condition + self.time_embedding(t))

    def predict_force(self, condition, physical_action):
        if self.force_head is None:
            raise RuntimeError('Checkpoint has no force prediction head')
        normalized = self.normalizer.normalize_action(physical_action)
        return self.normalizer.denormalize_force(self.force_head(condition, normalized))

    def forward(self, state, left, right, action, *, future_ft=None,
                force_weight=0.0, action_mask=None, force_mask=None):
        self.normalizer.require_fitted()
        target = self.normalizer.normalize_action(action)
        condition = self.encode(self.normalizer.normalize_state(state), left, right)
        x0 = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * target
        prediction = self.velocity(xt, t, condition)
        squared = (prediction - (target - x0)).square()
        if action_mask is None:
            flow_loss = squared.mean()
        else:
            valid = action_mask.to(squared.dtype).unsqueeze(-1)
            flow_loss = (squared * valid).sum() / (valid.sum() * squared.shape[-1]).clamp_min(1)
        force_loss = flow_loss.new_zeros(())
        if self.force_head is not None:
            if future_ft is None:
                raise ValueError('Force dreaming requires future_ft supervision')
            # Reconstruct the model's current action estimate, not the ground-truth
            # action. This reduces teacher-forcing mismatch at deployment.
            estimated_action = xt + (1 - t[:, None, None]) * prediction
            if self.config.force_action_detach:
                estimated_action = estimated_action.detach()
            forecast = self.force_head(condition, estimated_action)
            target_force = self.normalizer.normalize_force(future_ft)
            elementwise = F.smooth_l1_loss(forecast, target_force, reduction='none')
            if force_mask is None:
                force_loss = elementwise.mean()
            else:
                valid = force_mask.to(elementwise.dtype).unsqueeze(-1)
                force_loss = (elementwise * valid).sum() / (valid.sum() * 6).clamp_min(1)
        return flow_loss + float(force_weight) * force_loss, flow_loss.detach(), force_loss.detach()

    def loss(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def sample(self, state, left, right, *, steps=None, noise=None, return_force=False):
        self.normalizer.require_fitted()
        condition = self.encode(self.normalizer.normalize_state(state), left, right)
        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        x = torch.randn(shape, device=state.device, dtype=state.dtype) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f'Noise shape {tuple(x.shape)} does not match {shape}')
        count = self.config.ode_steps if steps is None else int(steps)
        if count < 1:
            raise ValueError('ODE steps must be positive')
        for index in range(count):
            t = torch.full((shape[0],), index / count, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, condition) / count
        actions = self.normalizer.denormalize_action(x)
        if return_force:
            return actions, self.predict_force(condition, actions)
        return actions

    def save(self, directory):
        self.normalizer.require_fitted()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / 'model.pt')
        (directory / 'config.json').write_text(json.dumps(asdict(self.config), indent=2))

    @classmethod
    def load(cls, directory, device='cpu'):
        directory = Path(directory)
        config = FlowConfig(**json.loads((directory / 'config.json').read_text()))
        model = cls(config)
        model.load_state_dict(torch.load(directory / 'model.pt', map_location='cpu', weights_only=True), strict=True)
        model.normalizer.require_fitted()
        return model.to(device).eval()

```

## flow_pkg/flow_pkg/normalization.py
```python
"""Checkpoint-owned state/action MIN_MAX or MEAN_STD normalization.

MIN_MAX maps observed training extrema to [-1, 1], with no inference clipping.
"""
from __future__ import annotations
import torch
from torch import nn

class MeanStdNormalizer(nn.Module):
    def __init__(self, state_dim, action_dim, epsilon=1e-6, mode='MIN_MAX'):
        super().__init__()
        self.epsilon = float(epsilon)
        self.mode = str(mode).upper()
        if self.mode not in ('MIN_MAX', 'MEAN_STD'):
            raise ValueError(f'Unknown normalization mode {mode}')
        for name, size in (('state', state_dim), ('action', action_dim), ('force', 6)):
            for suffix, default in (('mean', 0.), ('std', 1.), ('min', -1.), ('max', 1.)):
                self.register_buffer(f'{name}_{suffix}', torch.full((size,), default))
        self.register_buffer('fitted', torch.tensor(False))

    @torch.no_grad()
    def fit(self, *, state_mean, state_std, action_mean, action_std,
            force_mean=None, force_std=None, state_min=None, state_max=None,
            action_min=None, action_max=None, force_min=None, force_max=None):
        values = locals().copy()
        values.pop('self')
        for name in ('state', 'action', 'force'):
            for suffix in ('mean', 'std', 'min', 'max'):
                key = f'{name}_{suffix}'
                value = values.get(key)
                if value is None:
                    if self.mode == 'MIN_MAX' and name != 'force':
                        raise ValueError(f'MIN_MAX requires {key}')
                    continue
                target = getattr(self, key)
                tensor = torch.as_tensor(value, dtype=target.dtype, device=target.device)
                if tensor.shape != target.shape or not torch.isfinite(tensor).all():
                    raise ValueError(f'Invalid {key}: {tuple(tensor.shape)}')
                if suffix == 'std':
                    tensor = tensor.clamp_min(self.epsilon)
                target.copy_(tensor)
        for name in ('state', 'action'):
            if self.mode == 'MIN_MAX' and torch.any(getattr(self, name+'_max') < getattr(self, name+'_min')):
                raise ValueError(f'Invalid {name} extrema')
        self.fitted.fill_(True)

    def require_fitted(self):
        if not bool(self.fitted.item()):
            raise RuntimeError('Checkpoint normalization statistics are not fitted')

    def _norm(self, x, name):
        self.require_fitted()
        if self.mode == 'MEAN_STD' or name == 'force':
            return (x - getattr(self, name+'_mean')) / getattr(self, name+'_std')
        low, high = getattr(self, name+'_min'), getattr(self, name+'_max')
        return 2 * (x - low) / (high-low).clamp_min(self.epsilon) - 1

    def _denorm(self, x, name):
        self.require_fitted()
        if self.mode == 'MEAN_STD' or name == 'force':
            return x * getattr(self, name+'_std') + getattr(self, name+'_mean')
        low, high = getattr(self, name+'_min'), getattr(self, name+'_max')
        return (x+1) * (high-low).clamp_min(self.epsilon)/2 + low

    def normalize_state(self, x): return self._norm(x, 'state')
    def normalize_action(self, x): return self._norm(x, 'action')
    def denormalize_action(self, x): return self._denorm(x, 'action')
    def normalize_force(self, x): return self._norm(x, 'force')
    def denormalize_force(self, x): return self._denorm(x, 'force')

```


## flow_pkg/flow_pkg/statistics.py
```python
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
        self.minimum = torch.full((channels,), float('inf'), dtype=torch.float64)
        self.maximum = torch.full((channels,), float('-inf'), dtype=torch.float64)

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
        self.minimum = torch.minimum(self.minimum, x.min(dim=0).values)
        self.maximum = torch.maximum(self.maximum, x.max(dim=0).values)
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
                         action_std=ast, force_mean=fm, force_std=fs,
                         state_min=state.minimum.float(), state_max=state.maximum.float(),
                         action_min=action.minimum.float(), action_max=action.maximum.float())
    return {"normalization_mode": model.normalizer.mode,
            "state_min": state.minimum.tolist(), "state_max": state.maximum.tolist(),
            "action_min": action.minimum.tolist(), "action_max": action.maximum.tolist(),
            "state_mean": sm.tolist(), "state_std": ss.tolist(),
            "action_mean": am.tolist(), "action_std": ast.tolist(),
            "force_mean": fm.tolist(), "force_std": fs.tolist(),
            "state_count": state.count, "action_count": action.count,
            "force_count": force.count}


def write_stats(path, stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

```


## flow_pkg/flow_pkg/lerobot_vision.py
```python
"""Use the installed LeRobot DiffusionRgbEncoder (ResNet18 + spatial softmax).

Pinned LeRobot APIs must be checked by the training-container smoke test.
"""
from __future__ import annotations
from torch import nn

class LeRobotVisionEncoder(nn.Module):
    def __init__(self, image_size=(512, 512), backbone='resnet18'):
        super().__init__()
        from lerobot.configs import FeatureType, PolicyFeature
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
        height, width = image_size
        cfg = DiffusionConfig(
            input_features={
                'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(6,)),
                'observation.images.left': PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width)),
                'observation.images.right': PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width)),
            },
            output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
            vision_backbone=backbone,
            use_separate_rgb_encoder_per_camera=False,
        )
        self.encoder = DiffusionRgbEncoder(cfg)
        self.feature_dim = int(self.encoder.feature_dim)

    def forward(self, images):
        return self.encoder(images)

```

## flow_pkg/flow_pkg/lerobot_backbone.py
```python
"""LeRobot's exact temporal U-Net reused for CFM velocity prediction."""
from __future__ import annotations
import torch
from torch import nn

class LeRobotConditionalUNet(nn.Module):
    def __init__(self, *, action_dim, global_cond_dim, horizon, n_obs_steps,
                 n_action_steps, down_dims, kernel_size, n_groups, time_embed_dim):
        from lerobot.configs import FeatureType, PolicyFeature
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionConditionalUnet1d
        super().__init__()
        cfg = DiffusionConfig(
            input_features={'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(global_cond_dim,))},
            output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
            horizon=horizon, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps,
            down_dims=tuple(down_dims), kernel_size=kernel_size, n_groups=n_groups,
            diffusion_step_embed_dim=time_embed_dim, use_film_scale_modulation=True,
        )
        self.unet = DiffusionConditionalUnet1d(cfg, global_cond_dim=global_cond_dim)

    def forward(self, trajectory: torch.Tensor, t: torch.Tensor, condition: torch.Tensor):
        return self.unet(trajectory, t * 100.0, global_cond=condition)

```

## flow_pkg/flow_pkg/runner.py
```python
"""Flow training and deterministic-noise evaluation with model-owned MEAN_STD."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import FlowDataset
from .model import FlowConfig, FlowPolicy
from .statistics import fit_training_stats, write_stats


# ============================================================
# Configuration
# ============================================================

def read_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""

    with open(path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    return config


def dataset_from_config(
    cfg: dict[str, Any],
    model_config: FlowConfig,
) -> FlowDataset:
    """Construct the dataset using the existing FlowDataset interface."""

    data_cfg = cfg["dataset"]

    return FlowDataset(
        data_cfg["repo_id"],
        data_cfg["root"],
        model_config,
        int(data_cfg.get("fps", 60)),
    )


def resolve_device(name: str) -> torch.device:
    """Validate and return the requested PyTorch device."""

    device = torch.device(name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device '{name}' requested, but CUDA is unavailable."
        )

    return device


def synchronize_device(device: torch.device) -> None:
    """Synchronize CUDA when accurate timing is required."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ============================================================
# Weights & Biases
# ============================================================

def initialize_wandb(
    cfg: dict[str, Any],
    seed: int,
    output_dir: Path,
):
    """Initialize W&B only when training.wandb is true."""

    training_cfg = cfg["training"]
    enabled = training_cfg.get("wandb", False)

    if not isinstance(enabled, bool):
        raise ValueError(
            "training.wandb must be a YAML boolean: true or false."
        )

    if not enabled:
        print("[W&B] Disabled.", flush=True)
        return None

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B is enabled but not installed. "
            "Install it using: python3 -m pip install wandb"
        ) from exc

    project = training_cfg.get("wandb_project", "flow_policy")
    entity = training_cfg.get("wandb_entity")
    run_name = training_cfg.get("wandb_run_name")

    if not run_name:
        experiment = Path(cfg["output"]["directory"]).name
        run_name = f"{experiment}_seed_{seed}"

    mode = training_cfg.get("wandb_mode", "online")

    if mode not in ("online", "offline", "disabled"):
        raise ValueError(
            "training.wandb_mode must be online, offline, or disabled."
        )

    run = wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        dir=str(output_dir),
        config={
            **cfg,
            "seed": seed,
        },
        mode=mode,
    )

    if run is None:
        raise RuntimeError("W&B initialization returned no run.")

    print(
        f"[W&B] Initialized: {run_name} (mode={mode})",
        flush=True,
    )

    return run


# ============================================================
# Training utilities
# ============================================================

def next_batch(iterator, loader):
    """Retrieve the next batch, restarting the loader when exhausted."""

    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        batch = next(iterator)

    return batch, iterator


def prepare_training_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
    force_dreaming: bool,
) -> dict[str, Any]:
    """Move model inputs and optional masks to the training device."""

    inputs = [
        batch[key].to(device, non_blocking=True)
        for key in ("state", "left", "right", "action")
    ]

    future_ft = None
    if force_dreaming:
        future_ft = batch["future_ft"].to(
            device,
            non_blocking=True,
        )

    action_mask = None
    if "action_valid" in batch:
        action_mask = batch["action_valid"].to(
            device,
            non_blocking=True,
        )

    force_mask = None
    if "force_valid" in batch:
        force_mask = batch["force_valid"].to(
            device,
            non_blocking=True,
        )

    return {
        "inputs": inputs,
        "future_ft": future_ft,
        "action_mask": action_mask,
        "force_mask": force_mask,
        "batch_size": int(inputs[0].shape[0]),
    }


def save_checkpoint(
    model: FlowPolicy,
    root: Path,
    step: int,
) -> None:
    """Save a numbered checkpoint using the existing model format."""

    path = (
        root
        / "checkpoints"
        / f"{step:06d}"
        / "pretrained_model"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)

    print(f"[Checkpoint] Saved: {path}", flush=True)


def save_last_checkpoint(
    model: FlowPolicy,
    root: Path,
) -> None:
    """Save the latest model using the existing checkpoint convention."""

    path = root / "checkpoints" / "last" / "pretrained_model"

    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)

    print(f"[Checkpoint] Saved: {path}", flush=True)


def log_training_metrics(
    *,
    step: int,
    total_steps: int,
    total_loss: torch.Tensor,
    flow_loss: torch.Tensor,
    force_loss: torch.Tensor,
    grad_norm: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    samples_per_second: float,
    elapsed_seconds: float,
    wandb_run,
) -> None:
    """Print training metrics and optionally send them to W&B."""

    metrics = {
        "train/loss": float(total_loss.detach().item()),
        "train/flow_loss": float(flow_loss.detach().item()),
        "train/force_loss": float(force_loss.detach().item()),
        "train/grad_norm": float(grad_norm.detach().item()),
        "train/learning_rate": float(
            optimizer.param_groups[0]["lr"]
        ),
        "train/samples_per_second": float(samples_per_second),
        "train/elapsed_seconds": float(elapsed_seconds),
    }

    print(
        f"step={step}/{total_steps} "
        f"loss={metrics['train/loss']:.6f} "
        f"flow={metrics['train/flow_loss']:.6f} "
        f"force={metrics['train/force_loss']:.6f} "
        f"grad={metrics['train/grad_norm']:.4f} "
        f"speed={samples_per_second:.2f} samples/s",
        flush=True,
    )

    if wandb_run is not None:
        wandb_run.log(metrics, step=step)


# ============================================================
# Training
# ============================================================

def train(args: argparse.Namespace) -> None:
    """Train FlowPolicy with model-owned MEAN_STD normalization."""

    cfg = read_config(args.config)

    training_cfg = cfg["training"]
    policy_config = FlowConfig(**cfg["policy"])

    steps = int(
        args.max_steps
        if args.max_steps is not None
        else training_cfg["steps"]
    )

    batch_size = int(training_cfg.get("batch_size", 16))
    num_workers = int(training_cfg.get("num_workers", 2))
    learning_rate = float(training_cfg.get("lr", 1e-4))
    lambda_force = float(training_cfg.get("lambda_force", 0.05))
    grad_clip_norm = float(training_cfg.get("grad_clip_norm", 1.0))

    checkpoint_every = int(
        training_cfg.get("checkpoint_every_steps", 5000)
    )

    log_every = int(
        training_cfg.get("log_every_steps", 100)
    )

    if steps <= 0:
        raise ValueError("training.steps must be positive.")

    if batch_size <= 0:
        raise ValueError("training.batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("training.num_workers cannot be negative.")

    if learning_rate <= 0:
        raise ValueError("training.lr must be positive.")

    if grad_clip_norm <= 0:
        raise ValueError("training.grad_clip_norm must be positive.")

    if checkpoint_every <= 0:
        raise ValueError(
            "training.checkpoint_every_steps must be positive."
        )

    if log_every <= 0:
        raise ValueError("training.log_every_steps must be positive.")

    device = resolve_device(training_cfg.get("device", "cuda"))

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = dataset_from_config(cfg, policy_config)

    if len(dataset) == 0:
        raise ValueError("Training dataset is empty.")

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    root = (
        Path(cfg["output"]["directory"])
        / f"seed_{args.seed}"
    )

    if root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{root} already exists; use --overwrite."
            )

        shutil.rmtree(root)

    root.mkdir(parents=True, exist_ok=True)

    # Preserve the exact configuration used for this run.
    shutil.copy2(args.config, root / "training_config.yaml")

    # --------------------------------------------------------
    # Model-owned normalization
    # --------------------------------------------------------

    model = FlowPolicy(policy_config)

    stats = fit_training_stats(model, dataset)

    write_stats(
        root / "training_normalization_stats.json",
        stats,
    )

    model = model.to(device)
    model.train()

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    # --------------------------------------------------------
    # W&B
    # --------------------------------------------------------

    wandb_run = initialize_wandb(
        cfg=cfg,
        seed=args.seed,
        output_dir=root,
    )

    print(
        f"[Training] device={device} "
        f"dataset_size={len(dataset)} "
        f"batch_size={batch_size} "
        f"steps={steps} "
        f"force_dreaming={policy_config.force_dreaming}",
        flush=True,
    )

    iterator = iter(loader)

    training_start = time.perf_counter()
    logging_start = training_start
    interval_samples = 0

    # --------------------------------------------------------
    # Main training loop
    # --------------------------------------------------------

    try:
        for step in range(1, steps + 1):

            batch, iterator = next_batch(iterator, loader)

            prepared = prepare_training_batch(
                batch,
                device,
                policy_config.force_dreaming,
            )

            interval_samples += prepared["batch_size"]

            optimizer.zero_grad(set_to_none=True)

            total_loss, flow_loss, force_loss = model(
                *prepared["inputs"],
                future_ft=prepared["future_ft"],
                force_weight=lambda_force,
                action_mask=prepared["action_mask"],
                force_mask=prepared["force_mask"],
            )

            if not torch.isfinite(total_loss).all():
                raise RuntimeError(
                    f"Nonfinite training loss at step {step}."
                )

            total_loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                grad_clip_norm,
                error_if_nonfinite=True,
            )

            optimizer.step()

            # ------------------------------------------------
            # Logging
            # ------------------------------------------------

            should_log = (
                step == 1
                or step % log_every == 0
                or step == steps
            )

            if should_log:
                synchronize_device(device)

                now = time.perf_counter()
                interval_seconds = max(
                    now - logging_start,
                    1e-9,
                )

                samples_per_second = (
                    interval_samples / interval_seconds
                )

                elapsed_seconds = now - training_start

                log_training_metrics(
                    step=step,
                    total_steps=steps,
                    total_loss=total_loss,
                    flow_loss=flow_loss,
                    force_loss=force_loss,
                    grad_norm=grad_norm,
                    optimizer=optimizer,
                    samples_per_second=samples_per_second,
                    elapsed_seconds=elapsed_seconds,
                    wandb_run=wandb_run,
                )

                logging_start = time.perf_counter()
                interval_samples = 0

            # ------------------------------------------------
            # Checkpointing
            # ------------------------------------------------

            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(model, root, step)

        # ----------------------------------------------------
        # Final checkpoint
        # ----------------------------------------------------

        save_last_checkpoint(model, root)

        total_time = time.perf_counter() - training_start

        print(
            f"[Training] Completed {steps} steps "
            f"in {total_time:.2f} seconds. "
            f"Output: {root}",
            flush=True,
        )

        if wandb_run is not None:
            wandb_run.summary["completed_steps"] = steps
            wandb_run.summary["training_seconds"] = total_time

    finally:
        if wandb_run is not None:
            wandb_run.finish()


# ============================================================
# Deterministic-noise evaluation
# ============================================================

# ============================================================
# Deterministic-noise evaluation and visualization
# ============================================================


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate FlowPolicy and generate publication-ready figures.

    Evaluation includes:
      - Deterministic-noise action prediction
      - Action prediction error
      - Sampling uncertainty
      - Joint-angle reconstruction
      - Joint-angle reconstruction error
      - Future F/T prediction for force-dreaming models

    All figures are generated by evaluate_figures.py
    and evaluation_plots.py.
    """

    from .evaluate_figures import (
        evaluate_with_figures,
    )

    evaluate_with_figures(args)

# ============================================================
# Command-line interface
# ============================================================

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="flow_runner",
        description=(
            "FlowPolicy training and deterministic-noise evaluation."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # --------------------------------------------------------
    # Train command
    # --------------------------------------------------------

    train_parser = subparsers.add_parser(
        "train",
        help="Train a FlowPolicy model.",
    )

    train_parser.add_argument(
        "--config",
        required=True,
        help="Path to the training YAML configuration.",
    )

    train_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )

    train_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override training.steps from YAML.",
    )

    train_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing seed output directory.",
    )

    train_parser.set_defaults(func=train)

    # --------------------------------------------------------
    # Evaluate command
    # --------------------------------------------------------

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate FlowPolicy checkpoints.",
    )

    evaluate_parser.add_argument(
        "--config",
        required=True,
        help="Path to the evaluation YAML configuration.",
    )

    evaluate_parser.set_defaults(func=evaluate)

    # --------------------------------------------------------
    # Dispatch
    # --------------------------------------------------------

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
```

