"""Training-split per-channel statistics fitting and verification for ``flow_pkg``."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


class RunningStats:
    """Numerically stable parallel Welford accumulator with min/max tracking."""

    def __init__(self, channels: int) -> None:
        self.channels = int(channels)
        self.count = 0
        self.mean = torch.zeros(self.channels, dtype=torch.float64)
        self.m2 = torch.zeros(self.channels, dtype=torch.float64)
        self.minimum = torch.full((self.channels,), float("inf"), dtype=torch.float64)
        self.maximum = torch.full((self.channels,), float("-inf"), dtype=torch.float64)

    def update(self, values: Any, valid: Any = None) -> None:
        x = torch.as_tensor(values, dtype=torch.float64).reshape(-1, self.channels)
        if valid is not None:
            mask = torch.as_tensor(valid, dtype=torch.bool).reshape(-1)
            if mask.numel() != len(x):
                raise ValueError(
                    f"Validity mask length {mask.numel()} != value rows {len(x)}"
                )
            x = x[mask]
        if len(x) == 0:
            return
        if not torch.isfinite(x).all():
            raise ValueError("Encountered non-finite feature values while fitting stats")

        n = len(x)
        batch_mean = x.mean(dim=0)
        delta = batch_mean - self.mean
        total = self.count + n
        self.m2 += (x - batch_mean).square().sum(dim=0) + delta.square() * (
            self.count * n / total
        )
        self.mean += delta * (n / total)
        self.minimum = torch.minimum(self.minimum, x.min(dim=0).values)
        self.maximum = torch.maximum(self.maximum, x.max(dim=0).values)
        self.count = total

    def result(self) -> tuple[Tensor, Tensor]:
        if self.count == 0:
            raise ValueError("Cannot finalize empty RunningStats")
        std = (self.m2 / self.count).sqrt().clamp_min(1e-6)
        return self.mean.float(), std.float()


def compute_dataset_stats(
    dataset: Any,
    *,
    state_dim: int,
    action_dim: int,
    force_dreaming: bool,
) -> dict[str, Any]:
    """Compute exact training-split statistics, bypassing video decoding when available."""
    state = RunningStats(state_dim)
    action = RunningStats(action_dim)
    force = RunningStats(6)

    tabular_fn = getattr(dataset, "tabular_scalar_arrays", None)
    tabular = tabular_fn() if callable(tabular_fn) else None

    if tabular is not None:
        states_arr, actions_arr, forces_arr = tabular
        state.update(states_arr)
        action.update(actions_arr)
        if force_dreaming:
            if forces_arr is None:
                raise ValueError("Missing wrench columns for force dreaming statistics")
            force.update(forces_arr)
        source = "hf_dataset_tabular"
    else:
        # Fallback for custom/synthetic datasets (e.g., unit tests).
        for index in range(len(dataset)):
            row = dataset[index]
            state.update(row["state"], row.get("state_valid"))
            action.update(row["action"], row.get("action_valid"))
            if force_dreaming:
                if "future_ft" not in row:
                    raise ValueError("Missing future_ft for force dreaming")
                force.update(row["future_ft"], row.get("force_valid"))
        source = "dataset_iteration"

    state_mean, state_std = state.result()
    action_mean, action_std = action.result()
    if force_dreaming:
        force_mean, force_std = force.result()
        force_min, force_max = force.minimum.float(), force.maximum.float()
    else:
        force_mean, force_std = torch.zeros(6), torch.ones(6)
        force_min, force_max = torch.zeros(6), torch.ones(6)

    return {
        "source": source,
        "state_mean": state_mean,
        "state_std": state_std,
        "state_min": state.minimum.float(),
        "state_max": state.maximum.float(),
        "action_mean": action_mean,
        "action_std": action_std,
        "action_min": action.minimum.float(),
        "action_max": action.maximum.float(),
        "force_mean": force_mean,
        "force_std": force_std,
        "force_min": force_min,
        "force_max": force_max,
        "state_count": state.count,
        "action_count": action.count,
        "force_count": force.count,
    }


def _serialize_stats(mode: str, computed: dict[str, Any]) -> dict[str, Any]:
    return {
        "normalization_mode": mode,
        "stats_source": computed["source"],
        "state_mean": computed["state_mean"].tolist(),
        "state_std": computed["state_std"].tolist(),
        "state_min": computed["state_min"].tolist(),
        "state_max": computed["state_max"].tolist(),
        "action_mean": computed["action_mean"].tolist(),
        "action_std": computed["action_std"].tolist(),
        "action_min": computed["action_min"].tolist(),
        "action_max": computed["action_max"].tolist(),
        "force_mean": computed["force_mean"].tolist(),
        "force_std": computed["force_std"].tolist(),
        "force_min": computed["force_min"].tolist(),
        "force_max": computed["force_max"].tolist(),
        "state_count": computed["state_count"],
        "action_count": computed["action_count"],
        "force_count": computed["force_count"],
    }


def fit_training_stats(model: Any, dataset: Any) -> dict[str, Any]:
    """Fit ``model.normalizer`` from training-split ``dataset`` statistics."""
    computed = compute_dataset_stats(
        dataset,
        state_dim=model.config.state_dim,
        action_dim=model.config.action_dim,
        force_dreaming=model.config.force_dreaming,
    )
    model.normalizer.fit(
        state_mean=computed["state_mean"],
        state_std=computed["state_std"],
        action_mean=computed["action_mean"],
        action_std=computed["action_std"],
        state_min=computed["state_min"],
        state_max=computed["state_max"],
        action_min=computed["action_min"],
        action_max=computed["action_max"],
        force_mean=computed["force_mean"],
        force_std=computed["force_std"],
        force_min=computed["force_min"],
        force_max=computed["force_max"],
    )
    return _serialize_stats(model.normalizer.mode, computed)


def verify_and_attach_force_stats(
    model: Any,
    dataset: Any,
    *,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> dict[str, Any]:
    """Verify loaded checkpoint state/action stats match ``dataset`` and fit wrench stats.

    Used when warm-starting Force Dreaming from a pretrained force-conditioned
    checkpoint: preserves loaded state/action buffers verbatim while fitting
    ``force_mean``/``force_std`` for the new ``force_head``.
    """
    model.normalizer.require_fitted()
    computed = compute_dataset_stats(
        dataset,
        state_dim=model.config.state_dim,
        action_dim=model.config.action_dim,
        force_dreaming=model.config.force_dreaming,
    )

    if model.normalizer.mode == "MIN_MAX":
        checks = ("state_min", "state_max", "action_min", "action_max")
    else:
        checks = ("state_mean", "state_std", "action_mean", "action_std")

    for field in checks:
        loaded = getattr(model.normalizer, field).detach().cpu().float()
        current = computed[field].detach().cpu().float()
        if not torch.allclose(loaded, current, atol=atol, rtol=rtol):
            max_diff = float((loaded - current).abs().max().item())
            raise ValueError(
                f"Initial checkpoint normalizer '{field}' disagrees with current "
                f"training dataset statistics (max_diff={max_diff:.6g})"
            )

    if model.config.force_dreaming:
        model.normalizer.fit_force_only(
            force_mean=computed["force_mean"],
            force_std=computed["force_std"],
            force_min=computed["force_min"],
            force_max=computed["force_max"],
        )

    # Record the exact active buffers stored inside model.normalizer.
    active = {
        **computed,
        "state_mean": model.normalizer.state_mean.detach().cpu(),
        "state_std": model.normalizer.state_std.detach().cpu(),
        "state_min": model.normalizer.state_min.detach().cpu(),
        "state_max": model.normalizer.state_max.detach().cpu(),
        "action_mean": model.normalizer.action_mean.detach().cpu(),
        "action_std": model.normalizer.action_std.detach().cpu(),
        "action_min": model.normalizer.action_min.detach().cpu(),
        "action_max": model.normalizer.action_max.detach().cpu(),
        "force_mean": model.normalizer.force_mean.detach().cpu(),
        "force_std": model.normalizer.force_std.detach().cpu(),
        "force_min": model.normalizer.force_min.detach().cpu(),
        "force_max": model.normalizer.force_max.detach().cpu(),
    }
    return _serialize_stats(model.normalizer.mode, active)


def write_stats(path: str | Path, stats: dict[str, Any]) -> None:
    """Atomically write normalization statistics JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(stats, indent=2) + "\n"
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise