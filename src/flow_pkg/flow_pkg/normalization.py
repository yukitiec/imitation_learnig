"""Checkpoint-persistent state, action, and wrench normalization for ``flow_pkg``.

Normalization contract:
  * ``state`` and ``action``: ``MIN_MAX`` (maps ``[min, max] -> [-1, 1]``, matching
    LeRobot Diffusion Policy) or ``MEAN_STD`` (z-score), chosen by ``mode``.
  * ``force`` (auxiliary future-wrench targets): ALWAYS ``MEAN_STD`` standardized
    using training-split wrench statistics, matching ``touch_pkg`` and ``diffusion_pkg``.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

SUPPORTED_MODES: tuple[str, str] = ("MIN_MAX", "MEAN_STD")


class MeanStdNormalizer(nn.Module):
    """Persist per-channel normalization buffers inside ``FlowPolicy.state_dict()``."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        mode: str = "MIN_MAX",
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        self.mode = str(mode).strip().upper()
        self.epsilon = float(epsilon)
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(
                f"normalization mode must be one of {SUPPORTED_MODES}, got {mode!r}"
            )
        if self.epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {epsilon!r}")

        for name, size in (("state", state_dim), ("action", action_dim), ("force", 6)):
            for field, fill in (
                ("mean", 0.0),
                ("std", 1.0),
                ("min", 0.0),
                ("max", 1.0),
            ):
                self.register_buffer(
                    f"{name}_{field}", torch.full((int(size),), fill, dtype=torch.float32)
                )
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    def _copy_stat(self, buffer_name: str, value: Any) -> None:
        target: Tensor = getattr(self, buffer_name)
        tensor = torch.as_tensor(value, dtype=target.dtype, device=target.device).reshape(-1)
        if tensor.shape != target.shape or not torch.isfinite(tensor).all():
            raise ValueError(
                f"Invalid statistic '{buffer_name}': expected finite shape "
                f"{tuple(target.shape)}, got {tuple(tensor.shape)}"
            )
        if buffer_name.endswith("_std"):
            tensor = tensor.clamp_min(self.epsilon)
        target.copy_(tensor)

    @torch.no_grad()
    def fit(
        self,
        *,
        state_mean: Any,
        state_std: Any,
        action_mean: Any,
        action_std: Any,
        force_mean: Any = None,
        force_std: Any = None,
        state_min: Any = None,
        state_max: Any = None,
        action_min: Any = None,
        action_max: Any = None,
        force_min: Any = None,
        force_max: Any = None,
    ) -> None:
        """Populate normalization buffers from training-split statistics."""
        values = {
            "state_mean": state_mean,
            "state_std": state_std,
            "action_mean": action_mean,
            "action_std": action_std,
            "force_mean": force_mean,
            "force_std": force_std,
            "state_min": state_min,
            "state_max": state_max,
            "action_min": action_min,
            "action_max": action_max,
            "force_min": force_min,
            "force_max": force_max,
        }
        if self.mode == "MIN_MAX":
            for key in ("state_min", "state_max", "action_min", "action_max"):
                if values[key] is None:
                    raise ValueError(f"Missing required MIN_MAX statistic: {key}")

        for buffer_name, value in values.items():
            if value is not None:
                self._copy_stat(buffer_name, value)

        for name in ("state", "action", "force"):
            if torch.any(getattr(self, f"{name}_max") < getattr(self, f"{name}_min")):
                raise ValueError(f"{name} maximum is below minimum")
        self.fitted.fill_(True)

    @torch.no_grad()
    def fit_force_only(
        self,
        *,
        force_mean: Any,
        force_std: Any,
        force_min: Any = None,
        force_max: Any = None,
    ) -> None:
        """Update auxiliary wrench statistics without altering loaded state/action stats.

        Used when warm-starting Force Dreaming from a pretrained force-conditioned
        ``FlowPolicy`` checkpoint so U-Net/encoder scaling stays bit-identical.
        """
        self.require_fitted()
        self._copy_stat("force_mean", force_mean)
        self._copy_stat("force_std", force_std)
        if force_min is not None:
            self._copy_stat("force_min", force_min)
        if force_max is not None:
            self._copy_stat("force_max", force_max)
        if torch.any(self.force_max < self.force_min):
            raise ValueError("force maximum is below minimum")

    def require_fitted(self) -> None:
        """Fail closed if normalization buffers have not been fitted or loaded."""
        if not bool(self.fitted.item()):
            raise RuntimeError("Normalization statistics have not been fitted")

    def _transform(self, x: Tensor, name: str, *, inverse: bool = False) -> Tensor:
        self.require_fitted()
        if name == "force" or self.mode == "MEAN_STD":
            mean = getattr(self, f"{name}_mean").to(dtype=x.dtype, device=x.device)
            std = getattr(self, f"{name}_std").to(dtype=x.dtype, device=x.device)
            return x * std + mean if inverse else (x - mean) / std

        lo = getattr(self, f"{name}_min").to(dtype=x.dtype, device=x.device)
        hi = getattr(self, f"{name}_max").to(dtype=x.dtype, device=x.device)
        span = hi - lo
        if inverse:
            return (x + 1.0) * span / 2.0 + lo
        return torch.where(
            span > self.epsilon,
            2.0 * (x - lo) / span.clamp_min(self.epsilon) - 1.0,
            torch.zeros_like(x),
        )

    def normalize_state(self, x: Tensor) -> Tensor:
        return self._transform(x, "state", inverse=False)

    def normalize_action(self, x: Tensor) -> Tensor:
        return self._transform(x, "action", inverse=False)

    def denormalize_action(self, x: Tensor) -> Tensor:
        return self._transform(x, "action", inverse=True)

    def normalize_force(self, x: Tensor) -> Tensor:
        return self._transform(x, "force", inverse=False)

    def denormalize_force(self, x: Tensor) -> Tensor:
        return self._transform(x, "force", inverse=True)