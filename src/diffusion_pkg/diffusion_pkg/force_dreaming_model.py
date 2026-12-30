"""Diffusion Policy wrapper with an auxiliary future-wrench head (Force Dreaming).

Architecture & gradient flow:
  * During training (``forward``), a forward pre-hook on ``policy.diffusion.unet``
    captures the exact ``global_cond`` vector computed once inside ``policy(batch)``
    (avoiding a second ResNet18 pass and guaranteeing the U-Net and ``force_head``
    see identical visual crops/features). The masked Smooth-L1 future-wrench loss
    backpropagates jointly through ``force_head`` and the shared visual/state encoder.
  * During offline wrench evaluation (``predict_wrench_chunk``), ``force_head``
    forecasts normalized future wrench chunks ``(B, horizon, 6)`` directly from
    recorded observation conditioning (no future actions, no DDIM sampling).
  * During real-time robot deployment, ``policy`` runs standalone with zero overhead.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parameter import UninitializedParameter


class ForceDreamingDiffusion(nn.Module):
    """LeRobot DiffusionPolicy paired with a shared-conditioning future-F/T head."""

    def __init__(self, policy: nn.Module, horizon: int, force_dim: int = 6) -> None:
        super().__init__()
        if int(horizon) < 1:
            raise ValueError(f"horizon must be positive, got {horizon}")
        if int(force_dim) < 1:
            raise ValueError(f"force_dim must be positive, got {force_dim}")

        self.policy = policy
        self.horizon = int(horizon)
        self.force_dim = int(force_dim)

        # Preserve exact nn.Sequential indices (0: Linear, 1: Mish, 2: Linear)
        # so saved force_dream_head.pt checkpoints load cleanly with strict=True.
        self.force_head = nn.Sequential(
            nn.LazyLinear(512),
            nn.Mish(),
            nn.Linear(512, self.horizon * self.force_dim),
        )

        self._captured_global_cond: Tensor | None = None
        self._hook = None
        self._closed = False

        unet = getattr(getattr(policy, "diffusion", None), "unet", None)
        if isinstance(unet, nn.Module):
            self._hook = unet.register_forward_pre_hook(
                self._capture_unet_conditioning,
                with_kwargs=True,
            )

    def _capture_unet_conditioning(
        self,
        _module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        global_cond = kwargs.get("global_cond")
        if global_cond is None and len(args) >= 3:
            global_cond = args[2]
        if torch.is_tensor(global_cond) and global_cond.ndim == 2:
            self._captured_global_cond = global_cond

    def close(self) -> None:
        """Remove the U-Net forward pre-hook and release any cached conditioning tensor."""
        if not self._closed:
            if self._hook is not None:
                self._hook.remove()
                self._hook = None
            self._captured_global_cond = None
            self._closed = True

    def __enter__(self) -> ForceDreamingDiffusion:
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()

    def extract_global_conditioning(self, processed_batch: dict[str, Tensor]) -> Tensor:
        """Pack observation features for LeRobot's ``_prepare_global_conditioning``."""
        work = dict(processed_batch)
        config = self.policy.config

        if (
            "observation.state" in work
            and config.n_obs_steps == 1
            and work["observation.state"].ndim == 2
        ):
            work["observation.state"] = work["observation.state"].unsqueeze(1)

        if config.image_features and "observation.images" not in work:
            for key in config.image_features:
                if config.n_obs_steps == 1 and work[key].ndim == 4:
                    work[key] = work[key].unsqueeze(1)
            work["observation.images"] = torch.stack(
                [work[key] for key in config.image_features], dim=-4
            )
        return self.policy.diffusion._prepare_global_conditioning(work)

    def ensure_initialized(self, processed_batch: dict[str, Tensor]) -> None:
        """Materialize ``LazyLinear`` before creating an optimizer without altering BN stats."""
        has_uninitialized = any(
            isinstance(param, UninitializedParameter)
            for param in self.force_head.parameters()
        )
        if not has_uninitialized:
            return

        was_policy_training = self.policy.training
        was_head_training = self.force_head.training
        try:
            self.policy.eval()
            self.force_head.eval()
            with torch.no_grad():
                conditioning = self.extract_global_conditioning(processed_batch)
                _ = self.force_head(conditioning)
        finally:
            self.policy.train(was_policy_training)
            self.force_head.train(was_head_training)

    @torch.inference_mode()
    def predict_wrench_chunk(self, processed_observations: dict[str, Tensor]) -> Tensor:
        """Predict normalized future wrench chunk ``(B, horizon, 6)`` from observations only."""
        if self.policy.training or self.force_head.training:
            raise RuntimeError(
                "predict_wrench_chunk requires both policy and force_head in eval() mode"
            )
        conditioning = self.extract_global_conditioning(processed_observations)
        return self.force_head(conditioning).reshape(
            conditioning.shape[0], self.horizon, self.force_dim
        )

    def forward(
        self,
        batch: dict[str, Tensor],   # Preprocessed Diffusion batch (MIN_MAX state/action + MEAN_STD images)
        future_ft: Tensor,          # Standardized future wrench targets (B, H, 6)
        future_pad: Tensor,         # Boolean padding mask (B, H); True = padded
        lambda_force: float,
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        """Compute joint diffusion denoising loss + masked Smooth-L1 future-wrench loss."""
        weight = float(lambda_force)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(
                f"lambda_force must be finite and nonnegative, got {lambda_force!r}"
            )
        if future_ft.ndim != 3 or future_pad.ndim != 2:
            raise ValueError(
                f"Expected future_ft [B, H, D] and future_pad [B, H], "
                f"got {tuple(future_ft.shape)} and {tuple(future_pad.shape)}"
            )

        self._captured_global_cond = None
        try:
            diffusion_loss, _ = self.policy(batch)
            conditioning = self._captured_global_cond
        finally:
            self._captured_global_cond = None

        # Reuse the exact global_cond computed inside policy(batch) to avoid a
        # second vision pass; fall back cleanly if an upstream fork omits the arg.
        if conditioning is None:
            conditioning = self.extract_global_conditioning(batch)

        predicted_ft = self.force_head(conditioning).reshape(
            conditioning.shape[0], self.horizon, self.force_dim
        )

        horizon = min(self.horizon, future_ft.shape[1])
        predicted_ft = predicted_ft[:, :horizon]
        target = future_ft[:, :horizon]
        valid_mask = (~future_pad[:, :horizon]).unsqueeze(-1).expand_as(predicted_ft)

        element_loss = F.smooth_l1_loss(predicted_ft, target, reduction="none")
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            # Keep graph connectivity with zero gradient when every frame in batch is terminal.
            force_loss = element_loss.sum() * 0.0
        else:
            force_loss = (element_loss * valid_mask).sum() / valid_mask.sum()

        weighted_force = weight * force_loss
        # Scalar loss contribution ratio (diagnostic only, not gradient-norm ratio).
        ratio = weighted_force.detach() / diffusion_loss.detach().abs().clamp_min(1e-8)

        total_loss = diffusion_loss + weighted_force
        metrics: dict[str, Tensor] = {
            "diffusion": diffusion_loss.detach(),
            "force": force_loss.detach(),
            "weighted_force": weighted_force.detach(),
            "R_F": ratio.detach(),
            "valid_force_elements": torch.tensor(valid_count, device=total_loss.device),
        }
        return total_loss, metrics, predicted_ft