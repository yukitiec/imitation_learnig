"""Diffusion Policy wrapper with an auxiliary future-wrench head (Force Dreaming).

Attaches a lightweight MLP head onto ``policy.diffusion._prepare_global_conditioning``
from the pinned LeRobot DiffusionModel:
  - During training (``forward``), the Smooth-L1 future-wrench loss backpropagates
    into the shared state and vision encoders as well as ``force_head``.
  - During offline wrench evaluation (``predict_wrench_chunk``), ``force_head``
    forecasts normalized future wrench chunks ``(B, horizon, 6)`` directly from
    recorded observation conditioning (no future actions, no DDIM noise).
  - During real-time robot deployment, ``force_head`` is omitted.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ForceDreamingDiffusion(nn.Module):
    """LeRobot DiffusionPolicy paired with a shared-conditioning future-F/T head."""

    def __init__(self, policy: nn.Module, horizon: int, force_dim: int = 6) -> None:
        super().__init__()
        self.policy = policy
        self.horizon = int(horizon)
        self.force_dim = int(force_dim)

        # Preserve exact layer layout so saved force_dream_head.pt loads with strict=True.
        self.force_head = nn.Sequential(
            nn.LazyLinear(512),
            nn.Mish(),
            nn.Linear(512, self.horizon * self.force_dim),
        )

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

        if config.image_features:
            for key in config.image_features:
                if config.n_obs_steps == 1 and work[key].ndim == 4:
                    work[key] = work[key].unsqueeze(1)
            work["observation.images"] = torch.stack(
                [work[key] for key in config.image_features], dim=-4
            )
        return self.policy.diffusion._prepare_global_conditioning(work)

    @torch.inference_mode()
    def predict_wrench_chunk(self, processed_observations: dict[str, Tensor]) -> Tensor:
        """Predict normalized future wrench chunk ``(B, horizon, 6)`` from observations only."""
        conditioning = self.extract_global_conditioning(processed_observations)
        return self.force_head(conditioning).reshape(
            conditioning.shape[0], self.horizon, self.force_dim
        )

    def forward(
        self,
        batch: dict[str, Tensor],
        future_ft: Tensor,
        future_pad: Tensor,
        lambda_force: float,
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        """Compute joint diffusion denoising loss + auxiliary Smooth-L1 future-wrench loss."""
        diffusion_loss, _ = self.policy(batch)
        conditioning = self.extract_global_conditioning(batch)
        pred = self.force_head(conditioning).reshape(
            conditioning.shape[0], self.horizon, self.force_dim
        )

        horizon = min(self.horizon, future_ft.shape[1])
        pred = pred[:, :horizon]
        target = future_ft[:, :horizon]
        valid = (~future_pad[:, :horizon]).unsqueeze(-1).expand_as(pred)

        element_loss = F.smooth_l1_loss(pred, target, reduction="none")
        force_loss = (element_loss * valid).sum() / valid.sum().clamp_min(1)
        weighted_force = float(lambda_force) * force_loss

        # Scalar objective ratio (not gradient-norm ratio).
        ratio = weighted_force.detach() / diffusion_loss.detach().abs().clamp_min(1e-8)

        total_loss = diffusion_loss + weighted_force
        metrics = {
            "diffusion": diffusion_loss.detach(),
            "force": force_loss.detach(),
            "weighted_force": weighted_force.detach(),
            "R_F": ratio.detach(),
        }
        return total_loss, metrics, pred