"""ACT policy wrapper with an auxiliary future-wrench prediction head (Force Dreaming).

A forward-pre-hook intercepts the shared ACT decoder tokens immediately prior to
``act_policy.model.action_head`` so the auxiliary force head reads the exact same
decoder representation as the action head:
  - During training (``forward``), gradients from the auxiliary Smooth-L1 wrench loss
    update both ``force_head`` and ACT's shared vision/transformer trunk.
  - During offline wrench evaluation (``predict_wrench_chunk``), the policy runs in
    deployable ``eval()`` mode (zero VAE latent, no future actions leaked) to forecast
    normalized future wrench chunks ``(B, chunk_size, 6)``.
  - During real-time deployment, ``act_policy`` alone is executed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ForceDreamingLoss:
    """Loss breakdown returned by ``ForceDreamingACT.forward()``."""

    total: Tensor
    act: Tensor
    force: Tensor
    valid_force_elements: int
    weighted_force: Tensor
    R_F: Tensor


class ForceDreamingACT(nn.Module):
    """ACT coupled with a shared-decoder future-wrench prediction head."""

    def __init__(self, act_policy: nn.Module, force_dim: int = 6) -> None:
        super().__init__()
        self.act_policy = act_policy
        action_head = getattr(getattr(act_policy, "model", None), "action_head", None)
        if not isinstance(action_head, nn.Linear):
            raise TypeError("ACT policy must expose model.action_head as nn.Linear")

        # Keep exact sequential layer order so saved force_dream_head.pt weights load strictly.
        self.force_head = nn.Sequential(
            nn.LayerNorm(action_head.in_features),
            nn.Linear(action_head.in_features, action_head.in_features),
            nn.GELU(),
            nn.Linear(action_head.in_features, force_dim),
        )
        self._decoder_tokens: Tensor | None = None
        self._hook = action_head.register_forward_pre_hook(self._capture_action_head_input)

    def _capture_action_head_input(
        self, _module: nn.Module, inputs: tuple[Tensor, ...]
    ) -> None:
        if len(inputs) != 1 or inputs[0].ndim != 3:
            raise RuntimeError(
                f"Unexpected ACT action-head input: expected 1 3D tensor, got {len(inputs)}"
            )
        self._decoder_tokens = inputs[0]

    def close(self) -> None:
        """Remove the forward pre-hook from ``act_policy.model.action_head``."""
        self._hook.remove()

    def __enter__(self) -> ForceDreamingACT:
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()

    @torch.inference_mode()
    def predict_wrench_chunk(self, processed_observations: dict[str, Tensor]) -> Tensor:
        """Predict a deployable normalized future wrench chunk ``(B, chunk_size, 6)``.

        Uses ``act_policy.select_action()`` in ``eval()`` mode (zero VAE latent, no
        ground-truth actions), guaranteeing identical preprocessing and encoder/decoder
        execution to real-time deployment.
        """
        if self.act_policy.training or self.force_head.training:
            raise RuntimeError("predict_wrench_chunk requires act_policy and force_head in eval()")

        self._decoder_tokens = None
        self.act_policy.reset()
        self.act_policy.select_action(processed_observations)

        tokens = self._decoder_tokens
        self._decoder_tokens = None
        if tokens is None or tokens.ndim != 3 or tokens.shape[1] < 1:
            raise RuntimeError("ACT decoder-token hook did not capture tokens during inference")
        return self.force_head(tokens)

    @torch.inference_mode()
    def predict_wrench_chunk_teacher_conditioned(
        self, processed_batch: dict[str, Tensor]
    ) -> Tensor:
        """Diagnostic-only forward pass using ACT's VAE training branch (no gradients).

        WARNING: ``processed_batch`` contains ground-truth future actions for the VAE
        encoder. Results are diagnostic only and NOT deployable forecasts.
        """
        self._decoder_tokens = None
        self.act_policy(processed_batch)

        tokens = self._decoder_tokens
        self._decoder_tokens = None
        if tokens is None or tokens.ndim != 3 or tokens.shape[1] < 1:
            raise RuntimeError(
                "ACT decoder-token hook did not capture tokens during teacher-conditioned pass"
            )
        return self.force_head(tokens)

    def forward(
        self,
        batch: dict[str, Tensor],      # Preprocessed/normalized ACT training batch
        future_ft: Tensor,             # Normalized future wrench reference (B, H, 6)
        future_ft_is_pad: Tensor,      # Boolean padding mask (B, H)
        lambda_force: float,
    ) -> tuple[ForceDreamingLoss, Tensor]:
        """Compute joint ACT + auxiliary future-wrench training loss."""
        self._decoder_tokens = None
        act_loss, _act_metrics = self.act_policy(batch)
        if self._decoder_tokens is None:
            raise RuntimeError("ACT decoder-token hook did not run during forward()")

        predicted_ft = self.force_head(self._decoder_tokens)
        self._decoder_tokens = None

        horizon = min(predicted_ft.shape[1], future_ft.shape[1])
        predicted_ft = predicted_ft[:, :horizon]
        target = future_ft[:, :horizon]
        pad = future_ft_is_pad[:, :horizon]

        element_loss = F.smooth_l1_loss(predicted_ft, target, reduction="none")
        valid = (~pad).unsqueeze(-1).expand_as(element_loss)
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            force_loss = element_loss.sum() * 0.0
        else:
            force_loss = (element_loss * valid).sum() / valid.sum()

        weighted_force = float(lambda_force) * force_loss
        # Scalar objective ratio (not gradient-norm ratio).
        r_f = weighted_force.detach() / act_loss.detach().abs().clamp_min(1e-8)
        total = act_loss + weighted_force
        return (
            ForceDreamingLoss(total, act_loss, force_loss, valid_count, weighted_force, r_f),
            predicted_ft,
        )