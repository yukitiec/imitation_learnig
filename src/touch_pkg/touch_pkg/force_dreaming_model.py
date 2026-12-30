"""ACT policy wrapper with an auxiliary future-wrench prediction head (Force Dreaming).

A forward pre-hook intercepts the shared ACT decoder tokens immediately before
``act_policy.model.action_head`` so the auxiliary wrench head reads the exact
same decoder representation as the action head:
  * Training (``forward``): Smooth-L1 loss on masked future wrench chunks
    backpropagates through both ``force_head`` and ACT's shared vision/transformer trunk.
  * Offline wrench evaluation (``predict_wrench_chunk``): executes ``select_action()``
    in deployable ``eval()`` mode (zero VAE latent, no ground-truth future actions).
  * Real-time deployment: executes ``act_policy`` alone with zero extra overhead.
"""
from __future__ import annotations

import math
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
    """ACT coupled with a shared-decoder auxiliary future-wrench head."""

    def __init__(self, act_policy: nn.Module, force_dim: int = 6) -> None:
        super().__init__()
        if force_dim < 1:
            raise ValueError(f"force_dim must be positive, got {force_dim}")

        self.act_policy = act_policy
        action_head = getattr(getattr(act_policy, "model", None), "action_head", None)
        if not isinstance(action_head, nn.Linear):
            raise TypeError("ACT policy must expose model.action_head as nn.Linear")

        # Preserve exact nn.Sequential layer indices (0: LayerNorm, 1: Linear,
        # 2: GELU, 3: Linear) so saved force_dream_head.pt weights load strictly.
        hidden_dim = action_head.in_features
        self.force_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, force_dim),
        )
        self._decoder_tokens: Tensor | None = None
        self._hook = action_head.register_forward_pre_hook(self._capture_action_head_input)
        self._closed = False

    def _capture_action_head_input(
        self,
        _module: nn.Module,
        inputs: tuple[Tensor, ...],
    ) -> None:
        if len(inputs) != 1 or inputs[0].ndim != 3:
            raise RuntimeError(
                f"Unexpected ACT action-head input: expected 1 3-D tensor, got {len(inputs)}"
            )
        self._decoder_tokens = inputs[0]

    def close(self) -> None:
        """Remove the forward pre-hook from ``act_policy.model.action_head``."""
        if not self._closed:
            self._hook.remove()
            self._decoder_tokens = None
            self._closed = True

    def __enter__(self) -> ForceDreamingACT:
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()

    @torch.inference_mode()
    def predict_wrench_chunk(self, processed_observations: dict[str, Tensor]) -> Tensor:
        """Predict a deployable normalized future wrench chunk ``(B, chunk_size, force_dim)``.

        Runs ``act_policy.select_action()`` in ``eval()`` mode (zero VAE latent,
        no ground-truth actions), guaranteeing identical preprocessing and
        encoder/decoder execution to real-time deployment.
        """
        if self.act_policy.training or self.force_head.training:
            raise RuntimeError(
                "predict_wrench_chunk requires both act_policy and force_head in eval() mode"
            )

        self._decoder_tokens = None
        try:
            self.act_policy.reset()
            self.act_policy.select_action(processed_observations)
            tokens = self._decoder_tokens
        finally:
            self._decoder_tokens = None

        if tokens is None or tokens.ndim != 3 or tokens.shape[1] < 1:
            raise RuntimeError(
                "ACT decoder-token hook did not capture tokens during inference"
            )
        return self.force_head(tokens)

    @torch.inference_mode()
    def predict_wrench_chunk_teacher_conditioned(
        self,
        processed_batch: dict[str, Tensor],
    ) -> Tensor:
        """Diagnostic-only forward pass using ACT's VAE training branch (no gradients).

        WARNING: ``processed_batch`` contains ground-truth future actions for the
        VAE encoder. Results are diagnostic only and NOT deployable forecasts.
        """
        self._decoder_tokens = None
        try:
            self.act_policy(processed_batch)
            tokens = self._decoder_tokens
        finally:
            self._decoder_tokens = None

        if tokens is None or tokens.ndim != 3 or tokens.shape[1] < 1:
            raise RuntimeError(
                "ACT decoder-token hook did not capture tokens during teacher-conditioned pass"
            )
        return self.force_head(tokens)

    def forward(
        self,
        batch: dict[str, Tensor],      # Preprocessed/normalized ACT training batch
        future_ft: Tensor,             # Normalized future wrench targets (B, H, 6)
        future_ft_is_pad: Tensor,      # Boolean padding mask (B, H); True = padded
        lambda_force: float,
    ) -> tuple[ForceDreamingLoss, Tensor]:
        """Compute joint ACT + masked Smooth-L1 future-wrench training loss."""
        weight = float(lambda_force)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"lambda_force must be finite and nonnegative, got {lambda_force}")
        if future_ft.ndim != 3 or future_ft_is_pad.ndim != 2:
            raise ValueError(
                f"Expected future_ft [B, H, D] and future_ft_is_pad [B, H], "
                f"got {tuple(future_ft.shape)} and {tuple(future_ft_is_pad.shape)}"
            )

        self._decoder_tokens = None
        try:
            act_loss, _act_metrics = self.act_policy(batch)
            tokens = self._decoder_tokens
        finally:
            self._decoder_tokens = None

        if tokens is None:
            raise RuntimeError("ACT decoder-token hook did not run during forward()")

        predicted_ft = self.force_head(tokens)
        horizon = min(predicted_ft.shape[1], future_ft.shape[1])
        predicted_ft = predicted_ft[:, :horizon]
        target = future_ft[:, :horizon]
        pad = future_ft_is_pad[:, :horizon]

        element_loss = F.smooth_l1_loss(predicted_ft, target, reduction="none")
        valid_mask = (~pad).unsqueeze(-1).expand_as(element_loss)
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            # Keep graph connectivity with zero gradient when every frame in batch is terminal.
            force_loss = element_loss.sum() * 0.0
        else:
            force_loss = (element_loss * valid_mask).sum() / valid_mask.sum()

        weighted_force = weight * force_loss
        # Scalar loss contribution ratio (diagnostic only, not gradient-norm ratio).
        r_f = weighted_force.detach() / act_loss.detach().abs().clamp_min(1e-8)
        total_loss = act_loss + weighted_force

        breakdown = ForceDreamingLoss(
            total=total_loss,
            act=act_loss,
            force=force_loss,
            valid_force_elements=valid_count,
            weighted_force=weighted_force,
            R_F=r_f,
        )
        return breakdown, predicted_ft