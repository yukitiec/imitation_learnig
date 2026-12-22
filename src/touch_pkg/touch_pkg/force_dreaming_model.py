from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ForceDreamingLoss:
    total: Tensor
    act: Tensor
    force: Tensor
    valid_force_elements: int
    weighted_force: Tensor
    R_F: Tensor


class ForceDreamingACT(nn.Module):
    """ACT plus a training-only future-wrench head.

    A forward-pre-hook captures the ACT decoder tokens immediately before the
    standard action head. The force head therefore reads the same shared decoder
    representation as the action head. Gradients from the auxiliary force loss
    update both the force head and ACT's shared visual/transformer trunk.

    At deployment, use ``act_policy`` alone. The hook and force head are not
    needed for action inference.
    """

    def __init__(self, act_policy: nn.Module, force_dim: int = 6) -> None:
        super().__init__()
        self.act_policy = act_policy
        action_head = getattr(getattr(act_policy, "model", None), "action_head", None)
        if not isinstance(action_head, nn.Linear):
            raise TypeError("ACT policy must expose model.action_head as nn.Linear")
        self.force_head = nn.Sequential(
            nn.LayerNorm(action_head.in_features),
            nn.Linear(action_head.in_features, action_head.in_features),
            nn.GELU(),
            nn.Linear(action_head.in_features, force_dim),
        )
        self._decoder_tokens: Tensor | None = None
        self._hook = action_head.register_forward_pre_hook(self._capture_action_head_input)

    def _capture_action_head_input(self, module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        if len(inputs) != 1 or inputs[0].ndim != 3:
            raise RuntimeError("Unexpected ACT action-head input")
        self._decoder_tokens = inputs[0]

    def close(self) -> None:
        self._hook.remove()

    def forward(
        self,
        batch: dict[str, Tensor], #normalized state
        future_ft: Tensor, #normalized wrench reference
        future_ft_is_pad: Tensor,
        lambda_force: float,
    ) -> tuple[ForceDreamingLoss, Tensor]:
        self._decoder_tokens = None
        act_loss, act_metrics = self.act_policy(batch)
        if self._decoder_tokens is None:
            raise RuntimeError("ACT decoder-token hook did not run")

        predicted_ft = self.force_head(self._decoder_tokens)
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
        # Ratio of scalar objective contributions, not a gradient ratio.
        R_F = weighted_force.detach() / act_loss.detach().abs().clamp_min(1e-8)
        total = act_loss + weighted_force
        return (
            ForceDreamingLoss(total, act_loss, force_loss, valid_count, weighted_force, R_F),
            predicted_ft,
        )
