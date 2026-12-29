"""Asynchronous Force-Conditioned and Force-Dreaming ACT inference adapter.

Both formulations deploy the saved 12D LeRobot ACT policy and its matching
preprocessor/postprocessor via ``act_pkg.policy_adapter.AsyncACTPolicyAdapter``.
The auxiliary force-dreaming head is training/evaluation-only and is not executed
on the real-time robot control path.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from act_pkg.policy_adapter import AsyncACTPolicyAdapter, resolve_checkpoint

FORCE_STATE_DIM = 12


class ForceACTPolicyAdapter(AsyncACTPolicyAdapter):
    """12D AsyncACT adapter shared by force-conditioned and force-dreaming policies."""

    SUPPORTED_MODES: tuple[str, ...] = ("force_conditioned", "force_dreaming")

    def __init__(
        self,
        checkpoints: Sequence[str | Path],
        *,
        policy_mode: str,
        device: str = "cuda",
        **kwargs: Any,
    ) -> None:
        if policy_mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"Invalid policy_mode={policy_mode!r}; expected one of {self.SUPPORTED_MODES}"
            )

        resolved_paths = [resolve_checkpoint(path) for path in checkpoints]
        self.policy_mode = policy_mode
        self.has_auxiliary_force_head = all(
            (ckpt_dir.parent / "force_dream_head.pt").is_file()
            for ckpt_dir in resolved_paths
        )

        # Enforce 12D observation.state = [q_robot(6), calibrated_ft(6)].
        kwargs.pop("expected_state_dim", None)
        super().__init__(
            resolved_paths,
            device=device,
            expected_state_dim=FORCE_STATE_DIM,
            **kwargs,
        )