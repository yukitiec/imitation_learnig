"""Asynchronous Force-Conditioned and Force-Dreaming ACT inference adapter.

Inherits the refactored AsyncACT deployment pipeline from
``act_pkg.policy_adapter.AsyncACTPolicyAdapter`` (parity with AsyncDP/AsyncFlow):
  - Compact ``uint8`` (1, 3, H, W) visual storage in CPU ``ObservationHistory`` with
    GPU-side ``float32 / 255.0`` scaling (and automatic worker-CPU fallback).
  - CUDA AMP (``bfloat16`` on Ampere+, ``float16`` otherwise) with startup warmup,
    ``float32`` LeRobot pre/postprocessing (single pass), and automatic ``float32``
    fallback on unsupported ops or non-finite outputs.
  - Switchable full-horizon storage (``plan_action_steps == 0`` stores the full
    ``chunk_size`` via ``predict_action_chunk``) with prefetching anchored to
    ``nominal_action_steps`` via Eq. (7)-(9).
  - Latency overrun guard dropping plans with ``T_inf > maximum_sampling_latency_sec``
    while still updating the 64-sample P95 latency estimator.
  - The auxiliary force-dreaming head is training/evaluation-only and is not executed
    on the real-time robot control path.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable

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
        prefetch_remaining: int = 2,
        image_processing_method: str = "none",
        action_rate_hz: float = 60.0,
        maximum_plan_age_sec: float = 0.60,
        maximum_sampling_latency_sec: float = 0.15,
        expected_sampling_latency_sec: float = 0.02,
        prefetch_margin_sec: float = 0.02,
        blend_steps: int = 3,
        max_transition_jump: float = 0.5,
        plan_action_steps: int = 0,
        nominal_action_steps: int = 0,
        use_amp: bool = True,
        amp_dtype: str = "auto",
        warmup_iters: int = 3,
        maximum_observation_gap_sec: float | None = None,
        warmup_on_init: bool | None = None,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        if policy_mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"Invalid policy_mode={policy_mode!r}; expected one of {self.SUPPORTED_MODES}"
            )

        resolved_paths = [resolve_checkpoint(path) for path in checkpoints]
        self.policy_mode = policy_mode
        self.has_auxiliary_force_head = all(
            (ckpt_dir.parent / "force_dream_head.pt").is_file()
            or (ckpt_dir / "force_dream_head.pt").is_file()
            for ckpt_dir in resolved_paths
        )

        # Enforce 12D observation.state = [q_robot(6), calibrated_ft(6)].
        super().__init__(
            resolved_paths,
            device=device,
            prefetch_remaining=prefetch_remaining,
            image_processing_method=image_processing_method,
            action_rate_hz=action_rate_hz,
            maximum_plan_age_sec=maximum_plan_age_sec,
            maximum_sampling_latency_sec=maximum_sampling_latency_sec,
            expected_sampling_latency_sec=expected_sampling_latency_sec,
            prefetch_margin_sec=prefetch_margin_sec,
            blend_steps=blend_steps,
            max_transition_jump=max_transition_jump,
            plan_action_steps=plan_action_steps,
            nominal_action_steps=nominal_action_steps,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            warmup_iters=warmup_iters,
            maximum_observation_gap_sec=maximum_observation_gap_sec,
            expected_state_dim=FORCE_STATE_DIM,
            warmup_on_init=warmup_on_init,
            logger=logger,
        )

    def tick(self, observation: Any = None, *, now_ns: int | None = None) -> dict[str, Any]:
        """Advance scheduler by one control tick and attach force-policy metadata."""
        result = super().tick(observation, now_ns=now_ns)
        return {
            **result,
            "policy_mode": self.policy_mode,
            "has_auxiliary_force_head": self.has_auxiliary_force_head,
        }