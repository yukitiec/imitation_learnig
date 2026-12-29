"""ROS-free, monotonic-time action scheduler implementing the AsyncDP formulation.

Implements:
  - Eq. (4)-(6)  : Latency-aware stale prefix discarding (k_stale)
  - Eq. (7)-(8)  : Latency-aware adaptive prefetching (N_p^eff from P95 latency)
  - Eq. (9)-(10) : L2 transition jump guard (d_t <= d_max)
  - Eq. (11)-(13): Finite-duration cubic smoothstep blending between overlapping chunks

Note: Plans are anchored to monotonic observation-receipt time ``source_ns``, which
approximates the observation origin without hardware camera-exposure calibration.
Physical velocity and acceleration limits remain enforced downstream by the command filter.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any

import numpy as np

ACTION_DOF = 6


@dataclass(frozen=True)
class TimedObservation:
    """Single timestamped observation entry for multi-step history policies."""

    sensor_stamp_ns: int
    receipt_ns: int
    features: dict[str, Any]


class ObservationHistory:
    """Fixed-length temporal window enforcing strictly increasing sensor timestamps."""

    def __init__(self, steps: int, max_gap_ns: int) -> None:
        if steps < 1 or max_gap_ns <= 0:
            raise ValueError("ObservationHistory requires steps >= 1 and max_gap_ns > 0")
        self.steps = int(steps)
        self.max_gap_ns = int(max_gap_ns)
        self.frames: deque[TimedObservation] = deque(maxlen=self.steps)

    def clear(self) -> None:
        self.frames.clear()

    def append(self, frame: TimedObservation) -> None:
        if self.frames:
            gap_ns = frame.sensor_stamp_ns - self.frames[-1].sensor_stamp_ns
            if gap_ns <= 0:
                self.clear()
                raise ValueError("Non-increasing sensor timestamp encountered")
            if gap_ns > self.max_gap_ns:
                # Drop stale history across long sensor dropouts.
                self.clear()
        self.frames.append(frame)

    @property
    def ready(self) -> bool:
        return len(self.frames) == self.steps

    def window(self) -> tuple[TimedObservation, ...]:
        if not self.ready:
            raise RuntimeError("ObservationHistory is still warming up")
        return tuple(self.frames)


@dataclass(frozen=True)
class ActionPlan:
    """Predicted action chunk anchored to its observation receipt timestamp."""

    source_ns: int
    actions: np.ndarray              # Shape: (N_a, 6), physical joint velocities [rad/s]
    uncertainty: np.ndarray          # Shape: (N_a, 6), ensemble std dev [rad/s]
    sampling_latency_sec: float
    generation: int

    def __post_init__(self) -> None:
        if self.source_ns < 0:
            raise ValueError(f"source_ns must be non-negative, got {self.source_ns}")
        if self.actions.ndim != 2 or self.actions.shape[1] != ACTION_DOF or len(self.actions) == 0:
            raise ValueError(
                f"actions must have shape (N_a, {ACTION_DOF}) with N_a >= 1, got {self.actions.shape}"
            )
        if self.uncertainty.shape != self.actions.shape:
            raise ValueError(
                f"uncertainty shape {self.uncertainty.shape} != actions shape {self.actions.shape}"
            )
        if not np.isfinite(self.actions).all() or not np.isfinite(self.uncertainty).all():
            raise ValueError("ActionPlan contains non-finite values")
        if not isfinite(self.sampling_latency_sec) or self.sampling_latency_sec < 0.0:
            raise ValueError("sampling_latency_sec must be finite and non-negative")


class ActionScheduler:
    """Timestamp-aligned action chunk scheduler with smoothstep handoffs.

    Guarantees:
      1. Never replays expired actions (stamps past ``max_age_ns`` or chunk horizon).
      2. Publishes at most once per nominal control slot ``floor(now_ns / period_ns)``.
      3. Never interrupts an active smoothstep transition until it finishes.
    """

    def __init__(
        self,
        rate_hz: float,
        max_plan_age_sec: float,
        *,
        blend_steps: int = 3,
        max_transition_jump: float = 0.5,
    ) -> None:
        if not isfinite(rate_hz) or rate_hz <= 0.0:
            raise ValueError(f"rate_hz must be finite and positive, got {rate_hz}")
        if not isfinite(max_plan_age_sec) or max_plan_age_sec <= 0.0:
            raise ValueError(
                f"max_plan_age_sec must be finite and positive, got {max_plan_age_sec}"
            )
        if blend_steps < 1:
            raise ValueError(f"blend_steps must be >= 1, got {blend_steps}")
        if not isfinite(max_transition_jump) or max_transition_jump <= 0.0:
            raise ValueError(
                f"max_transition_jump must be finite and positive, got {max_transition_jump}"
            )

        self.period_ns: int = round(1.0e9 / rate_hz)
        self.max_age_ns: int = round(max_plan_age_sec * 1.0e9)
        self.blend_steps: int = int(blend_steps)
        self.max_transition_jump: float = float(max_transition_jump)
        self.reset()

    def reset(self) -> None:
        """Clear all active, pending, and blending plans as well as counters."""
        self.active: ActionPlan | None = None
        self.pending: ActionPlan | None = None
        self.old: ActionPlan | None = None
        self.transition_ns: int | None = None
        self.last_slot: int = -1
        self.last_published_slot: int = -1
        self.total_discarded: int = 0
        self.rejected_jumps: int = 0
        self.handoffs: int = 0

    def index(self, plan: ActionPlan, now_ns: int) -> int:
        """Compute elapsed action index k_stale = floor((t_c - t_o) / dt) (Eq. 4)."""
        return max(0, (now_ns - plan.source_ns) // self.period_ns)

    def valid(self, plan: ActionPlan | None, now_ns: int) -> bool:
        """Return True iff ``plan`` is non-future, within max age, and within horizon."""
        if plan is None:
            return False
        age_ns = now_ns - plan.source_ns
        return (
            age_ns >= 0
            and age_ns < self.max_age_ns
            and self.index(plan, now_ns) < len(plan.actions)
        )

    def remaining(self, now_ns: int) -> int:
        """Number of unconsumed executable actions remaining from ``now_ns`` onward (Eq. 6).

        Accounts for whether the current control slot has already been published by ``pop()``.
        """
        if not self.valid(self.active, now_ns):
            return 0
        assert self.active is not None
        raw_remaining = len(self.active.actions) - self.index(self.active, now_ns)
        current_slot = now_ns // self.period_ns
        already_consumed = 1 if current_slot == self.last_published_slot else 0
        return max(0, raw_remaining - already_consumed)

    def offer(self, plan: ActionPlan) -> None:
        """Register a newly inferred plan, keeping only the freshest candidate."""
        if self.pending is None or plan.source_ns > self.pending.source_ns:
            self.pending = plan

    def _try_handoff(self, now_ns: int) -> tuple[int, float, bool]:
        """Attempt timestamp-aligned replacement of ``active`` by ``pending`` (Eqs. 9-10)."""
        if self.pending is None or self.old is not None:
            return 0, 0.0, False

        candidate = self.pending
        self.pending = None

        if not self.valid(candidate, now_ns):
            return 0, 0.0, False
        if self.active is not None and candidate.source_ns <= self.active.source_ns:
            return 0, 0.0, False

        # Discard actions whose intended execution times have already elapsed.
        k_stale = self.index(candidate, now_ns)
        jump_norm = 0.0

        active_is_valid = self.valid(self.active, now_ns)
        if active_is_valid:
            assert self.active is not None
            old_action = self.active.actions[self.index(self.active, now_ns)]
            new_action = candidate.actions[k_stale]
            jump_norm = float(np.linalg.norm(new_action - old_action))

            # Reject replacement if trajectory disagreement exceeds d_max (Eq. 10).
            if jump_norm > self.max_transition_jump:
                self.rejected_jumps += 1
                return 0, jump_norm, False

            self.old = self.active
            self.transition_ns = now_ns

        self.active = candidate
        self.total_discarded += k_stale
        self.handoffs += 1
        return k_stale, jump_norm, True

    def pop(self, now_ns: int) -> dict[str, Any]:
        """Advance scheduler to ``now_ns`` and return the blended action for this slot."""
        if now_ns < 0:
            raise ValueError(f"Monotonic timestamp must be non-negative, got {now_ns}")

        slot = now_ns // self.period_ns
        if slot <= self.last_slot:
            # Guard against duplicate publication inside the same control slot.
            return self._build_result(None, None, now_ns, missed=False)
        self.last_slot = slot

        if not self.valid(self.active, now_ns):
            self.active = None
            self.old = None
            self.transition_ns = None

        skipped, jump_norm, handoff = self._try_handoff(now_ns)

        if not self.valid(self.active, now_ns):
            return self._build_result(
                None,
                None,
                now_ns,
                missed=True,
                skipped=skipped,
                handoff=handoff,
                jump_norm=jump_norm,
            )

        assert self.active is not None
        active_idx = self.index(self.active, now_ns)
        action = self.active.actions[active_idx].copy()
        variance = self.active.uncertainty[active_idx] ** 2

        # Smoothstep transition blending across blend_steps * period_ns (Eqs. 11-13).
        blending = False
        alpha = 1.0
        if self.old is not None and self.transition_ns is not None:
            blend_duration_ns = self.blend_steps * self.period_ns
            progress = float(np.clip((now_ns - self.transition_ns) / blend_duration_ns, 0.0, 1.0))
            alpha = 3.0 * (progress ** 2) - 2.0 * (progress ** 3)

            if progress < 1.0 and self.valid(self.old, now_ns):
                old_idx = self.index(self.old, now_ns)
                old_action = self.old.actions[old_idx]
                old_variance = self.old.uncertainty[old_idx] ** 2
                action = (1.0 - alpha) * old_action + alpha * action
                variance = ((1.0 - alpha) ** 2) * old_variance + (alpha ** 2) * variance
                blending = True
            else:
                self.old = None
                self.transition_ns = None

        self.last_published_slot = slot
        return self._build_result(
            action,
            np.sqrt(variance),
            now_ns,
            missed=False,
            skipped=skipped,
            handoff=handoff,
            jump_norm=jump_norm,
            blending=blending,
            alpha=alpha,
        )

    def effective_prefetch_threshold(
        self, threshold: int, latency_sec: float, margin_sec: float
    ) -> int:
        """Compute N_p^eff = max(N_p, ceil(f_c * (T_inf^95 + T_m))) (Eq. 7)."""
        if threshold < 0:
            raise ValueError(f"prefetch threshold must be >= 0, got {threshold}")
        if not isfinite(latency_sec) or latency_sec < 0.0:
            raise ValueError(f"latency_sec must be finite and >= 0, got {latency_sec}")
        if not isfinite(margin_sec) or margin_sec < 0.0:
            raise ValueError(f"margin_sec must be finite and >= 0, got {margin_sec}")

        latency_steps = ceil((latency_sec + margin_sec) * 1.0e9 / self.period_ns)
        return max(int(threshold), int(latency_steps))

    def should_prefetch(
        self,
        now_ns: int,
        threshold: int,
        latency_sec: float,
        margin_sec: float,
    ) -> bool:
        """Return True when a new asynchronous inference should be dispatched (Eq. 8)."""
        if self.pending is not None:
            return False
        effective_threshold = self.effective_prefetch_threshold(
            threshold, latency_sec, margin_sec
        )
        if not self.valid(self.active, now_ns):
            return True
        return self.remaining(now_ns) <= effective_threshold

    def _build_result(
        self,
        action: np.ndarray | None,
        uncertainty: np.ndarray | None,
        now_ns: int,
        *,
        missed: bool,
        skipped: int = 0,
        handoff: bool = False,
        jump_norm: float = 0.0,
        blending: bool = False,
        alpha: float = 1.0,
    ) -> dict[str, Any]:
        return {
            "action": action,
            "uncertainty": uncertainty,
            "remaining": self.remaining(now_ns),
            "pending": self.pending is not None,
            "handoff": handoff,
            "discarded_prefix": skipped,
            "missed": missed,
            "blending": blending,
            "blend_alpha": alpha,
            "handoff_jump_norm": jump_norm,
        }