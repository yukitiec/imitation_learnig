"""ROS-free, monotonic-time action scheduler for AsyncACT (parity with AsyncDP/AsyncFlow).

Implements:
  - Eq. (4)-(6)  : Latency-aware stale prefix discarding (k_stale)
  - Eq. (7)-(9)  : Latency-aware adaptive prefetching (N_p^eff from P95 latency)
  - Eq. (10)-(11): L2 transition jump guard (d_t <= d_max)
  - Eq. (12)-(13): Finite-duration cubic smoothstep blending between overlapping chunks

Note: Plans are anchored to monotonic observation-receipt time ``source_ns``.
Physical velocity and acceleration limits remain enforced downstream by the
independent ``act_command_filter_node``.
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
    """Single timestamped observation entry stored in ObservationHistory."""

    sensor_stamp_ns: int
    receipt_ns: int
    features: dict[str, Any]


class ObservationHistory:
    """Fixed-length temporal window enforcing monotonic sensor timestamps and gap limits."""

    def __init__(self, steps: int, max_gap_ns: int) -> None:
        if steps < 1 or max_gap_ns <= 0:
            raise ValueError(
                f"ObservationHistory requires steps >= 1 and max_gap_ns > 0, "
                f"got steps={steps}, max_gap_ns={max_gap_ns}"
            )
        self.steps = int(steps)
        self.max_gap_ns = int(max_gap_ns)
        self.frames: deque[TimedObservation] = deque(maxlen=self.steps)

    def clear(self) -> None:
        self.frames.clear()

    def append(self, frame: TimedObservation) -> None:
        """Append a newer observation; reset history if a large inter-frame gap occurs."""
        if self.frames:
            gap_ns = frame.sensor_stamp_ns - self.frames[-1].sensor_stamp_ns
            if gap_ns < 0:
                self.clear()
                raise ValueError(
                    f"Backward sensor timestamp encountered: "
                    f"prev={self.frames[-1].sensor_stamp_ns}, curr={frame.sensor_stamp_ns}"
                )
            if gap_ns == 0:
                if self.steps == 1:
                    self.frames[-1] = frame
                    return
                self.clear()
                raise ValueError(
                    f"Non-increasing sensor timestamp encountered: {frame.sensor_stamp_ns}"
                )
            if gap_ns > self.max_gap_ns:
                self.clear()
        self.frames.append(frame)

    @property
    def ready(self) -> bool:
        return len(self.frames) == self.steps

    def window(self) -> tuple[TimedObservation, ...]:
        if not self.ready:
            raise RuntimeError(
                f"ObservationHistory warming up ({len(self.frames)}/{self.steps})"
            )
        return tuple(self.frames)


@dataclass(frozen=True)
class ActionPlan:
    """Predicted 6-DoF joint-velocity chunk anchored to observation receipt time."""

    source_ns: int
    actions: np.ndarray              # Shape: (N_plan, 6), physical joint velocities [rad/s]
    uncertainty: np.ndarray          # Shape: (N_plan, 6), ensemble std dev [rad/s]
    sampling_latency_sec: float
    generation: int
    raw_action_l2_norm: float = 0.0

    def __post_init__(self) -> None:
        if self.source_ns < 0:
            raise ValueError(f"source_ns must be non-negative, got {self.source_ns}")
        if self.actions.ndim != 2 or self.actions.shape[1] != ACTION_DOF or len(self.actions) == 0:
            raise ValueError(
                f"actions must have shape (N_plan, {ACTION_DOF}) with N_plan >= 1, "
                f"got {self.actions.shape}"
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
    """Timestamp-aligned action chunk scheduler with jump guard and smoothstep handoffs."""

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

        self.rate_hz: float = float(rate_hz)
        self.period_ns: int = round(1.0e9 / self.rate_hz)
        self.max_age_ns: int = round(float(max_plan_age_sec) * 1.0e9)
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
        self.expired_candidates: int = 0
        self.handoffs: int = 0
        self.last_handoff_status: str = "NONE"

    def index(self, plan: ActionPlan, now_ns: int) -> int:
        """Compute elapsed action index k_stale = floor((t_c - t_o) / dt) [Eq. (4)]."""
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
        """Number of unconsumed executable actions remaining from ``now_ns`` onward [Eq. (6)]."""
        if not self.valid(self.active, now_ns):
            return 0
        assert self.active is not None
        raw_remaining = len(self.active.actions) - self.index(self.active, now_ns)
        current_slot = now_ns // self.period_ns
        already_consumed = 1 if current_slot == self.last_published_slot else 0
        return max(0, raw_remaining - already_consumed)

    def offer(self, plan: ActionPlan) -> None:
        """Stage a newly inferred plan, keeping only the freshest candidate."""
        if self.pending is None or plan.source_ns > self.pending.source_ns:
            self.pending = plan

    def _try_handoff(self, now_ns: int) -> tuple[int, float, bool]:
        """Attempt timestamp-aligned replacement of ``active`` by ``pending`` [Eq. (10)-(11)]."""
        if self.pending is None or self.old is not None:
            return 0, 0.0, False

        candidate, self.pending = self.pending, None

        if not self.valid(candidate, now_ns):
            self.expired_candidates += 1
            self.last_handoff_status = (
                f"CANDIDATE_EXPIRED(age={(now_ns - candidate.source_ns) * 1e-6:.1f}ms,"
                f"idx={self.index(candidate, now_ns)}/{len(candidate.actions)})"
            )
            return 0, 0.0, False

        if self.active is not None and candidate.source_ns <= self.active.source_ns:
            self.last_handoff_status = "CANDIDATE_OLDER_THAN_ACTIVE"
            return 0, 0.0, False

        k_stale = self.index(candidate, now_ns)
        jump_norm = 0.0

        if self.valid(self.active, now_ns):
            assert self.active is not None
            old_action = self.active.actions[self.index(self.active, now_ns)]
            new_action = candidate.actions[k_stale]
            jump_norm = float(np.linalg.norm(new_action - old_action))

            if jump_norm > self.max_transition_jump:
                self.rejected_jumps += 1
                self.last_handoff_status = (
                    f"JUMP_REJECTED({jump_norm:.3f}>{self.max_transition_jump:.3f})"
                )
                return 0, jump_norm, False

            self.old = self.active
            self.transition_ns = now_ns

        self.active = candidate
        self.total_discarded += k_stale
        self.handoffs += 1
        self.last_handoff_status = "ACCEPTED"
        return k_stale, jump_norm, True

    def pop(self, now_ns: int) -> dict[str, Any]:
        """Advance scheduler to ``now_ns`` and return the blended action for this slot."""
        if now_ns < 0:
            raise ValueError(f"Monotonic timestamp must be non-negative, got {now_ns}")

        slot = now_ns // self.period_ns
        if slot <= self.last_slot:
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
        variance = np.square(self.active.uncertainty[active_idx])

        # Cubic smoothstep trajectory transition [Eq. (12)-(13)].
        blending = False
        alpha = 1.0
        if self.old is not None and self.transition_ns is not None:
            blend_duration_ns = self.blend_steps * self.period_ns
            progress = float(
                np.clip((now_ns - self.transition_ns) / blend_duration_ns, 0.0, 1.0)
            )
            alpha = 3.0 * (progress ** 2) - 2.0 * (progress ** 3)

            if progress < 1.0 and self.valid(self.old, now_ns):
                old_idx = self.index(self.old, now_ns)
                old_action = self.old.actions[old_idx]
                old_variance = np.square(self.old.uncertainty[old_idx])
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
        """Compute N_p^eff = max(N_p, ceil(f_c * (T_inf^95 + T_m))) [Eq. (7)]."""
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
        """Return True when a new asynchronous inference should be dispatched [Eq. (9)]."""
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
            "expired_candidates": self.expired_candidates,
            "last_handoff_status": self.last_handoff_status,
        }