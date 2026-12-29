"""ROS-independent AsyncDP observation history, latency alignment, and smoothstep handoffs.

Implements Sections 4.2, 4.4, 4.5, 4.6, and 4.7 of AsyncDP:
  - Timestamped observation history O_t = {o_{t-N_o+1}, ..., o_t}.
  - Latency-aware action alignment: k_stale = floor((t_c - t_o) / dt).
  - Adaptive P95 prefetch scheduling: N_p^eff = max(N_p, ceil(f_c * (T_inf^95 + T_m))).
  - Timestamp-aligned replacement with L2 jump guard (d_t <= d_max).
  - Cubic smoothstep blending: alpha_t = 3*s^2 - 2*s^3 over T_b = blend_steps * dt.

Clock contract:
  - All scheduler timestamps use monotonic nanoseconds (time.monotonic_ns).
  - Never subtract ROS header stamps from monotonic wall/loop timestamps.
  - Physical velocity/acceleration limits and arming remain owned by the command filter.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TimedObservation:
    """Single sensory observation tagged with sensor and local monotonic receipt stamps."""

    sensor_stamp_ns: int
    receipt_ns: int
    features: dict[str, Any]


class ObservationHistory:
    """Fixed-horizon rolling window O_t of temporally consistent observations."""

    def __init__(self, steps: int, max_gap_ns: int) -> None:
        if steps < 1 or max_gap_ns <= 0:
            raise ValueError(
                f"Invalid ObservationHistory config: steps={steps}, max_gap_ns={max_gap_ns}"
            )
        self.steps = steps
        self.max_gap_ns = max_gap_ns
        self._frames: deque[TimedObservation] = deque(maxlen=steps)

    def clear(self) -> None:
        """Discard all stored historical frames."""
        self._frames.clear()

    def append(self, frame: TimedObservation) -> None:
        """Append a strictly newer observation; reset history across sensor gaps."""
        if self._frames:
            gap_ns = frame.sensor_stamp_ns - self._frames[-1].sensor_stamp_ns
            if gap_ns <= 0:
                self.clear()
                raise ValueError(
                    f"Non-increasing observation timestamp: prev={self._frames_last_stamp_or(frame.sensor_stamp_ns)}, "
                    f"gap_ns={gap_ns}"
                )
            if gap_ns > self.max_gap_ns:
                # Sensor stream stalled beyond tolerance; rebuild a contiguous window.
                self.clear()
        self._frames.append(frame)

    @staticmethod
    def _frames_last_stamp_or(fallback: int) -> int:
        return fallback

    @property
    def ready(self) -> bool:
        """True once the history contains a complete N_o-step window."""
        return len(self._frames) == self.steps

    def window(self) -> tuple[TimedObservation, ...]:
        """Return an immutable chronological tuple of length N_o."""
        if not self.ready:
            raise RuntimeError(
                f"Observation history warming up ({len(self._frames)}/{self.steps})"
            )
        return tuple(self._frames)


@dataclass(frozen=True)
class ActionPlan:
    """Denoised physical joint-velocity action chunk anchored at monotonic ``source_ns``."""

    source_ns: int
    actions: np.ndarray        # Shape: (N_a, 6), physical velocities [rad/s]
    uncertainty: np.ndarray    # Shape: (N_a, 6), ensemble std [rad/s]
    sampling_latency_sec: float
    generation: int

    def __post_init__(self) -> None:
        if (
            self.source_ns < 0
            or self.actions.ndim != 2
            or self.actions.shape[1] != 6
            or self.uncertainty.shape != self.actions.shape
            or len(self.actions) == 0
            or not np.isfinite(self.actions).all()
            or not np.isfinite(self.uncertainty).all()
            or not isfinite(self.sampling_latency_sec)
            or self.sampling_latency_sec < 0.0
        ):
            raise ValueError("Invalid ActionPlan payload")


@dataclass(frozen=True)
class ScheduleResult:
    """Outcome of a single control-rate tick of ``ActionScheduler.pop()``."""

    action: np.ndarray | None
    uncertainty: np.ndarray | None
    remaining: int
    active: bool
    pending: bool
    handoff: bool
    discarded_prefix: int
    missed: bool
    blending: bool = False
    blend_alpha: float = 0.0
    jump_norm: float = 0.0


class ActionScheduler:
    """Latency-aware action scheduler with timestamp-aligned smoothstep transitions.

    Invariants:
      1. Elapsed actions (k < k_stale) are discarded on activation.
      2. A completed pending plan can replace the active plan immediately once no
         prior transition is in progress, provided ||a_new(t) - a_old(t)||_2 <= d_max.
      3. During blending, old and new plans are indexed at the exact same monotonic
         control timestamp ``now_ns``. Neither plan is ever held past its horizon.
      4. The same discrete control slot is never emitted twice.
    """

    def __init__(
        self,
        rate_hz: float,
        max_plan_age_sec: float,
        *,
        blend_steps: int = 3,
        max_transition_jump: float = 0.5,
    ) -> None:
        if (
            not isfinite(rate_hz)
            or rate_hz <= 0.0
            or not isfinite(max_plan_age_sec)
            or max_plan_age_sec <= 0.0
        ):
            raise ValueError("rate_hz and max_plan_age_sec must be finite and positive")
        if not isinstance(blend_steps, int) or blend_steps < 1:
            raise ValueError("blend_steps must be a positive integer")
        if not isfinite(max_transition_jump) or max_transition_jump <= 0.0:
            raise ValueError("max_transition_jump must be finite and positive")

        self.rate_hz = float(rate_hz)
        self.period_ns = round(1e9 / rate_hz)
        self.max_age_ns = round(max_plan_age_sec * 1e9)
        self.blend_steps = blend_steps
        self.max_transition_jump = float(max_transition_jump)

        self.active: ActionPlan | None = None
        self.pending: ActionPlan | None = None
        self._old: ActionPlan | None = None
        self._transition_start_ns: int | None = None
        self._last_tick: int = -1

        self.total_discarded: int = 0
        self.handoff_count: int = 0
        self.rejected_jumps: int = 0

    def reset(self) -> None:
        """Clear all active, pending, and blending plans and reset counters."""
        self.active = None
        self.pending = None
        self._old = None
        self._transition_start_ns = None
        self._last_tick = -1
        self.total_discarded = 0
        self.handoff_count = 0
        self.rejected_jumps = 0

    def _index(self, plan: ActionPlan, now_ns: int) -> int:
        """Compute k_stale = floor((now_ns - source_ns) / period_ns) (Eq. 4)."""
        return max(0, (now_ns - plan.source_ns) // self.period_ns)

    def _valid(self, plan: ActionPlan, now_ns: int) -> bool:
        """True if ``plan`` is not from the future, within max age, and within horizon."""
        age_ns = now_ns - plan.source_ns
        return (
            0 <= age_ns < self.max_age_ns
            and self._index(plan, now_ns) < len(plan.actions)
        )

    def offer(self, plan: ActionPlan) -> None:
        """Stage a newly completed plan as pending (keeping only the freshest one)."""
        if self.pending is None or plan.source_ns > self.pending.source_ns:
            self.pending = plan

    def remaining(self, now_ns: int) -> int:
        """Return the number of unexecuted actions remaining in the active plan.

        Accounts for whether the discrete slot at ``now_ns`` has already been popped,
        so calling ``should_prefetch(now_ns, ...)`` immediately after ``pop(now_ns)``
        sees the exact same ``N_remaining`` reported by ``ScheduleResult.remaining``.
        """
        if self.active is None or not self._valid(self.active, now_ns):
            return 0
        index = self._index(self.active, now_ns)
        consumed_current = 1 if (now_ns // self.period_ns) == self._last_tick else 0
        return max(0, len(self.active.actions) - index - consumed_current)

    def _begin_replacement(self, now_ns: int) -> tuple[bool, int, float]:
        """Attempt timestamp-aligned handoff from ``active`` to ``pending`` (Eqs. 9-10)."""
        if self.pending is None or self._old is not None:
            return False, 0, 0.0

        candidate = self.pending
        self.pending = None

        if not self._valid(candidate, now_ns):
            return False, 0, 0.0
        if self.active is not None and candidate.source_ns <= self.active.source_ns:
            return False, 0, 0.0

        skipped = int(self._index(candidate, now_ns))
        jump_norm = 0.0

        if self.active is not None and self._valid(self.active, now_ns):
            old_action = self.active.actions[self._index(self.active, now_ns)]
            new_action = candidate.actions[skipped]
            jump_norm = float(np.linalg.norm(new_action - old_action))
            if jump_norm > self.max_transition_jump:
                # Fail closed on large trajectory disagreement; keep valid active plan.
                self.rejected_jumps += 1
                return False, 0, jump_norm
            self._old = self.active
            self._transition_start_ns = now_ns

        self.active = candidate
        self.total_discarded += skipped
        self.handoff_count += 1
        return True, skipped, jump_norm

    def pop(self, now_ns: int) -> ScheduleResult:
        """Retrieve the timestamp-aligned (and optionally blended) action for ``now_ns``."""
        if now_ns < 0:
            raise ValueError("now_ns must be non-negative monotonic nanoseconds")

        # Never emit two commands for the same discrete control period.
        tick = now_ns // self.period_ns
        if tick <= self._last_tick:
            return ScheduleResult(
                action=None,
                uncertainty=None,
                remaining=self.remaining(now_ns),
                active=self.active is not None,
                pending=self.pending is not None,
                handoff=False,
                discarded_prefix=0,
                missed=False,
            )
        self._last_tick = tick

        # Clear expired active plan before evaluating pending handoffs.
        if self.active is not None and not self._valid(self.active, now_ns):
            self.active = None
            self._old = None
            self._transition_start_ns = None

        handoff, skipped, jump_norm = self._begin_replacement(now_ns)
        if self.active is None or not self._valid(self.active, now_ns):
            return ScheduleResult(
                action=None,
                uncertainty=None,
                remaining=0,
                active=False,
                pending=self.pending is not None,
                handoff=handoff,
                discarded_prefix=skipped,
                missed=True,
                jump_norm=jump_norm,
            )

        index = self._index(self.active, now_ns)
        action = self.active.actions[index].copy()
        variance = np.square(self.active.uncertainty[index])

        blending = False
        alpha = 1.0
        if self._old is not None and self._transition_start_ns is not None:
            # Smoothstep transition over T_b = blend_steps * dt (Eqs. 11-13).
            elapsed = (now_ns - self._transition_start_ns) / (
                self.blend_steps * self.period_ns
            )
            s = float(np.clip(elapsed, 0.0, 1.0))
            alpha = 3.0 * s * s - 2.0 * s * s * s
            if s < 1.0 and self._valid(self._old, now_ns):
                old_index = self._index(self._old, now_ns)
                action = (1.0 - alpha) * self._old.actions[old_index] + alpha * action
                variance = (
                    (1.0 - alpha) ** 2 * np.square(self._old.uncertainty[old_index])
                    + alpha ** 2 * variance
                )
                blending = True
            else:
                # Transition completed or old plan expired; retire old plan permanently.
                self._old = None
                self._transition_start_ns = None

        remaining_after = max(0, len(self.active.actions) - index - 1)
        return ScheduleResult(
            action=action,
            uncertainty=np.sqrt(variance),
            remaining=remaining_after,
            active=True,
            pending=self.pending is not None,
            handoff=handoff,
            discarded_prefix=skipped,
            missed=False,
            blending=blending,
            blend_alpha=alpha,
            jump_norm=jump_norm,
        )

    def effective_prefetch_threshold(
        self,
        threshold: int,
        estimated_latency_sec: float,
        margin_sec: float = 0.0,
    ) -> int:
        """Compute N_p^eff = max(N_p, ceil(f_c * (T_inf^95 + T_m))) (Eq. 7)."""
        if (
            not isfinite(estimated_latency_sec)
            or estimated_latency_sec < 0.0
            or not isfinite(margin_sec)
            or margin_sec < 0.0
        ):
            raise ValueError("estimated_latency_sec and margin_sec must be finite >= 0")
        needed = ceil((estimated_latency_sec + margin_sec) * 1e9 / self.period_ns)
        return max(int(threshold), needed)

    def should_prefetch(
        self,
        now_ns: int,
        threshold: int,
        estimated_latency_sec: float,
        margin_sec: float = 0.0,
    ) -> bool:
        """Evaluate prefetch condition N_remaining <= N_p^eff (Eq. 8)."""
        if self.pending is not None:
            return False
        effective = self.effective_prefetch_threshold(
            threshold, estimated_latency_sec, margin_sec
        )
        if self.active is None:
            return True
        return self.remaining(now_ns) <= effective