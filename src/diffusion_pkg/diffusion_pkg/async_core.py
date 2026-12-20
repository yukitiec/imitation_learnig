"""ROS-independent AsyncDP observation history and smoothstep plan handoffs.

All scheduler timestamps use monotonic nanoseconds. Never subtract ROS source
stamps from monotonic time. The command filter remains the safety authority.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any
import numpy as np

@dataclass(frozen=True)
class TimedObservation:
    sensor_stamp_ns: int
    receipt_ns: int
    features: dict[str, Any]

class ObservationHistory:
    def __init__(self, steps: int, max_gap_ns: int):
        if steps < 1 or max_gap_ns <= 0:
            raise ValueError('Invalid observation history configuration')
        self.steps = steps
        self.max_gap_ns = max_gap_ns
        self._frames = deque(maxlen=steps)

    def clear(self):
        self._frames.clear()

    def append(self, frame: TimedObservation):
        if self._frames:
            gap = frame.sensor_stamp_ns - self._frames[-1].sensor_stamp_ns
            if gap <= 0:
                self.clear()
                raise ValueError('Non-increasing observation timestamp')
            if gap > self.max_gap_ns:
                self.clear()
        self._frames.append(frame)

    @property
    def ready(self):
        return len(self._frames) == self.steps

    def window(self):
        if not self.ready:
            raise RuntimeError('Observation history warming up')
        return tuple(self._frames)

@dataclass(frozen=True)
class ActionPlan:
    source_ns: int
    actions: np.ndarray
    uncertainty: np.ndarray
    sampling_latency_sec: float
    generation: int

    def __post_init__(self):
        if (self.source_ns < 0 or self.actions.ndim != 2 or self.actions.shape[1] != 6
                or self.uncertainty.shape != self.actions.shape or not len(self.actions)
                or not np.isfinite(self.actions).all() or not np.isfinite(self.uncertainty).all()):
            raise ValueError('Invalid action plan')

@dataclass(frozen=True)
class ScheduleResult:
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
    """Timestamp-aligned replacement with short smoothstep transition.

    A completed pending plan is eligible for replacement immediately. During
    blending, old/new actions are evaluated at the SAME monotonic time slot.
    No old action is held beyond its valid horizon. A transition cannot be
    restarted by another plan until it finishes or either plan expires.
    """
    def __init__(self, rate_hz: float, max_plan_age_sec: float, *,
                 blend_steps: int = 3, max_transition_jump: float = 0.5):
        if not isfinite(rate_hz) or rate_hz <= 0 or not isfinite(max_plan_age_sec) or max_plan_age_sec <= 0:
            raise ValueError('Invalid scheduler settings')
        if not isinstance(blend_steps, int) or blend_steps < 1:
            raise ValueError('blend_steps must be a positive integer')
        if not isfinite(max_transition_jump) or max_transition_jump <= 0:
            raise ValueError('max_transition_jump must be positive')
        self.period_ns = round(1e9 / rate_hz)
        self.max_age_ns = round(max_plan_age_sec * 1e9)
        self.blend_steps = blend_steps
        self.max_transition_jump = max_transition_jump
        self.active: ActionPlan | None = None
        self.pending: ActionPlan | None = None
        self._old: ActionPlan | None = None
        self._transition_start: int | None = None
        self._last_tick = -1
        self.total_discarded = 0
        self.handoff_count = 0
        self.rejected_jumps = 0

    def reset(self):
        self.active = None
        self.pending = None
        self._old = None
        self._transition_start = None
        self._last_tick = -1
        self.total_discarded = 0
        self.handoff_count = 0
        self.rejected_jumps = 0

    def _index(self, plan: ActionPlan, now_ns: int) -> int:
        return max(0, (now_ns - plan.source_ns) // self.period_ns)

    def _valid(self, plan: ActionPlan, now_ns: int) -> bool:
        return (plan.source_ns <= now_ns and now_ns - plan.source_ns < self.max_age_ns
                and self._index(plan, now_ns) < len(plan.actions))

    def offer(self, plan: ActionPlan):
        # A newer completed plan replaces a pending plan, never an active one
        # while a smoothstep transition is already in progress.
        if self.pending is None or plan.source_ns > self.pending.source_ns:
            self.pending = plan

    def remaining(self, now_ns: int) -> int:
        if self.active is None or not self._valid(self.active, now_ns):
            return 0
        return max(0, len(self.active.actions) - self._index(self.active, now_ns))

    def _begin_replacement(self, now_ns: int) -> tuple[bool, int, float]:
        if self.pending is None or self._old is not None:
            return False, 0, 0.0
        candidate = self.pending
        self.pending = None
        if not self._valid(candidate, now_ns):
            return False, 0, 0.0
        if self.active is not None and candidate.source_ns <= self.active.source_ns:
            return False, 0, 0.0
        skipped = int(self._index(candidate, now_ns))
        jump = 0.0
        if self.active is not None and self._valid(self.active, now_ns):
            old_action = self.active.actions[self._index(self.active, now_ns)]
            new_action = candidate.actions[skipped]
            jump = float(np.linalg.norm(new_action - old_action))
            if jump > self.max_transition_jump:
                # Fail closed for a large disagreement. Keep the valid old plan.
                self.rejected_jumps += 1
                return False, 0, jump
            self._old = self.active
            self._transition_start = now_ns
        self.active = candidate
        self.total_discarded += skipped
        self.handoff_count += 1
        return True, skipped, jump

    def pop(self, now_ns: int) -> ScheduleResult:
        if now_ns < 0:
            raise ValueError('Invalid monotonic time')
        # Never publish the same control slot twice.
        tick = now_ns // self.period_ns
        if tick <= self._last_tick:
            return ScheduleResult(None, None, self.remaining(now_ns), self.active is not None,
                                  self.pending is not None, False, 0, False)
        self._last_tick = tick
        if self.active is not None and not self._valid(self.active, now_ns):
            self.active = None
            self._old = None
            self._transition_start = None
        handoff, skipped, jump = self._begin_replacement(now_ns)
        if self.active is None or not self._valid(self.active, now_ns):
            return ScheduleResult(None, None, 0, False, self.pending is not None,
                                  handoff, skipped, True, jump_norm=jump)
        index = self._index(self.active, now_ns)
        action = self.active.actions[index].copy()
        variance = np.square(self.active.uncertainty[index])
        blending = False
        alpha = 1.0
        if self._old is not None and self._transition_start is not None:
            elapsed = (now_ns - self._transition_start) / (self.blend_steps * self.period_ns)
            s = float(np.clip(elapsed, 0.0, 1.0))
            alpha = 3 * s * s - 2 * s * s * s
            if s < 1.0 and self._valid(self._old, now_ns):
                old_index = self._index(self._old, now_ns)
                action = (1 - alpha) * self._old.actions[old_index] + alpha * action
                # Independent ensemble uncertainty approximation; does not
                # include between-plan disagreement.
                variance = ((1 - alpha) ** 2 * np.square(self._old.uncertainty[old_index])
                            + alpha ** 2 * variance)
                blending = True
            else:
                # Old plan has expired or transition is complete. Never reuse it.
                self._old = None
                self._transition_start = None
        remaining = max(0, len(self.active.actions) - index - 1)
        return ScheduleResult(action, np.sqrt(variance), remaining, True,
                              self.pending is not None, handoff, skipped, False,
                              blending, alpha, jump)

    def should_prefetch(self, now_ns: int, threshold: int,
                        estimated_latency_sec: float, margin_sec: float = 0.0) -> bool:
        if self.pending is not None:
            return False
        if not isfinite(estimated_latency_sec) or estimated_latency_sec < 0 or margin_sec < 0:
            raise ValueError('Invalid sampling latency or margin')
        if self.active is None:
            return True
        needed = ceil((estimated_latency_sec + margin_sec) * 1e9 / self.period_ns)
        return self.remaining(now_ns) <= max(threshold, needed)
