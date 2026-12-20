"""ROS-free, monotonic-time action scheduling shared in spirit with AsyncDP.

Plans are indexed by their observation receipt time. This is an approximation
of exposure time, not a calibrated sensor-to-actuator timestamp.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite
import numpy as np


@dataclass(frozen=True)
class TimedObservation:
    sensor_stamp_ns: int
    receipt_ns: int
    features: dict


class ObservationHistory:
    def __init__(self, steps: int, max_gap_ns: int):
        if steps < 1 or max_gap_ns <= 0:
            raise ValueError('Invalid observation history configuration')
        self.steps = steps
        self.max_gap_ns = max_gap_ns
        self.frames = deque(maxlen=steps)

    def clear(self):
        self.frames.clear()

    def append(self, frame: TimedObservation):
        if self.frames:
            gap = frame.sensor_stamp_ns - self.frames[-1].sensor_stamp_ns
            if gap <= 0:
                self.clear()
                raise ValueError('Non-increasing sensor timestamp')
            if gap > self.max_gap_ns:
                self.clear()
        self.frames.append(frame)

    @property
    def ready(self):
        return len(self.frames) == self.steps

    def window(self):
        if not self.ready:
            raise RuntimeError('Observation history warming up')
        return tuple(self.frames)


@dataclass(frozen=True)
class ActionPlan:
    source_ns: int
    actions: np.ndarray
    uncertainty: np.ndarray
    sampling_latency_sec: float
    generation: int

    def __post_init__(self):
        if (self.source_ns < 0 or self.actions.ndim != 2 or
                self.actions.shape[1] != 6 or not len(self.actions) or
                self.uncertainty.shape != self.actions.shape or
                not np.isfinite(self.actions).all() or
                not np.isfinite(self.uncertainty).all()):
            raise ValueError('Invalid action plan')


class ActionScheduler:
    """Replace a valid plan with a newer one using timestamp-aligned blending.

    Never replay expired actions, never publish twice in one control slot, and
    never restart a transition while it is underway. The command filter must
    still enforce robot velocity and acceleration limits.
    """
    def __init__(self, rate_hz: float, max_plan_age_sec: float, *,
                 blend_steps: int = 3, max_transition_jump: float = 0.5):
        if (not isfinite(rate_hz) or rate_hz <= 0 or
                not isfinite(max_plan_age_sec) or max_plan_age_sec <= 0 or
                blend_steps < 1 or not isfinite(max_transition_jump) or
                max_transition_jump <= 0):
            raise ValueError('Invalid scheduler settings')
        self.period_ns = round(1e9 / rate_hz)
        self.max_age_ns = round(max_plan_age_sec * 1e9)
        self.blend_steps = int(blend_steps)
        self.max_transition_jump = float(max_transition_jump)
        self.reset()

    def reset(self):
        self.active = None
        self.pending = None
        self.old = None
        self.transition_ns = None
        self.last_slot = -1
        self.total_discarded = 0
        self.rejected_jumps = 0
        self.handoffs = 0

    def index(self, plan, now_ns):
        return max(0, (now_ns - plan.source_ns) // self.period_ns)

    def valid(self, plan, now_ns):
        return (plan is not None and plan.source_ns <= now_ns and
                now_ns - plan.source_ns < self.max_age_ns and
                self.index(plan, now_ns) < len(plan.actions))

    def remaining(self, now_ns):
        return (max(0, len(self.active.actions) - self.index(self.active, now_ns))
                if self.valid(self.active, now_ns) else 0)

    def offer(self, plan):
        if self.pending is None or plan.source_ns > self.pending.source_ns:
            self.pending = plan

    def pop(self, now_ns):
        if now_ns < 0:
            raise ValueError('Invalid monotonic time')
        slot = now_ns // self.period_ns
        if slot <= self.last_slot:
            return self._result(None, None, now_ns, missed=False)
        self.last_slot = slot
        if not self.valid(self.active, now_ns):
            self.active, self.old, self.transition_ns = None, None, None
        skipped, jump, handoff = 0, 0.0, False
        if self.pending is not None and self.old is None:
            candidate, self.pending = self.pending, None
            if (self.valid(candidate, now_ns) and
                    (self.active is None or candidate.source_ns > self.active.source_ns)):
                skipped = self.index(candidate, now_ns)
                if self.valid(self.active, now_ns):
                    old_action = self.active.actions[self.index(self.active, now_ns)]
                    new_action = candidate.actions[skipped]
                    jump = float(np.linalg.norm(new_action - old_action))
                if jump > self.max_transition_jump:
                    self.rejected_jumps += 1
                    skipped = 0
                else:
                    if self.valid(self.active, now_ns):
                        self.old = self.active
                        self.transition_ns = now_ns
                    self.active = candidate
                    self.total_discarded += skipped
                    self.handoffs += 1
                    handoff = True
        if not self.valid(self.active, now_ns):
            return self._result(None, None, now_ns, missed=True, skipped=skipped,
                                handoff=handoff, jump=jump)
        index = self.index(self.active, now_ns)
        action = self.active.actions[index].copy()
        variance = self.active.uncertainty[index] ** 2
        blending, alpha = False, 1.0
        if self.old is not None and self.transition_ns is not None:
            s = float(np.clip((now_ns - self.transition_ns) /
                              (self.blend_steps * self.period_ns), 0, 1))
            alpha = 3 * s * s - 2 * s * s * s
            if s < 1 and self.valid(self.old, now_ns):
                oi = self.index(self.old, now_ns)
                action = (1 - alpha) * self.old.actions[oi] + alpha * action
                variance = ((1 - alpha) ** 2 * self.old.uncertainty[oi] ** 2 +
                            alpha ** 2 * variance)
                blending = True
            else:
                self.old, self.transition_ns = None, None
        return self._result(action, np.sqrt(variance), now_ns, missed=False,
                            skipped=skipped, handoff=handoff, jump=jump,
                            blending=blending, alpha=alpha)

    def _result(self, action, uncertainty, now_ns, *, missed, skipped=0,
                handoff=False, jump=0.0, blending=False, alpha=1.0):
        return dict(action=action, uncertainty=uncertainty,
                    remaining=max(0, self.remaining(now_ns) - (action is not None)),
                    pending=self.pending is not None, handoff=handoff,
                    discarded_prefix=skipped, missed=missed, blending=blending,
                    blend_alpha=alpha, handoff_jump_norm=jump)

    def should_prefetch(self, now_ns, threshold, latency_sec, margin_sec):
        if self.pending is not None:
            return False
        if (threshold < 0 or not isfinite(latency_sec) or latency_sec < 0 or
                not isfinite(margin_sec) or margin_sec < 0):
            raise ValueError('Invalid prefetch settings')
        if not self.valid(self.active, now_ns):
            return True
        needed = ceil((latency_sec + margin_sec) * 1e9 / self.period_ns)
        return self.remaining(now_ns) <= max(threshold, needed)
