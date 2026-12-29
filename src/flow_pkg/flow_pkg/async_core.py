"""ROS-free, monotonic-time action scheduling for AsyncFlow (parity with AsyncDP).

Mathematical contract (see AsyncDP_Mathematical_Description.md):
  - Eq. (4)-(6): Latency-aware action alignment using monotonic receipt time t_o.
  - Eq. (7)-(8): Latency-aware prefetch threshold from P95 inference time + margin.
  - Eq. (9)-(10): L2 action-disagreement transition guard (max_transition_jump).
  - Eq. (11)-(13): Finite-duration cubic smoothstep trajectory handoff.

Note: Observation receipt time t_o approximates camera exposure time. Physical
velocity and acceleration limits remain enforced downstream by the independent
ACT command filter node.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TimedObservation:
    """One timestamped observation snapshot stored in ObservationHistory."""

    sensor_stamp_ns: int
    receipt_ns: int
    features: dict[str, Any]


class ObservationHistory:
    """Fixed-length temporal window of contiguous sensor observations."""

    def __init__(self, steps: int, max_gap_ns: int) -> None:
        if steps < 1 or max_gap_ns <= 0:
            raise ValueError(
                f"Invalid ObservationHistory config: steps={steps}, max_gap_ns={max_gap_ns}"
            )
        self.steps = int(steps)
        self.max_gap_ns = int(max_gap_ns)
        self.frames: deque[TimedObservation] = deque(maxlen=self.steps)

    def clear(self) -> None:
        self.frames.clear()

    def append(self, frame: TimedObservation) -> None:
        """Append a strictly newer observation; reset history if a large time gap occurs."""
        if self.frames:
            gap_ns = frame.sensor_stamp_ns - self.frames[-1].sensor_stamp_ns
            if gap_ns <= 0:
                self.clear()
                raise ValueError(
                    f"Non-increasing sensor timestamp: prev={self.frames[-1].sensor_stamp_ns}, "
                    f"curr={frame.sensor_stamp_ns}"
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
                f"Observation history warming up ({len(self.frames)}/{self.steps})"
            )
        return tuple(self.frames)


@dataclass(frozen=True)
class ActionPlan:
    """One timestamped 6-DoF joint-velocity plan returned by the GPU worker."""

    source_ns: int
    actions: np.ndarray            # (N_plan, 6) physical joint velocities [rad/s]
    uncertainty: np.ndarray        # (N_plan, 6) ensemble std [rad/s] (zeros if single model)
    sampling_latency_sec: float
    generation: int

    def __post_init__(self) -> None:
        if (
            self.source_ns < 0
            or self.actions.ndim != 2
            or self.actions.shape[1] != 6
            or len(self.actions) == 0
            or self.uncertainty.shape != self.actions.shape
            or not np.isfinite(self.actions).all()
            or not np.isfinite(self.uncertainty).all()
            or not isfinite(self.sampling_latency_sec)
            or self.sampling_latency_sec < 0.0
        ):
            raise ValueError("Invalid ActionPlan payload")


class ActionScheduler:
    """Timestamp-aligned action queue with smoothstep replacement and jump guard.

    Guarantees:
      - Never replays expired actions beyond ``max_plan_age_sec`` or chunk length.
      - Never publishes more than one action per discrete control slot.
      - Never interrupts an in-progress smoothstep blend; newer plans wait in
        ``pending`` (keeping only the latest) until the blend completes.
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
            or blend_steps < 1
            or not isfinite(max_transition_jump)
            or max_transition_jump <= 0.0
        ):
            raise ValueError("Invalid ActionScheduler settings")

        self.rate_hz = float(rate_hz)
        self.period_ns = round(1e9 / self.rate_hz)
        self.max_age_ns = round(float(max_plan_age_sec) * 1e9)
        self.blend_steps = int(blend_steps)
        self.max_transition_jump = float(max_transition_jump)
        self.reset()

    def reset(self) -> None:
        self.active: ActionPlan | None = None
        self.pending: ActionPlan | None = None
        self.old: ActionPlan | None = None
        self.transition_ns: int | None = None
        self.last_slot: int = -1
        self.total_discarded: int = 0
        self.rejected_jumps: int = 0
        self.handoffs: int = 0

    def index(self, plan: ActionPlan, now_ns: int) -> int:
        """Compute k_stale = floor((t_c - t_o) / dt), clamped at 0."""
        return max(0, (now_ns - plan.source_ns) // self.period_ns)

    def valid(self, plan: ActionPlan | None, now_ns: int) -> bool:
        """Return True if ``plan`` is fresh and still has actions at ``now_ns``."""
        return (
            plan is not None
            and plan.source_ns <= now_ns
            and (now_ns - plan.source_ns) < self.max_age_ns
            and self.index(plan, now_ns) < len(plan.actions)
        )

    def remaining(self, now_ns: int) -> int:
        """Return remaining executable steps in the active plan at ``now_ns``."""
        if not self.valid(self.active, now_ns):
            return 0
        assert self.active is not None
        return max(0, len(self.active.actions) - self.index(self.active, now_ns))

    def offer(self, plan: ActionPlan) -> None:
        """Stage a newly sampled plan, retaining only the freshest pending candidate."""
        if self.pending is None or plan.source_ns > self.pending.source_ns:
            self.pending = plan

    def effective_prefetch_threshold(
        self,
        threshold: int,
        latency_sec: float,
        margin_sec: float,
    ) -> int:
        """Compute N_p^eff = max(N_p, ceil(f_c * (T_inf^95 + T_m))) [Eq. (7)]."""
        if (
            threshold < 0
            or not isfinite(latency_sec)
            or latency_sec < 0.0
            or not isfinite(margin_sec)
            or margin_sec < 0.0
        ):
            raise ValueError(
                f"Invalid prefetch settings: threshold={threshold}, "
                f"latency_sec={latency_sec}, margin_sec={margin_sec}"
            )
        needed = ceil((latency_sec + margin_sec) * 1e9 / self.period_ns)
        return max(int(threshold), int(needed))

    def should_prefetch(
        self,
        now_ns: int,
        threshold: int,
        latency_sec: float,
        margin_sec: float,
    ) -> bool:
        """Return True when the worker should launch the next inference pass."""
        if self.pending is not None:
            return False
        effective = self.effective_prefetch_threshold(threshold, latency_sec, margin_sec)
        if not self.valid(self.active, now_ns):
            return True
        return self.remaining(now_ns) <= effective

    def pop(self, now_ns: int) -> dict[str, Any]:
        """Advance one control tick, handling handoffs, jump guards, and blending."""
        if now_ns < 0:
            raise ValueError("Invalid negative monotonic timestamp")

        slot = now_ns // self.period_ns
        if slot <= self.last_slot:
            return self._result(None, None, now_ns, missed=False)
        self.last_slot = slot

        # Expire active plan if its age or action horizon has elapsed.
        if not self.valid(self.active, now_ns):
            self.active = None
            self.old = None
            self.transition_ns = None

        skipped = 0
        jump = 0.0
        handoff = False

        # Attempt handoff only when no smoothstep transition is currently active.
        if self.pending is not None and self.old is None:
            candidate, self.pending = self.pending, None
            is_newer = (
                self.active is None or candidate.source_ns > self.active.source_ns
            )
            if self.valid(candidate, now_ns) and is_newer:
                skipped = self.index(candidate, now_ns)
                if self.valid(self.active, now_ns):
                    assert self.active is not None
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
            return self._result(
                None,
                None,
                now_ns,
                missed=True,
                skipped=skipped,
                handoff=handoff,
                jump=jump,
            )

        assert self.active is not None
        idx = self.index(self.active, now_ns)
        action = self.active.actions[idx].copy()
        variance = np.square(self.active.uncertainty[idx])

        # Apply cubic smoothstep blending between old and new plans [Eq. (11)-(13)].
        blending = False
        alpha = 1.0
        if self.old is not None and self.transition_ns is not None:
            blend_duration_ns = self.blend_steps * self.period_ns
            s = float(np.clip((now_ns - self.transition_ns) / blend_duration_ns, 0.0, 1.0))
            alpha = 3.0 * s * s - 2.0 * s * s * s
            if s < 1.0 and self.valid(self.old, now_ns):
                old_idx = self.index(self.old, now_ns)
                action = (1.0 - alpha) * self.old.actions[old_idx] + alpha * action
                variance = (
                    ((1.0 - alpha) ** 2) * np.square(self.old.uncertainty[old_idx])
                    + (alpha ** 2) * variance
                )
                blending = True
            else:
                self.old = None
                self.transition_ns = None

        return self._result(
            action,
            np.sqrt(variance),
            now_ns,
            missed=False,
            skipped=skipped,
            handoff=handoff,
            jump=jump,
            blending=blending,
            alpha=alpha,
        )

    def _result(
        self,
        action: np.ndarray | None,
        uncertainty: np.ndarray | None,
        now_ns: int,
        *,
        missed: bool,
        skipped: int = 0,
        handoff: bool = False,
        jump: float = 0.0,
        blending: bool = False,
        alpha: float = 1.0,
    ) -> dict[str, Any]:
        remaining_after = max(0, self.remaining(now_ns) - (1 if action is not None else 0))
        return {
            "action": action,
            "uncertainty": uncertainty,
            "remaining": remaining_after,
            "pending": self.pending is not None,
            "handoff": handoff,
            "discarded_prefix": skipped,
            "missed": missed,
            "blending": blending,
            "blend_alpha": alpha,
            "handoff_jump_norm": jump,
        }