"""End-Effector motion similarity, arrival-time blending, and safety filtering.

Used by ``ibvs_blend_control_node.py`` to combine IBVS joint velocities with
Imitation Learning joint velocities while keeping IBVS strictly prioritized
when a valid intercept target is active.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from mpc_pkg.robot.ur5e_fk import URCustom

DOF = 6
VALID_SIMILARITY_SPACES = ("ee_3d", "image_ee", "joint")


def ur5e_translational_jacobian(
    q: np.ndarray,
    tool_offset_m: np.ndarray | None = None,
    fk: URCustom | None = None,
) -> np.ndarray:
    """Compute the 3x6 UR5e translational End-Effector Jacobian J_v(q) via URCustom.

    Args:
        q: Joint angles [rad], shape (6,), ordered shoulder_pan -> wrist_3.
        tool_offset_m: Optional 3D tool-center-point offset [m] expressed in the
            UR5e tool0 flange frame (e.g., racket sweet-spot offset).
        fk: Optional pre-instantiated ``URCustom`` instance reused across ticks.

    Returns:
        3x6 matrix mapping joint velocity qdot [rad/s] to EE linear velocity [m/s]
        in the world frame defined by ``mpc_pkg.robot.ur5e_fk.URCustom``.
    """
    angles = np.asarray(q, dtype=float)
    if angles.shape != (DOF,) or not np.isfinite(angles).all():
        raise ValueError("Joint configuration q must contain 6 finite values")

    model = URCustom() if fk is None else fk
    model.cal_jacobian(angles)
    j_v = model.J[:3, :].copy()

    if tool_offset_m is not None:
        offset = np.asarray(tool_offset_m, dtype=float)
        if offset.shape == (3,) and np.isfinite(offset).all() and np.any(offset != 0.0):
            # v_tcp = v_flange + omega x (R_06 @ offset) = (J_v + J_w x r_tool) @ qdot
            r_tool = model.T06[:3, :3] @ offset
            j_w = model.J[3:, :]
            j_v = j_v + np.cross(j_w.T, r_tool).T

    return j_v


@dataclass
class FirstOrderLowPass:
    """Stateful first-order exponential low-pass filter for a 6D vector.

    Matches the formulation in ``act_pkg/act_pkg/filter_node.py``.
    """

    cutoff_hz: float
    value: np.ndarray
    initialized: bool = False

    def reset(self) -> None:
        self.value.fill(0.0)
        self.initialized = False

    def update(self, sample: np.ndarray, dt: float) -> np.ndarray:
        if not self.initialized:
            self.value = sample.copy()
            self.initialized = True
            return self.value.copy()

        alpha = 1.0 - math.exp(-2.0 * math.pi * self.cutoff_hz * max(dt, 0.0))
        self.value += alpha * (sample - self.value)
        return self.value.copy()


@dataclass
class ScalarLowPass:
    """Stateful first-order low-pass filter for smooth blending-weight transitions."""

    cutoff_hz: float
    value: float = 0.0
    initialized: bool = False

    def reset(self, initial: float = 0.0) -> None:
        self.value = float(initial)
        self.initialized = False

    def update(self, target: float, dt: float) -> float:
        target = float(np.clip(target, 0.0, 1.0))
        if not self.initialized or self.cutoff_hz <= 0.0:
            self.value = target
            self.initialized = True
            return self.value

        alpha = 1.0 - math.exp(-2.0 * math.pi * self.cutoff_hz * max(dt, 0.0))
        self.value = float(np.clip(self.value + alpha * (target - self.value), 0.0, 1.0))
        return self.value


@dataclass(frozen=True)
class BlendConfig:
    """Parameters governing IBVS + Imitation Learning motion blending."""

    similarity_space: str = "ee_3d"           # 'ee_3d', 'image_ee', or 'joint'
    tool_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    arrival_near_sec: float = 0.30            # Below this: w_time = 1.0 (full IBVS priority)
    arrival_far_sec: float = 1.20             # Above this: w_time = time_weight_min
    time_weight_min: float = 0.55             # Minimum IBVS priority even when ball is far
    il_max_weight: float = 0.45               # Hard cap on IL contribution during ACTIVE target
    min_cosine_similarity: float = 0.0        # Cosine <= this yields zero similarity (IBVS wins)
    magnitude_weight: float = 0.30            # Weight of speed-ratio term in [0, 1]
    min_ibvs_speed: float = 1e-3              # Threshold below which IBVS motion is negligible
    min_il_speed: float = 1e-3                # Threshold below which IL motion is negligible
    weight_lowpass_hz: float = 15.0           # Smoothing cutoff for w_ibvs transitions
    hold_zero_on_target_reached: bool = True  # Hold intercept point when IBVS reaches tolerance
    il_weight_when_target_reached: float = 0.0

    def validate(self) -> None:
        if self.similarity_space not in VALID_SIMILARITY_SPACES:
            raise ValueError(
                f"similarity_space must be one of {VALID_SIMILARITY_SPACES}, "
                f"got {self.similarity_space!r}"
            )
        if not (0.0 < self.arrival_near_sec < self.arrival_far_sec):
            raise ValueError("Require 0 < arrival_near_sec < arrival_far_sec")
        if not (0.0 <= self.time_weight_min <= 1.0):
            raise ValueError("time_weight_min must lie in [0, 1]")
        if not (0.0 <= self.il_max_weight <= 1.0):
            raise ValueError("il_max_weight must lie in [0, 1]")
        if not (-1.0 <= self.min_cosine_similarity < 1.0):
            raise ValueError("min_cosine_similarity must lie in [-1, 1)")
        if not (0.0 <= self.magnitude_weight <= 1.0):
            raise ValueError("magnitude_weight must lie in [0, 1]")
        if not (0.0 <= self.il_weight_when_target_reached <= 1.0):
            raise ValueError("il_weight_when_target_reached must lie in [0, 1]")
        if self.min_ibvs_speed <= 0.0 or self.min_il_speed <= 0.0:
            raise ValueError("min_ibvs_speed and min_il_speed must be positive")
        if not math.isfinite(self.weight_lowpass_hz) or self.weight_lowpass_hz < 0.0:
            raise ValueError("weight_lowpass_hz must be finite and non-negative")


@dataclass(frozen=True)
class BlendDecision:
    """Output of a single blending evaluation tick."""

    command: np.ndarray          # Blended 6D joint velocity [rad/s] before safety filter
    w_ibvs: float                # Applied IBVS weight in [0, 1]
    w_il: float                  # Applied IL weight in [0, 1] (= 1 - w_ibvs when active)
    w_ibvs_raw: float            # Unsmoothed IBVS weight
    w_time: float                # Arrival-time priority factor in [time_weight_min, 1]
    motion_similarity: float     # Combined EE motion similarity in [0, 1]
    direction_cos: float | None  # Cosine similarity of EE velocities in [-1, 1]
    magnitude_sim: float | None  # Speed-magnitude similarity in [0, 1]
    mode: str                    # 'IBVS_ONLY', 'BLENDED', 'IL_ONLY', or 'HOLD_ZERO'


class MotionBlender:
    """Combines IBVS and IL velocities using EE motion similarity and arrival time."""

    def __init__(self, config: BlendConfig) -> None:
        config.validate()
        self.cfg = config
        self._tool_offset = np.asarray(config.tool_offset_m, dtype=float)
        self._ur_fk = URCustom()
        self._weight_lpf = ScalarLowPass(cutoff_hz=config.weight_lowpass_hz, value=0.0)

    def reset(self, initial_w_ibvs: float = 0.0) -> None:
        self._weight_lpf.reset(initial_w_ibvs)

    def _compute_time_weight(self, arrival_sec: float | None) -> float:
        """Return IBVS priority weight based on remaining time until ball arrival."""
        if arrival_sec is None or not math.isfinite(arrival_sec):
            # Conservative fallback: prioritize IBVS if remaining arrival time is unknown.
            return 1.0
        span = self.cfg.arrival_far_sec - self.cfg.arrival_near_sec
        u = float(np.clip((self.cfg.arrival_far_sec - arrival_sec) / span, 0.0, 1.0))
        smooth = 3.0 * u * u - 2.0 * u * u * u
        return float(self.cfg.time_weight_min + (1.0 - self.cfg.time_weight_min) * smooth)

    def _project_motion(
        self,
        qdot: np.ndarray,
        q_robot: np.ndarray | None,
        image_jacobian: np.ndarray | None,
    ) -> np.ndarray:
        """Project a 6D joint velocity into the configured End-Effector motion space."""
        space = self.cfg.similarity_space
        if space == "ee_3d" and q_robot is not None:
            return (
                ur5e_translational_jacobian(q_robot, self._tool_offset, fk=self._ur_fk)
                @ qdot
            )
        if space == "image_ee" and image_jacobian is not None and image_jacobian.size > 0:
            return image_jacobian @ qdot
        # Fallback to joint velocity space if requested or if Jacobian inputs are absent.
        return qdot

    def _compute_similarity(
        self,
        qdot_ibvs: np.ndarray,
        qdot_il: np.ndarray,
        q_robot: np.ndarray | None,
        image_jacobian: np.ndarray | None,
    ) -> tuple[float, float | None, float | None]:
        """Compute End-Effector motion similarity in [0, 1]."""
        v_ibvs = self._project_motion(qdot_ibvs, q_robot, image_jacobian)
        v_il = self._project_motion(qdot_il, q_robot, image_jacobian)

        norm_ibvs = float(np.linalg.norm(v_ibvs))
        norm_il = float(np.linalg.norm(v_il))

        # If either source commands negligible EE motion, similarity is zero so IBVS
        # is never damped by an idle IL policy (or vice versa).
        if norm_ibvs < self.cfg.min_ibvs_speed or norm_il < self.cfg.min_il_speed:
            return 0.0, None, None

        cos_sim = float(np.clip(np.dot(v_ibvs, v_il) / (norm_ibvs * norm_il), -1.0, 1.0))
        denom = 1.0 - self.cfg.min_cosine_similarity
        dir_sim = float(np.clip((cos_sim - self.cfg.min_cosine_similarity) / denom, 0.0, 1.0))

        mag_sim = float((2.0 * norm_ibvs * norm_il) / (norm_ibvs * norm_ibvs + norm_il * norm_il))
        beta = self.cfg.magnitude_weight
        combined = float(np.clip(dir_sim * ((1.0 - beta) + beta * mag_sim), 0.0, 1.0))
        return combined, cos_sim, mag_sim

    def blend(
        self,
        *,
        qdot_ibvs: np.ndarray | None,
        qdot_il: np.ndarray | None,
        arrival_sec: float | None,
        target_reached: bool,
        q_robot: np.ndarray | None,
        image_jacobian: np.ndarray | None,
        dt: float,
    ) -> BlendDecision:
        """Compute the IBVS-prioritized blended joint velocity command."""
        zero = np.zeros(DOF, dtype=float)

        # Regime 3: Neither IBVS nor IL has an active motion command -> hold zero.
        if qdot_ibvs is None and qdot_il is None:
            self._weight_lpf.update(0.0, dt)
            return BlendDecision(
                command=zero,
                w_ibvs=0.0,
                w_il=0.0,
                w_ibvs_raw=0.0,
                w_time=0.0,
                motion_similarity=0.0,
                direction_cos=None,
                magnitude_sim=None,
                mode="HOLD_ZERO",
            )

        # Regime 2: No valid IBVS target, IL is fresh -> IL-only (safety-filtered downstream).
        if qdot_ibvs is None and qdot_il is not None:
            w_ibvs = self._weight_lpf.update(0.0, dt)
            # Smoothly fade out any residual IBVS weight toward 0 when exiting ACTIVE.
            w_il = 1.0 - w_ibvs
            return BlendDecision(
                command=w_il * qdot_il,
                w_ibvs=w_ibvs,
                w_il=w_il,
                w_ibvs_raw=0.0,
                w_time=0.0,
                motion_similarity=0.0,
                direction_cos=None,
                magnitude_sim=None,
                mode="IL_ONLY",
            )

        # Regime 1a: Valid IBVS target exists, but IL is unavailable/stale -> pure IBVS.
        assert qdot_ibvs is not None
        w_time = self._compute_time_weight(arrival_sec)
        if qdot_il is None:
            w_ibvs = self._weight_lpf.update(1.0, dt)
            return BlendDecision(
                command=qdot_ibvs.copy(),
                w_ibvs=w_ibvs,
                w_il=0.0,
                w_ibvs_raw=1.0,
                w_time=w_time,
                motion_similarity=0.0,
                direction_cos=None,
                magnitude_sim=None,
                mode="IBVS_ONLY",
            )

        # Regime 1b: Valid IBVS target exists AND IL is fresh -> similarity + arrival blending.
        if target_reached:
            if self.cfg.hold_zero_on_target_reached:
                w_ibvs_raw = 1.0
                sim, cos_sim, mag_sim = 0.0, None, None
            else:
                w_ibvs_raw = 1.0 - self.cfg.il_weight_when_target_reached
                sim, cos_sim, mag_sim = 1.0, None, None
        else:
            sim, cos_sim, mag_sim = self._compute_similarity(
                qdot_ibvs, qdot_il, q_robot, image_jacobian
            )
            # IL contributes only within (1 - w_time) and proportional to EE motion similarity.
            w_il_raw = min(self.cfg.il_max_weight, (1.0 - w_time) * sim)
            w_ibvs_raw = float(np.clip(1.0 - w_il_raw, 0.0, 1.0))

        w_ibvs = self._weight_lpf.update(w_ibvs_raw, dt)
        w_il = 1.0 - w_ibvs
        blended = w_ibvs * qdot_ibvs + w_il * qdot_il
        mode = "IBVS_ONLY" if w_ibvs >= 0.995 else "BLENDED"

        return BlendDecision(
            command=blended,
            w_ibvs=w_ibvs,
            w_il=w_il,
            w_ibvs_raw=w_ibvs_raw,
            w_time=w_time,
            motion_similarity=sim,
            direction_cos=cos_sim,
            magnitude_sim=mag_sim,
            mode=mode,
        )