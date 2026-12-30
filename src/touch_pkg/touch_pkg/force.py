"""6-axis force/torque (wrench) preprocessing and 12-D state assembly.

Preprocessing order (must match deployment identically):
  1. Subtract per-episode zero-load bias (mean of first ``calibration_samples``).
  2. Clip forces ``[fx, fy, fz]`` to ``±clip_force_newton`` (N) and
     torques ``[tx, ty, tz]`` to ``±clip_torque_newton_meter`` (N*m).
  3. Apply optional causal EMA low-pass filter when ``low_pass_alpha < 1.0``.

Output stays in calibrated physical units (N, N*m); LeRobot ACT owns
per-dimension ``MEAN_STD`` normalization during training and inference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

WRENCH_DIM = 6
PROPRIO_DIM = 6


@dataclass(frozen=True)
class ForceTorqueSpec:
    """Numerical parameters for 6-axis tool-frame wrench preprocessing."""

    calibration_samples: int = 10
    low_pass_alpha: float = 0.2
    clip_force_newton: float = 200.0
    clip_torque_newton_meter: float = 20.0

    def __post_init__(self) -> None:
        if isinstance(self.calibration_samples, bool) or self.calibration_samples < 1:
            raise ValueError(
                f"calibration_samples must be a positive int, got {self.calibration_samples!r}"
            )
        if not math.isfinite(self.low_pass_alpha) or not (0.0 < self.low_pass_alpha <= 1.0):
            raise ValueError(
                f"low_pass_alpha must be finite in (0, 1], got {self.low_pass_alpha!r}"
            )
        if not math.isfinite(self.clip_force_newton) or self.clip_force_newton <= 0.0:
            raise ValueError(
                f"clip_force_newton must be finite and positive, got {self.clip_force_newton!r}"
            )
        if (
            not math.isfinite(self.clip_torque_newton_meter)
            or self.clip_torque_newton_meter <= 0.0
        ):
            raise ValueError(
                "clip_torque_newton_meter must be finite and positive, "
                f"got {self.clip_torque_newton_meter!r}"
            )


def process_ft(
    raw: Any,
    spec: ForceTorqueSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Bias-calibrate, clip, and optionally EMA-filter raw ``[T, 6]`` wrench data.

    Args:
        raw: Array-like of shape ``(T, 6)`` ordered ``[fx, fy, fz, tx, ty, tz]``.
        spec: Validated ``ForceTorqueSpec``.

    Returns:
        Tuple ``(calibrated_ft, bias)`` in ``float32`` with shapes ``(T, 6)`` and ``(6,)``.
    """
    wrench = np.asarray(raw, dtype=np.float32)
    if (
        wrench.ndim != 2
        or wrench.shape[1] != WRENCH_DIM
        or len(wrench) < spec.calibration_samples
        or not np.isfinite(wrench).all()
    ):
        raise ValueError(
            f"ft must be finite [T, {WRENCH_DIM}] with T >= {spec.calibration_samples}, "
            f"got shape {wrench.shape}"
        )

    # 1. Estimate stationary unloaded sensor offset from the initial frames.
    bias = wrench[: spec.calibration_samples].mean(axis=0, dtype=np.float64).astype(np.float32)
    calibrated = wrench - bias

    # 2. Symmetric physical safety bounds for force (N) and torque (N*m).
    calibrated[:, :3] = np.clip(
        calibrated[:, :3], -spec.clip_force_newton, spec.clip_force_newton
    )
    calibrated[:, 3:] = np.clip(
        calibrated[:, 3:], -spec.clip_torque_newton_meter, spec.clip_torque_newton_meter
    )

    # 3. Optional causal exponential moving average:
    #    F_t^filtered = alpha * F_t + (1 - alpha) * F_{t-1}^filtered
    if spec.low_pass_alpha < 1.0:
        alpha = float(spec.low_pass_alpha)
        decay = 1.0 - alpha
        filtered = calibrated.copy()
        for step in range(1, len(calibrated)):
            filtered[step] = alpha * calibrated[step] + decay * filtered[step - 1]
        calibrated = filtered

    return calibrated.astype(np.float32), bias


def concatenate_state(q: Any, ft: Any) -> np.ndarray:
    """Concatenate proprioception ``q_robot [T, D]`` and calibrated wrench ``[T, 6]``."""
    q_arr = np.asarray(q, dtype=np.float32)
    ft_arr = np.asarray(ft, dtype=np.float32)
    if q_arr.ndim != 2 or ft_arr.shape != (len(q_arr), WRENCH_DIM):
        raise ValueError(
            f"Invalid state dimensions: q={q_arr.shape}, ft={ft_arr.shape} "
            f"(expected 2-D q and [T, {WRENCH_DIM}] ft)"
        )
    if not np.isfinite(q_arr).all() or not np.isfinite(ft_arr).all():
        raise ValueError("State inputs q and ft must be finite")
    return np.concatenate((q_arr, ft_arr), axis=-1).astype(np.float32)