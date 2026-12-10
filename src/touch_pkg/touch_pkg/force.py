from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForceTorqueSpec:
    calibration_samples: int = 10
    low_pass_alpha: float = 0.2
    clip_force_newton: float = 200.0
    clip_torque_newton_meter: float = 20.0


def process_ft(raw, spec):
    x = np.asarray(raw, np.float32)
    if (
        x.ndim != 2
        or x.shape[1] != 6
        or len(x) < spec.calibration_samples
        or not np.isfinite(x).all()
    ):
        raise ValueError("ft must be finite [T,6]")
    bias = x[: spec.calibration_samples].mean(0).astype(np.float32)
    x = x - bias
    x[:, :3] = np.clip(
        x[:, :3], -spec.clip_force_newton, spec.clip_force_newton
    )
    x[:, 3:] = np.clip(
        x[:, 3:], -spec.clip_torque_newton_meter, spec.clip_torque_newton_meter
    )
    if spec.low_pass_alpha < 1:
        y = x.copy()
        for i in range(1, len(x)):
            y[i] = (
                spec.low_pass_alpha * x[i]
                + (1 - spec.low_pass_alpha) * y[i - 1]
            )
        x = y
    return x.astype(np.float32), bias


def concatenate_state(q, ft):
    q = np.asarray(q, np.float32)
    ft = np.asarray(ft, np.float32)
    if q.ndim != 2 or ft.shape != (len(q), 6):
        raise ValueError("invalid state dimensions")
    return np.concatenate((q, ft), -1).astype(np.float32)
