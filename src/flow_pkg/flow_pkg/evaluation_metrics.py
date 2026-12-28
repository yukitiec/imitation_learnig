"""Frame-level error distributions and UR5e forward kinematics metrics.

Never mix force (N) and torque (Nm) in the same distribution.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

_EXPECTED_NUM_JOINTS = 6
_FK_CALLABLE_NAMES = ("forward_kinematics", "fk", "ur5e_fk")


def stats(values: ArrayLike) -> dict[str, int | float]:
    """Compute summary distribution statistics over a 1D or N-D numeric sample."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Empty or non-finite distribution")

    q1, median, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "count": int(arr.size),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "q4_max": float(arr.max()),
        "mean": float(arr.mean()),
        "rmse": float(np.sqrt(np.mean(arr * arr))),
    }


def _resolve_ur5e_fk() -> Callable[[np.ndarray], np.ndarray]:
    """Return a callable mapping 6 UR5e joint angles (rad) to a 4x4 transform.

    Prefers the calibrated ``URCustom`` class in ``act_pkg.robot.ur5e_fk`` and
    falls back to a recognized module-level FK function if present.
    """
    from act_pkg.robot import ur5e_fk

    ur_custom_cls = getattr(ur5e_fk, "URCustom", None)
    if isinstance(ur_custom_cls, type):
        robot = ur_custom_cls()

        def _fk_from_ur_custom(joints: np.ndarray) -> np.ndarray:
            q = np.asarray(joints, dtype=float).reshape(-1)
            if q.size != _EXPECTED_NUM_JOINTS:
                raise ValueError(
                    f"URCustom expects {_EXPECTED_NUM_JOINTS} joint angles, got {q.size}"
                )
            robot.cal_pose6(q)
            return np.asarray(robot.T06, dtype=float).copy()

        return _fk_from_ur_custom

    for name in _FK_CALLABLE_NAMES:
        fn = getattr(ur5e_fk, name, None)
        if callable(fn):
            return lambda joints, _fn=fn: np.asarray(_fn(joints), dtype=float)

    raise RuntimeError(
        "No recognized FK interface in act_pkg.robot.ur5e_fk "
        "(expected class URCustom or callable in "
        f"{_FK_CALLABLE_NAMES})"
    )


def _as_joint_trajectory(data: ArrayLike, name: str) -> np.ndarray:
    """Validate and normalize joint angles to shape (N, 6)."""
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != _EXPECTED_NUM_JOINTS:
        raise ValueError(
            f"{name} must have shape (N, {_EXPECTED_NUM_JOINTS}) or "
            f"({_EXPECTED_NUM_JOINTS},), got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite joint values")
    return arr


def _validate_transform(transform: np.ndarray, label: str) -> None:
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(
            f"UR5e FK must return a finite 4x4 homogeneous matrix for {label}, "
            f"got shape {transform.shape}"
        )


def _pose_errors(t_pred: np.ndarray, t_truth: np.ndarray) -> tuple[float, float]:
    """Compute position error (mm) and geodesic orientation error (deg)."""
    pos_err_mm = float(np.linalg.norm(t_pred[:3, 3] - t_truth[:3, 3]) * 1000.0)
    rel_rot = t_pred[:3, :3].T @ t_truth[:3, :3]
    cos_angle = float(np.clip((np.trace(rel_rot) - 1.0) / 2.0, -1.0, 1.0))
    ori_err_deg = float(np.degrees(np.arccos(cos_angle)))
    return pos_err_mm, ori_err_deg


def fk_errors(pred: ArrayLike, truth: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame end-effector position (mm) and orientation (deg) errors.

    Uses the calibrated UR5e FK implementation in ``act_pkg.robot.ur5e_fk``.
    A missing or incompatible FK interface raises a hard error rather than
    silently returning zeros.
    """
    pred_q = _as_joint_trajectory(pred, "pred")
    truth_q = _as_joint_trajectory(truth, "truth")
    if pred_q.shape != truth_q.shape:
        raise ValueError(
            f"pred and truth shape mismatch: {pred_q.shape} vs {truth_q.shape}"
        )

    fk_fn = _resolve_ur5e_fk()
    n_frames = pred_q.shape[0]
    pos_errors = np.empty(n_frames, dtype=float)
    ori_errors = np.empty(n_frames, dtype=float)

    for idx in range(n_frames):
        t_pred = fk_fn(pred_q[idx])
        t_truth = fk_fn(truth_q[idx])
        _validate_transform(t_pred, "pred")
        _validate_transform(t_truth, "truth")
        pos_errors[idx], ori_errors[idx] = _pose_errors(t_pred, t_truth)

    return pos_errors, ori_errors