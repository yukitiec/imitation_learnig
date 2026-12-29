"""Frame-level error distribution statistics and UR5e forward-kinematics metrics.

Design notes:
  - ``q4_max`` explicitly denotes the distribution maximum (not a quartile).
  - Never mix force [N] and torque [Nm] inside the same distribution.
  - End-effector orientation errors use the exact SO(3) geodesic angle formula;
    unwrapped ZYX Euler angles are computed solely for human-readable episode plots.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

_EXPECTED_NUM_JOINTS = 6
_FK_CALLABLE_NAMES = ("forward_kinematics", "fk", "ur5e_fk")


@dataclass(frozen=True)
class FKTrajectoryResult:
    """Full EE pose trajectories and per-frame geodesic pose errors."""

    pred_pos_mm: np.ndarray     # (N, 3) predicted TCP position [mm]
    truth_pos_mm: np.ndarray    # (N, 3) reference TCP position [mm]
    pred_rpy_deg: np.ndarray    # (N, 3) unwrapped predicted Roll/Pitch/Yaw [deg]
    truth_rpy_deg: np.ndarray   # (N, 3) unwrapped reference Roll/Pitch/Yaw [deg]
    pos_error_mm: np.ndarray    # (N,)   L2 TCP position error [mm]
    ori_error_deg: np.ndarray   # (N,)   SO(3) geodesic orientation error [deg]


def stats(values: ArrayLike) -> dict[str, int | float]:
    """Compute Q1, median (Q2), Q3, Q4 (max), mean, and RMSE over finite samples."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Cannot summarize empty or non-finite distribution")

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


def _import_ur5e_fk_module():
    """Import the calibrated UR5e FK module from ``act_pkg``."""
    try:
        from act_pkg.robot import ur5e_fk
        return ur5e_fk
    except ImportError:
        from act_pkg import ur5e_fk  # type: ignore[no-redef]
        return ur5e_fk


def _resolve_ur5e_fk() -> Callable[[np.ndarray], np.ndarray]:
    """Return a callable mapping 6 UR5e joint angles [rad] to a 4x4 transform."""
    ur5e_fk = _import_ur5e_fk_module()

    ur_custom_cls = getattr(ur5e_fk, "URCustom", None)
    if isinstance(ur_custom_cls, type):
        robot = ur_custom_cls()

        def _fk_from_ur_custom(joints: np.ndarray) -> np.ndarray:
            q = np.asarray(joints, dtype=np.float64).reshape(-1)
            if q.size != _EXPECTED_NUM_JOINTS:
                raise ValueError(
                    f"URCustom expects {_EXPECTED_NUM_JOINTS} joint angles, got {q.size}"
                )
            robot.cal_pose6(q)
            return np.asarray(robot.T06, dtype=np.float64).copy()

        return _fk_from_ur_custom

    for name in _FK_CALLABLE_NAMES:
        fn = getattr(ur5e_fk, name, None)
        if callable(fn):
            return lambda joints, _fn=fn: np.asarray(_fn(joints), dtype=np.float64)

    raise RuntimeError(
        "No recognized FK interface in act_pkg.robot.ur5e_fk "
        f"(expected class URCustom or callable in {_FK_CALLABLE_NAMES})"
    )


def _as_joint_trajectory(data: ArrayLike, name: str) -> np.ndarray:
    """Validate and reshape joint angles to float64 ``(N, 6)``."""
    arr = np.asarray(data, dtype=np.float64)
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


def _rotation_to_zyx_euler_rad(rot: np.ndarray) -> np.ndarray:
    """Extract intrinsic ZYX (roll, pitch, yaw) Euler angles [rad] for plotting."""
    sin_pitch = float(np.clip(-rot[2, 0], -1.0, 1.0))
    pitch = float(np.arcsin(sin_pitch))
    roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def _pose_errors(t_pred: np.ndarray, t_truth: np.ndarray) -> tuple[float, float]:
    """Compute Euclidean TCP position error [mm] and SO(3) geodesic angle error [deg]."""
    pos_err_mm = float(np.linalg.norm(t_pred[:3, 3] - t_truth[:3, 3]) * 1000.0)
    rel_rot = t_pred[:3, :3].T @ t_truth[:3, :3]
    cos_angle = float(np.clip((np.trace(rel_rot) - 1.0) / 2.0, -1.0, 1.0))
    ori_err_deg = float(np.degrees(np.arccos(cos_angle)))
    return pos_err_mm, ori_err_deg


def fk_trajectories(pred: ArrayLike, truth: ArrayLike) -> FKTrajectoryResult:
    """Run UR5e FK once to obtain full EE pose trajectories and per-frame pose errors."""
    pred_q = _as_joint_trajectory(pred, "pred")
    truth_q = _as_joint_trajectory(truth, "truth")
    if pred_q.shape != truth_q.shape:
        raise ValueError(
            f"pred and truth shape mismatch: {pred_q.shape} vs {truth_q.shape}"
        )

    fk_fn = _resolve_ur5e_fk()
    n_frames = pred_q.shape[0]

    pred_pos_mm = np.empty((n_frames, 3), dtype=np.float64)
    truth_pos_mm = np.empty((n_frames, 3), dtype=np.float64)
    pred_rpy_rad = np.empty((n_frames, 3), dtype=np.float64)
    truth_rpy_rad = np.empty((n_frames, 3), dtype=np.float64)
    pos_errors = np.empty(n_frames, dtype=np.float64)
    ori_errors = np.empty(n_frames, dtype=np.float64)

    for idx in range(n_frames):
        t_pred = fk_fn(pred_q[idx])
        t_truth = fk_fn(truth_q[idx])
        _validate_transform(t_pred, "pred")
        _validate_transform(t_truth, "truth")

        pred_pos_mm[idx] = t_pred[:3, 3] * 1000.0
        truth_pos_mm[idx] = t_truth[:3, 3] * 1000.0
        pred_rpy_rad[idx] = _rotation_to_zyx_euler_rad(t_pred[:3, :3])
        truth_rpy_rad[idx] = _rotation_to_zyx_euler_rad(t_truth[:3, :3])
        pos_errors[idx], ori_errors[idx] = _pose_errors(t_pred, t_truth)

    # Unwrap Euler angles continuously along time and align initial branch to truth.
    truth_rpy_unwrapped = np.unwrap(truth_rpy_rad, axis=0)
    pred_rpy_unwrapped = np.unwrap(pred_rpy_rad, axis=0)
    initial_branch_shift = (
        2.0 * np.pi * np.round((truth_rpy_unwrapped[0] - pred_rpy_unwrapped[0]) / (2.0 * np.pi))
    )
    pred_rpy_unwrapped += initial_branch_shift

    return FKTrajectoryResult(
        pred_pos_mm=pred_pos_mm,
        truth_pos_mm=truth_pos_mm,
        pred_rpy_deg=np.degrees(pred_rpy_unwrapped),
        truth_rpy_deg=np.degrees(truth_rpy_unwrapped),
        pos_error_mm=pos_errors,
        ori_error_deg=ori_errors,
    )


def fk_errors(pred: ArrayLike, truth: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame EE position [mm] and geodesic orientation [deg] errors."""
    result = fk_trajectories(pred, truth)
    return result.pos_error_mm, result.ori_error_deg