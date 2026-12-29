"""Shared, episode-aware evaluation metrics for UR5e imitation policies.

Covers all six evaluation metrics across formulations:
  1. Overall joint-angle reconstruction error (all frames)
  2. Hitting-time joint-angle reconstruction error (+/- 2.0 s around hit_time)
  3. Overall EE pose error (position [mm] & orientation [deg] via UR5e FK)
  4. Hitting-time EE pose error (+/- 2.0 s around hit_time)
  5. (Optional, wrench-dreaming) Overall wrench prediction error (force [N] & torque [Nm])
  6. (Optional, wrench-dreaming) Hitting-time wrench prediction error (+/- 0.5 s)
     plus peak magnitude and peak timing differences around hit_time.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .evaluation_conditions import RAW_EPISODE_IDS, condition_for_episode

# Backward-compatible export alias.
condition = condition_for_episode

_FK_SOLVER_CACHE: Any | None = None


def get_ur5e_fk() -> Any:
    """Lazily instantiate and cache the UR5e forward kinematics solver."""
    global _FK_SOLVER_CACHE
    if _FK_SOLVER_CACHE is None:
        try:
            from act_pkg.robot.ur5e_fk import URCustom
        except ModuleNotFoundError:
            from act_pkg.ur5e_fk import URCustom  # Fallback if module sits at package root.
        _FK_SOLVER_CACHE = URCustom()
    return _FK_SOLVER_CACHE


def hit_events(path: Path) -> dict[int, tuple[float, int]]:
    """Load hitting timestamps and frame indices for episodes 101..124."""
    events: dict[int, tuple[float, int]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            episode_id = int(row["idx_episode"])
            if episode_id in events:
                raise ValueError(f"Duplicate hit event for episode {episode_id}")
            events[episode_id] = (float(row["hit_time"]), int(row["hit_frame_index"]))

    missing = set(RAW_EPISODE_IDS) - set(events)
    if missing:
        raise ValueError(f"Missing hit events for episodes: {sorted(missing)}")
    return events


def quantiles(values: np.ndarray) -> dict[str, float | int]:
    """Compute boxplot quartiles (Q1, median/Q2, Q3, max/Q4) and summary moments."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Cannot compute quantiles on empty or non-finite sample array")
    return {
        "count": int(arr.size),
        "minimum": float(arr.min()),
        "q1": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),          # Q2
        "q3": float(np.quantile(arr, 0.75)),
        "maximum": float(arr.max()),              # Q4
        "mean": float(arr.mean()),
        "rmse": float(np.sqrt(np.mean(arr * arr))),
    }


def integrate_velocity(
    q0: np.ndarray,
    velocity: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Reconstruct joint trajectory q(t) via trapezoidal integration of qdot(t)."""
    velocity = np.asarray(velocity, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    dt = np.diff(times)
    if velocity.shape != (len(times), 6) or not np.all(dt > 0.0):
        raise ValueError(
            f"Invalid integration inputs: velocity={velocity.shape}, times={times.shape}"
        )
    q_recon = np.empty_like(velocity)
    q_recon[0] = q0
    q_recon[1:] = q0 + np.cumsum(0.5 * (velocity[:-1] + velocity[1:]) * dt[:, None], axis=0)
    return q_recon


def compute_ee_poses(q_trajectory: np.ndarray) -> np.ndarray:
    """Run UR5e forward kinematics across a trajectory of shape ``(T, 6)`` -> ``(T, 7)``."""
    fk = get_ur5e_fk()
    return np.stack([fk.compute_pose7(q) for q in q_trajectory], axis=0)


def pose_errors_from_poses(
    pose_gt: np.ndarray,
    pose_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute EE Euclidean position error [mm] and geodesic orientation error [deg]."""
    pos_error_mm = 1000.0 * np.linalg.norm(pose_pred[:, :3] - pose_gt[:, :3], axis=1)

    quat_gt = pose_gt[:, 3:]
    quat_pred = pose_pred[:, 3:]
    quat_gt = quat_gt / np.linalg.norm(quat_gt, axis=1, keepdims=True)
    quat_pred = quat_pred / np.linalg.norm(quat_pred, axis=1, keepdims=True)

    # |dot(q_a, q_b)| handles quaternion double-cover (q and -q represent the same rotation)
    # and is invariant to scalar-first vs. scalar-last conventions.
    cos_half = np.clip(np.abs(np.sum(quat_gt * quat_pred, axis=1)), 0.0, 1.0)
    orient_error_deg = np.degrees(2.0 * np.arccos(cos_half))
    return pos_error_mm, orient_error_deg


def pose_errors(q_gt: np.ndarray, q_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute EE position [mm] and orientation [deg] errors directly from joint angles."""
    return pose_errors_from_poses(compute_ee_poses(q_gt), compute_ee_poses(q_pred))


def compute_episode_metrics(
    times: np.ndarray,
    q_gt: np.ndarray,
    velocity_pred: np.ndarray,
    hit_time: float,
    velocity_target: np.ndarray | None = None,
    *,
    hitting_window_sec: float = 2.0,
    return_trajectories: bool = False,
) -> tuple[dict[str, dict[str, dict[str, float | int]]], dict[str, np.ndarray]] | tuple[
    dict[str, dict[str, dict[str, float | int]]],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Compute overall and +/-hitting_window_sec kinematic reconstruction metrics."""
    q_pred = integrate_velocity(q_gt[0], velocity_pred, times)
    pose_gt = compute_ee_poses(q_gt)
    pose_pred = compute_ee_poses(q_pred)
    pos_error_mm, orient_error_deg = pose_errors_from_poses(pose_gt, pose_pred)

    joint_abs_error = np.abs(q_pred - q_gt)
    series: dict[str, np.ndarray] = {
        "joint_angle_mae_rad": joint_abs_error.mean(axis=1),
        "ee_position_mm": pos_error_mm,
        "ee_orientation_deg": orient_error_deg,
    }
    for j in range(6):
        series[f"joint_{j}_abs_error_rad"] = joint_abs_error[:, j]

    if velocity_target is not None:
        series["joint_velocity_mae_rad_s"] = np.mean(
            np.abs(velocity_pred - velocity_target), axis=1
        )

    windows = {
        "overall": np.ones(len(times), dtype=bool),
        "hitting_pm2s": np.abs(times - hit_time) <= hitting_window_sec,
    }
    if not windows["hitting_pm2s"].any():
        raise ValueError(
            f"Hitting window (+/-{hitting_window_sec}s around {hit_time:.3f}s) contains no samples"
        )

    summaries = {
        window_name: {
            metric_name: quantiles(values[mask])
            for metric_name, values in series.items()
        }
        for window_name, mask in windows.items()
    }

    if return_trajectories:
        trajectories = {
            "q_gt": q_gt,
            "q_pred": q_pred,
            "pose_gt": pose_gt,
            "pose_pred": pose_pred,
        }
        return summaries, series, trajectories
    return summaries, series


def compute_wrench_metrics(
    times: np.ndarray,
    wrench_gt: np.ndarray,
    wrench_pred: np.ndarray,
    hit_time: float,
    *,
    hitting_window_sec: float = 0.5,
) -> tuple[dict[str, dict[str, dict[str, float | int]]], dict[str, np.ndarray], dict[str, float]]:
    """Compute Metrics 5 & 6 for wrench-dreaming policies (force [N], torque [Nm], peaks).

    Returns:
      - ``summaries``   : quartile summaries over ``overall`` and ``hitting_pm0p5s``
      - ``series``      : per-frame force/torque error time series
      - ``peak_stats``  : scalar peak force/torque magnitude and timing differences at impact
    """
    wrench_gt = np.asarray(wrench_gt, dtype=np.float64)
    wrench_pred = np.asarray(wrench_pred, dtype=np.float64)
    if wrench_gt.shape != (len(times), 6) or wrench_pred.shape != wrench_gt.shape:
        raise ValueError(
            f"Wrench arrays must have shape ({len(times)}, 6); "
            f"got gt={wrench_gt.shape}, pred={wrench_pred.shape}"
        )

    force_err_norm = np.linalg.norm(wrench_pred[:, :3] - wrench_gt[:, :3], axis=1)
    torque_err_norm = np.linalg.norm(wrench_pred[:, 3:] - wrench_gt[:, 3:], axis=1)
    force_mae = np.mean(np.abs(wrench_pred[:, :3] - wrench_gt[:, :3]), axis=1)
    torque_mae = np.mean(np.abs(wrench_pred[:, 3:] - wrench_gt[:, 3:]), axis=1)

    series: dict[str, np.ndarray] = {
        "wrench_force_l2_error_N": force_err_norm,
        "wrench_torque_l2_error_Nm": torque_err_norm,
        "wrench_force_mae_N": force_mae,
        "wrench_torque_mae_Nm": torque_mae,
    }

    windows = {
        "overall": np.ones(len(times), dtype=bool),
        "hitting_pm0p5s": np.abs(times - hit_time) <= hitting_window_sec,
    }
    if not windows["hitting_pm0p5s"].any():
        raise ValueError(
            f"Wrench hitting window (+/-{hitting_window_sec}s around {hit_time:.3f}s) is empty"
        )

    summaries = {
        window_name: {
            metric_name: quantiles(values[mask])
            for metric_name, values in series.items()
        }
        for window_name, mask in windows.items()
    }

    # Impact peak comparison inside +/- hitting_window_sec around hit_time.
    hit_mask = windows["hitting_pm0p5s"]
    t_win = times[hit_mask]
    gt_force_mag = np.linalg.norm(wrench_gt[hit_mask, :3], axis=1)
    pred_force_mag = np.linalg.norm(wrench_pred[hit_mask, :3], axis=1)
    gt_torque_mag = np.linalg.norm(wrench_gt[hit_mask, 3:], axis=1)
    pred_torque_mag = np.linalg.norm(wrench_pred[hit_mask, 3:], axis=1)

    gt_f_idx = int(np.argmax(gt_force_mag))
    pred_f_idx = int(np.argmax(pred_force_mag))
    gt_t_idx = int(np.argmax(gt_torque_mag))
    pred_t_idx = int(np.argmax(pred_torque_mag))

    peak_stats = {
        "force_peak_gt_N": float(gt_force_mag[gt_f_idx]),
        "force_peak_pred_N": float(pred_force_mag[pred_f_idx]),
        "force_peak_abs_diff_N": float(abs(pred_force_mag[pred_f_idx] - gt_force_mag[gt_f_idx])),
        "force_peak_signed_diff_N": float(pred_force_mag[pred_f_idx] - gt_force_mag[gt_f_idx]),
        "force_peak_time_diff_sec": float(t_win[pred_f_idx] - hit_time),
        "force_peak_gt_time_offset_sec": float(t_win[gt_f_idx] - hit_time),
        "torque_peak_gt_Nm": float(gt_torque_mag[gt_t_idx]),
        "torque_peak_pred_Nm": float(pred_torque_mag[pred_t_idx]),
        "torque_peak_abs_diff_Nm": float(abs(pred_torque_mag[pred_t_idx] - gt_torque_mag[gt_t_idx])),
        "torque_peak_signed_diff_Nm": float(pred_torque_mag[pred_t_idx] - gt_torque_mag[gt_t_idx]),
        "torque_peak_time_diff_sec": float(t_win[pred_t_idx] - hit_time),
    }
    return summaries, series, peak_stats


def read_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read timestamps, frame indices, and q_robot from a raw episode directory."""
    with (path / "data.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    times = np.asarray([float(row["time"]) for row in rows], dtype=np.float64)
    frames = np.asarray([int(row["frame_index"]) for row in rows], dtype=np.int64)
    joints = np.asarray(
        [[float(row[f"q_robot_{j}"]) for j in range(6)] for row in rows],
        dtype=np.float64,
    )
    if len(times) < 3 or not np.all(np.diff(times) > 0.0) or not np.all(np.isfinite(joints)):
        raise ValueError(f"Invalid raw episode data: {path}")
    return times, frames, joints