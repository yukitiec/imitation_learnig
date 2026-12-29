"""Two-protocol offline evaluation for Diffusion Policy (Baseline, Force, Force-Dreaming).

Protocols (open-loop recorded-state replay):
  - ``teacher_forced``: Re-sample from the true observation window O_t at every frame.
  - ``chunked_replay``: Re-sample every ``execution_steps`` frames from O_t and execute
    the predicted action chunk open-loop for ``execution_steps`` frames.

Deterministic multi-seed DDIM evaluation:
  - Evaluates K fixed noise seeds per replanning point (default K=5: [0, 1, 2, 3, 4]).
  - Reports mean-prediction action error, mean-of-K sample error, best-of-K action
    error, prediction std, pairwise sample distance, and per-seed rollout statistics.
  - Computes Metrics 1-4 (overall & hit +/-2.0 s joint-angle and UR5e FK EE pose errors
    via ``act_pkg.robot.ur5e_fk.URCustom``) across holistic, 3 conditions, and 12
    subsettings, matching ``act_pkg``/``touch_pkg`` schemas for ``evaluation_compare``.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import load_yaml, write_json
from .evaluation_figures import (
    plot_diffusion_diversity_boxplots,
    plot_episode_ee_pose_reconstruction,
    plot_episode_joint_reconstruction,
    plot_metric_boxplots,
)
from .evaluation_policy_adapter import (
    OfflineDiffusionPolicyAdapter,
    resolve_pretrained_model,
)
from .evaluation_streaming import (
    CSVWriter,
    compute_sample_diversity,
    summarize_quantiles,
)

HIT_WINDOW_SEC = 2.0
VALID_PROTOCOLS: tuple[str, ...] = ("teacher_forced", "chunked_replay")
DEFAULT_NOISE_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

TRACKED_METRICS: tuple[str, ...] = (
    "joint_angle_error_rad",
    "joint_angle_error_abs_mean_rad",
    "ee_position_error_m",
    "ee_orientation_error_rad",
    "ee_orientation_error_deg",
    "action_velocity_error_rad_s",
    "joint_acceleration_error_rad_s2",
    "sample_mean_action_error_rad_s",
    "best_of_k_action_error_rad_s",
    "prediction_std_l2_rad_s",
    "pairwise_sample_distance_rad_s",
)


# ---------------------------------------------------------------------------
# Metadata & raw episode loading
# ---------------------------------------------------------------------------


def episode_condition(raw_episode_id: int) -> str:
    """Map raw evaluation episode IDs (101..124) to the 3 evaluation conditions."""
    if 101 <= raw_episode_id <= 108:
        return "seen_dark"
    if 109 <= raw_episode_id <= 116:
        return "unseen_normal"
    if 117 <= raw_episode_id <= 124:
        return "unseen_dark"
    raise ValueError(f"Episode ID {raw_episode_id} outside expected 101..124 range")


def expand_episode_ids(ranges: list[list[int]]) -> list[int]:
    """Expand inclusive ``[[start, end], ...]`` episode ranges into flat ID list."""
    ids: list[int] = []
    for start, end in ranges:
        start_id, end_id = int(start), int(end)
        if end_id < start_id:
            raise ValueError(f"Invalid episode range: [{start_id}, {end_id}]")
        ids.extend(range(start_id, end_id + 1))
    return ids


def load_episode_column_map(
    csv_path: Path,
    episode_candidates: tuple[str, ...],
    value_candidates: tuple[str, ...],
    *,
    as_int: bool,
) -> dict[int, Any]:
    """Read a unique ``episode_id -> value`` lookup table from a metadata CSV."""
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty metadata CSV: {csv_path}")

    header = rows[0]
    ep_col = next((col for col in episode_candidates if col in header), None)
    val_col = next((col for col in value_candidates if col in header), None)
    if ep_col is None or val_col is None:
        raise ValueError(
            f"Missing required columns in {csv_path}; found {list(header.keys())}"
        )

    mapping: dict[int, Any] = {}
    for row in rows:
        ep_id = int(row[ep_col])
        if ep_id in mapping:
            raise ValueError(f"Duplicate episode {ep_id} in {csv_path}")
        raw_val = row[val_col].strip()
        mapping[ep_id] = int(raw_val) if as_int else raw_val.lower()
    return mapping


def load_raw_episode(raw_root: Path, episode_id: int) -> dict[str, np.ndarray]:
    """Load timestamps, frame indices, ``q_robot``, and optional ``q_gello`` from CSV."""
    csv_path = raw_root / f"episode_{episode_id:06d}" / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing raw episode CSV: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 2:
        raise ValueError(f"Insufficient frames in {csv_path}")

    header = rows[0]
    if "time" in header:
        time_col = "time"
    elif "elapsed_time" in header:
        time_col = "elapsed_time"
    else:
        raise ValueError(
            f"Neither 'time' nor 'elapsed_time' column found in {csv_path}"
        )

    robot_cols = next(
        (
            cols
            for cols in (
                [f"q_robot_{j}" for j in range(6)],
                [f"q{j}" for j in range(6)],
            )
            if all(col in header for col in cols)
        ),
        None,
    )
    if robot_cols is None:
        raise ValueError(f"Joint columns q_robot_0..5 absent from {csv_path}")

    times = np.asarray([float(row[time_col]) for row in rows], dtype=np.float64)
    q_robot = np.asarray(
        [[float(row[col]) for col in robot_cols] for row in rows], dtype=np.float64
    )
    if (
        not np.isfinite(times).all()
        or not np.isfinite(q_robot).all()
        or not np.all(np.diff(times) > 0.0)
    ):
        raise ValueError(f"Invalid timestamps or joint angles in {csv_path}")

    episode_data: dict[str, np.ndarray] = {"times": times, "q_robot": q_robot}
    if "frame_index" in header:
        episode_data["frame_index"] = np.asarray(
            [int(row["frame_index"]) for row in rows], dtype=np.int64
        )
    else:
        episode_data["frame_index"] = np.arange(len(rows), dtype=np.int64)

    gello_cols = [f"q_gello_{j}" for j in range(6)]
    if all(col in header for col in gello_cols):
        q_gello = np.asarray(
            [[float(row[col]) for col in gello_cols] for row in rows],
            dtype=np.float64,
        )
        if np.isfinite(q_gello).all():
            episode_data["q_gello"] = q_gello
    return episode_data


def resolve_hit_time(
    times: np.ndarray,
    frame_indices: np.ndarray,
    hit_frame: int,
    episode_id: int,
) -> float:
    """Resolve the timestamp [s] matching ``hit_frame`` (by frame ID, then index)."""
    matches = np.where(frame_indices == hit_frame)[0]
    if len(matches) > 0:
        return float(times[int(matches[0])])
    if 0 <= hit_frame < len(times):
        return float(times[hit_frame])
    raise ValueError(f"Hit frame {hit_frame} not found in episode {episode_id}")


# ---------------------------------------------------------------------------
# Kinematics, filtering & trajectory reconstruction
# ---------------------------------------------------------------------------


def _lowpass_velocity(
    times: np.ndarray,
    velocities: np.ndarray,
    cutoff_hz: float,
) -> np.ndarray:
    """Apply zero-phase Butterworth lowpass (or causal RC fallback) to 6D velocity."""
    if cutoff_hz <= 0.0 or len(times) < 4:
        return velocities.copy()

    dt = float(np.median(np.diff(times)))
    sample_rate_hz = 1.0 / max(dt, 1e-6)
    nyquist_hz = 0.5 * sample_rate_hz
    if cutoff_hz >= nyquist_hz:
        return velocities.copy()

    try:
        from scipy.signal import butter, filtfilt

        b, a = butter(2, cutoff_hz / nyquist_hz, btype="low")
        padlen = min(len(times) - 1, 3 * max(len(a), len(b)))
        return filtfilt(b, a, velocities, axis=0, padlen=padlen)
    except Exception:
        rc = 1.0 / (2.0 * np.pi * cutoff_hz)
        filtered = np.empty_like(velocities)
        filtered[0] = velocities[0]
        for idx in range(1, len(times)):
            step_dt = float(times[idx] - times[idx - 1])
            alpha = step_dt / (rc + step_dt)
            filtered[idx] = filtered[idx - 1] + alpha * (
                velocities[idx] - filtered[idx - 1]
            )
        return filtered


def integrate_joint_velocities(
    times: np.ndarray,
    initial_q: np.ndarray,
    velocities: np.ndarray,
) -> np.ndarray:
    """Trapezoidal integration of 6D joint velocities starting from ``initial_q``."""
    reconstructed = np.empty_like(velocities, dtype=np.float64)
    reconstructed[0] = initial_q
    dt = np.diff(times)[:, None]
    reconstructed[1:] = initial_q + np.cumsum(
        0.5 * (velocities[1:] + velocities[:-1]) * dt, axis=0
    )
    return reconstructed


def compute_ur5e_ee_poses(
    q_trajectory: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute UR5e EE positions ``(T, 3)`` [m] and rotations ``(T, 3, 3)``.

    Uses ``act_pkg.robot.ur5e_fk.URCustom`` so evaluation shares the exact calibrated
    ``_T_world_to_base`` transform and UR5e DH parameters used by ``act_pkg``.
    """
    from act_pkg.robot.ur5e_fk import URCustom

    joints = np.asarray(q_trajectory, dtype=np.float64)
    if joints.ndim != 2 or joints.shape[1] != 6 or joints.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty joint trajectory with shape (T, 6), got {joints.shape}"
        )
    if not np.isfinite(joints).all():
        raise ValueError("Joint trajectory contains NaN or Inf values before UR5e FK")

    robot = URCustom()
    positions = np.empty((joints.shape[0], 3), dtype=np.float64)
    rotations = np.empty((joints.shape[0], 3, 3), dtype=np.float64)

    # cal_pose6(bool_mat=True) recomputes T01..T56 and updates T06 directly,
    # skipping intermediate pose1..pose5 rotation-vector conversions.
    for idx in range(joints.shape[0]):
        robot.cal_pose6(joints[idx], bool_mat=True)
        positions[idx] = robot.T06[:3, 3]
        rotations[idx] = robot.T06[:3, :3]

    return positions, rotations


def geodesic_orientation_error_rad(
    pred_rot: np.ndarray,
    ref_rot: np.ndarray,
) -> np.ndarray:
    """Compute geodesic SO(3) orientation error [rad] for ``(T, 3, 3)`` rotations."""
    rel_rot = np.matmul(np.swapaxes(ref_rot, -1, -2), pred_rot)
    trace = np.trace(rel_rot, axis1=-2, axis2=-1)
    cos_theta = np.clip(0.5 * (trace - 1.0), -1.0, 1.0)
    return np.arccos(cos_theta)


def build_reference_trajectories(
    raw_ep: dict[str, np.ndarray],
    dataset_targets: np.ndarray,
    ref_action_src: str,
    ref_joint_src: str,
    ref_accel_src: str,
    lowpass_hz: float,
    abs_limits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select reference joint positions, velocities, and accelerations per YAML."""
    times = raw_ep["times"]
    q_robot = raw_ep["q_robot"]
    q_gello = raw_ep.get("q_gello", q_robot)

    ref_q = q_gello if ref_joint_src == "q_gello" else q_robot

    def _robot_velocity_ref() -> np.ndarray:
        raw_vel = np.gradient(q_robot, times, axis=0)
        return np.clip(
            _lowpass_velocity(times, raw_vel, lowpass_hz), -abs_limits, abs_limits
        )

    ref_vel = _robot_velocity_ref() if ref_action_src == "q_robot" else dataset_targets
    vel_for_acc = (
        _robot_velocity_ref() if ref_accel_src == "q_robot" else dataset_targets
    )
    ref_acc = np.gradient(vel_for_acc, times, axis=0)
    return ref_q, ref_vel, ref_acc


# ---------------------------------------------------------------------------
# Episode rollout & metric aggregation
# ---------------------------------------------------------------------------


def _rollout_episode_predictions(
    adapter: OfflineDiffusionPolicyAdapter,
    lerobot_ds: Any,
    dataset_indices: list[int],
    raw_episode_id: int,
    replan_interval: int,
    noise_seeds: list[int],
    batched_noise: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Run one episode through the adapter and return multi-seed velocity chunks."""
    num_frames = len(dataset_indices)
    num_seeds = len(noise_seeds)

    samples_vel = np.zeros((num_seeds, num_frames, 6), dtype=np.float64)
    ensemble_std_vel = np.zeros((num_frames, 6), dtype=np.float64)
    dataset_targets = np.zeros((num_frames, 6), dtype=np.float64)
    replanned_flags = np.zeros(num_frames, dtype=bool)
    latencies_ms: list[float] = []

    # Maintain rolling temporal observation windows O_t of length n_obs_steps.
    obs_histories = [
        deque(maxlen=adapter.n_obs_steps) for _ in range(adapter.ensemble_size)
    ]
    pending_samples: np.ndarray | None = None
    pending_ens_std: np.ndarray | None = None
    pending_offset = 0

    for local_idx, dataset_idx in enumerate(dataset_indices):
        sample = lerobot_ds[dataset_idx]
        dataset_targets[local_idx] = (
            torch.as_tensor(sample["action"]).detach().cpu().numpy().reshape(6)
        )

        # Preprocess each frame once per checkpoint and append to its history queue.
        for ckpt_idx in range(adapter.ensemble_size):
            processed_obs = adapter.preprocess_observation(
                sample, checkpoint_index=ckpt_idx
            )
            obs_histories[ckpt_idx].append(processed_obs)

        if local_idx % replan_interval == 0:
            replanned_flags[local_idx] = True
            chunk_len = min(replan_interval, num_frames - local_idx)

            if adapter.device.type == "cuda":
                torch.cuda.synchronize(adapter.device)
            t_start = time.perf_counter()

            pending_samples, pending_ens_std = adapter.sample_action_chunk(
                obs_histories,
                steps=chunk_len,
                episode_id=raw_episode_id,
                frame_idx=local_idx,
                noise_seeds=noise_seeds,
                batched_noise_sampling=batched_noise,
            )

            if adapter.device.type == "cuda":
                torch.cuda.synchronize(adapter.device)
            latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
            pending_offset = 0

        if pending_samples is None or pending_ens_std is None:
            raise RuntimeError("Action chunk buffer was not initialized before stepping")

        samples_vel[:, local_idx, :] = pending_samples[:, pending_offset, :]
        ensemble_std_vel[local_idx] = pending_ens_std[pending_offset]
        pending_offset += 1

    return (
        samples_vel,
        ensemble_std_vel,
        dataset_targets,
        replanned_flags,
        latencies_ms,
    )


def _write_episode_frame_rows(
    writer: CSVWriter,
    raw_id: int,
    cond_label: str,
    pos_label: str,
    times: np.ndarray,
    replanned_flags: np.ndarray,
    joint_err_l2: np.ndarray,
    ee_pos_err_m: np.ndarray,
    ee_ori_err_deg: np.ndarray,
    diversity: dict[str, np.ndarray],
    mean_vel: np.ndarray,
    ref_vel: np.ndarray,
    ensemble_std_vel: np.ndarray,
) -> None:
    """Append per-frame predictions and multi-seed DDIM diagnostics to CSV."""
    for idx in range(len(times)):
        row: dict[str, Any] = {
            "episode": raw_id,
            "condition": cond_label,
            "position": pos_label,
            "frame": idx,
            "time_s": float(times[idx]),
            "replanned": bool(replanned_flags[idx]),
            "joint_angle_error_rad": float(joint_err_l2[idx]),
            "ee_position_error_m": float(ee_pos_err_m[idx]),
            "ee_orientation_error_deg": float(ee_ori_err_deg[idx]),
            "sample_mean_action_err_rad_s": float(diversity["mean_sample_err_l2"][idx]),
            "best_of_k_action_err_rad_s": float(diversity["best_of_k_err_l2"][idx]),
            "prediction_std_l2_rad_s": float(diversity["prediction_std_l2"][idx]),
            "pairwise_dist_rad_s": float(diversity["pairwise_sample_distance"][idx]),
        }
        for joint_idx in range(6):
            row[f"pred_{joint_idx}"] = float(mean_vel[idx, joint_idx])
            row[f"target_{joint_idx}"] = float(ref_vel[idx, joint_idx])
            row[f"seed_std_{joint_idx}"] = float(
                diversity["prediction_std_per_joint"][idx, joint_idx]
            )
            row[f"ensemble_std_{joint_idx}"] = float(ensemble_std_vel[idx, joint_idx])
        writer.append(row)


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No summary rows to write to {path}")
    with CSVWriter(path) as writer:
        for row in rows:
            writer.append(row)


def _evaluate_episode(
    adapter: OfflineDiffusionPolicyAdapter,
    lerobot_ds: Any,
    dataset_indices: list[int],
    raw_root: Path,
    raw_id: int,
    hit_frame: int,
    pos_label: str,
    protocol: str,
    replan_interval: int,
    noise_seeds: list[int],
    batched_noise: bool,
    ref_action_src: str,
    ref_joint_src: str,
    ref_accel_src: str,
    lowpass_hz: float,
    abs_limits: np.ndarray,
    frame_writer: CSVWriter,
    ep_plot_dir: Path,
    frame_errors: dict[str, dict[str, dict[str, list[float]]]],
) -> tuple[dict[str, Any], list[float]]:
    """Evaluate one recorded episode, update accumulators, and render plots."""
    raw_ep = load_raw_episode(raw_root, raw_id)
    times = raw_ep["times"]
    num_frames = len(dataset_indices)
    if len(times) != num_frames:
        raise ValueError(
            f"Frame count mismatch for episode {raw_id}: "
            f"raw={len(times)} vs dataset={num_frames}"
        )

    hit_time = resolve_hit_time(times, raw_ep["frame_index"], hit_frame, raw_id)
    cond_label = episode_condition(raw_id)
    subset_label = f"{cond_label}_{pos_label}"

    (
        samples_vel,
        ensemble_std_vel,
        dataset_targets,
        replanned_flags,
        latencies_ms,
    ) = _rollout_episode_predictions(
        adapter,
        lerobot_ds,
        dataset_indices,
        raw_id,
        replan_interval,
        noise_seeds,
        batched_noise,
    )

    ref_q, ref_vel, ref_acc = build_reference_trajectories(
        raw_ep,
        dataset_targets,
        ref_action_src,
        ref_joint_src,
        ref_accel_src,
        lowpass_hz,
        abs_limits,
    )

    # Multi-seed action error and sample diversity metrics.
    diversity = compute_sample_diversity(samples_vel, ref_vel)
    mean_vel = diversity["mean_prediction"]
    pred_acc = np.gradient(mean_vel, times, axis=0)

    # Joint-angle reconstruction for the sample-mean prediction and each individual seed.
    rec_q = integrate_joint_velocities(times, ref_q[0], mean_vel)
    per_seed_q = np.stack(
        [
            integrate_joint_velocities(times, ref_q[0], samples_vel[seed_idx])
            for seed_idx in range(len(noise_seeds))
        ],
        axis=0,
    )

    # UR5e forward kinematics via act_pkg.robot.ur5e_fk.URCustom.
    ref_pos, ref_rot = compute_ur5e_ee_poses(ref_q)
    rec_pos, rec_rot = compute_ur5e_ee_poses(rec_q)

    joint_err_vec = rec_q - ref_q
    joint_err_l2 = np.linalg.norm(joint_err_vec, axis=1)
    joint_err_abs_mean = np.mean(np.abs(joint_err_vec), axis=1)
    ee_pos_err_m = np.linalg.norm(rec_pos - ref_pos, axis=1)
    ee_ori_err_rad = geodesic_orientation_error_rad(rec_rot, ref_rot)
    ee_ori_err_deg = np.degrees(ee_ori_err_rad)
    acc_err_l2 = np.linalg.norm(pred_acc - ref_acc, axis=1)

    per_seed_joint_med = [
        float(np.median(np.linalg.norm(per_seed_q[seed_idx] - ref_q, axis=1)))
        for seed_idx in range(len(noise_seeds))
    ]

    hit_mask = np.abs(times - hit_time) <= HIT_WINDOW_SEC
    if not np.any(hit_mask):
        raise ValueError(f"Empty +/-{HIT_WINDOW_SEC}s hit window for episode {raw_id}")

    per_frame_metrics = {
        "joint_angle_error_rad": joint_err_l2,
        "joint_angle_error_abs_mean_rad": joint_err_abs_mean,
        "ee_position_error_m": ee_pos_err_m,
        "ee_orientation_error_rad": ee_ori_err_rad,
        "ee_orientation_error_deg": ee_ori_err_deg,
        "action_velocity_error_rad_s": diversity["mean_prediction_err_l2"],
        "joint_acceleration_error_rad_s2": acc_err_l2,
        "sample_mean_action_error_rad_s": diversity["mean_sample_err_l2"],
        "best_of_k_action_error_rad_s": diversity["best_of_k_err_l2"],
        "prediction_std_l2_rad_s": diversity["prediction_std_l2"],
        "pairwise_sample_distance_rad_s": diversity["pairwise_sample_distance"],
    }

    ep_window_metrics: dict[str, Any] = {}
    for window_name, mask in (
        ("overall", np.ones(num_frames, dtype=bool)),
        ("hit_pm2s", hit_mask),
    ):
        ep_window_metrics[window_name] = {}
        for metric_name, values in per_frame_metrics.items():
            masked = values[mask]
            ep_window_metrics[window_name][metric_name] = summarize_quantiles(masked)
            for group in ("holistic", cond_label, subset_label):
                frame_errors[window_name][metric_name][group].extend(masked.tolist())

    _write_episode_frame_rows(
        frame_writer,
        raw_id,
        cond_label,
        pos_label,
        times,
        replanned_flags,
        joint_err_l2,
        ee_pos_err_m,
        ee_ori_err_deg,
        diversity,
        mean_vel,
        ref_vel,
        ensemble_std_vel,
    )

    plot_episode_joint_reconstruction(
        ep_plot_dir / f"episode_{raw_id:06d}_joint_reconstruction.png",
        raw_id,
        protocol,
        cond_label,
        pos_label,
        times,
        ref_q,
        rec_q,
        hit_time,
        ep_window_metrics["overall"]["joint_angle_error_rad"]["median"],
        ep_window_metrics["hit_pm2s"]["joint_angle_error_rad"]["median"],
        per_seed_joints=per_seed_q,
    )
    plot_episode_ee_pose_reconstruction(
        ep_plot_dir / f"episode_{raw_id:06d}_ee_pose_reconstruction.png",
        raw_id,
        protocol,
        cond_label,
        pos_label,
        times,
        ref_pos,
        ref_rot,
        rec_pos,
        rec_rot,
        hit_time,
        ep_window_metrics["overall"]["ee_position_error_m"]["median"],
        ep_window_metrics["hit_pm2s"]["ee_position_error_m"]["median"],
        ep_window_metrics["overall"]["ee_orientation_error_deg"]["median"],
        ep_window_metrics["hit_pm2s"]["ee_orientation_error_deg"]["median"],
    )

    print(
        f"[diffusion:{protocol}] ep={raw_id} ({cond_label}/{pos_label}) | "
        f"joint_med={ep_window_metrics['overall']['joint_angle_error_rad']['median']:.4f}rad | "
        f"hit_ee_pos={ep_window_metrics['hit_pm2s']['ee_position_error_m']['median']*1000:.1f}mm | "
        f"hit_ee_ori={ep_window_metrics['hit_pm2s']['ee_orientation_error_deg']['median']:.2f}deg | "
        f"best_of_{len(noise_seeds)}={ep_window_metrics['overall']['best_of_k_action_error_rad_s']['mean']:.4f}",
        flush=True,
    )

    report = {
        "episode": raw_id,
        "condition": cond_label,
        "position": pos_label,
        "hit_frame": hit_frame,
        "hit_time_s": hit_time,
        "frames": num_frames,
        "per_seed_joint_median_rad": per_seed_joint_med,
        "best_seed_joint_median_rad": float(min(per_seed_joint_med)),
        "mean_seed_joint_median_rad": float(np.mean(per_seed_joint_med)),
        **ep_window_metrics,
    }
    return report, latencies_ms


def _write_protocol_summaries(
    proto_dir: Path,
    box_plot_dir: Path,
    protocol: str,
    replan_interval: int,
    adapter: OfflineDiffusionPolicyAdapter,
    noise_seeds: list[int],
    batched_noise: bool,
    episode_reports: list[dict[str, Any]],
    frame_errors: dict[str, dict[str, dict[str, list[float]]]],
    latencies_ms: list[float],
) -> dict[str, Any]:
    """Persist JSON/CSV summaries and generate condition/subset/diversity boxplots."""
    conditions_sorted = sorted({rep["condition"] for rep in episode_reports})
    subsettings_sorted = sorted(
        {f"{rep['condition']}_{rep['position']}" for rep in episode_reports}
    )
    all_groups = ["holistic", *conditions_sorted, *subsettings_sorted]

    frame_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    for group in all_groups:
        selected = [
            rep
            for rep in episode_reports
            if group == "holistic"
            or rep["condition"] == group
            or f"{rep['condition']}_{rep['position']}" == group
        ]
        for window_name in ("overall", "hit_pm2s"):
            for metric_name in TRACKED_METRICS:
                frame_rows.append(
                    {
                        "group": group,
                        "window": window_name,
                        "metric": metric_name,
                        **summarize_quantiles(
                            frame_errors[window_name][metric_name][group]
                        ),
                    }
                )
                ep_medians = np.asarray(
                    [rep[window_name][metric_name]["median"] for rep in selected],
                    dtype=np.float64,
                )
                episode_rows.append(
                    {
                        "group": group,
                        "window": window_name,
                        "metric": metric_name,
                        **summarize_quantiles(ep_medians),
                    }
                )

    write_json(proto_dir / "episode_metrics.json", episode_reports)
    _write_summary_csv(proto_dir / "frame_level_summary.csv", frame_rows)
    _write_summary_csv(proto_dir / "episode_balanced_summary.csv", episode_rows)

    plot_metric_boxplots(
        box_plot_dir, frame_errors, conditions_sorted, subsettings_sorted, protocol
    )
    plot_diffusion_diversity_boxplots(
        box_plot_dir, frame_errors, conditions_sorted, protocol, len(noise_seeds)
    )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    sampling_summary = {
        "protocol": protocol,
        "noise_seeds": noise_seeds,
        "num_noise_seeds": len(noise_seeds),
        "batched_noise_sampling": batched_noise,
        "execution_steps": replan_interval,
        "n_obs_steps": adapter.n_obs_steps,
        "n_action_steps": adapter.n_action_steps,
        "horizon": adapter.horizon,
        "num_inference_steps": adapter.num_inference_steps,
        "holistic_overall": {
            metric_name: summarize_quantiles(
                frame_errors["overall"][metric_name]["holistic"]
            )
            for metric_name in TRACKED_METRICS
        },
        "holistic_hit_pm2s": {
            metric_name: summarize_quantiles(
                frame_errors["hit_pm2s"][metric_name]["holistic"]
            )
            for metric_name in TRACKED_METRICS
        },
        "sampling_call_latency_ms": {
            "batch_size_seeds": len(noise_seeds) if batched_noise else 1,
            "calls": int(lat_arr.size),
            "mean": float(lat_arr.mean()),
            "p50": float(np.percentile(lat_arr, 50)),
            "p95": float(np.percentile(lat_arr, 95)),
            "p99": float(np.percentile(lat_arr, 99)),
            "max": float(lat_arr.max()),
        },
    }
    write_json(proto_dir / "diffusion_sampling_summary.json", sampling_summary)
    return sampling_summary


# ---------------------------------------------------------------------------
# Public protocol runner & CLI
# ---------------------------------------------------------------------------


def run_two_protocols(
    config_path: str | Path,
    *,
    protocols: tuple[str, ...] | None = None,
    noise_seeds_override: list[int] | None = None,
) -> dict[str, Any]:
    """Run ``teacher_forced`` and ``chunked_replay`` deterministic multi-seed evaluations."""
    doc = load_yaml(config_path)
    ds = doc["dataset"]
    ev = doc["evaluation"]

    checkpoints = ev.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError(
            "evaluation.checkpoints must be a non-empty YAML list "
            "(check indentation of '- /workspace/...' under 'checkpoints:')."
        )

    torch.set_num_threads(max(1, int(ev.get("torch_num_threads", 2))))
    execution_steps = int(ev.get("execution_steps", 8))
    if execution_steps < 1:
        raise ValueError(f"execution_steps must be >= 1, got {execution_steps}")

    selected_protocols = tuple(protocols) if protocols is not None else VALID_PROTOCOLS
    for protocol in selected_protocols:
        if protocol not in VALID_PROTOCOLS:
            raise ValueError(
                f"Unsupported protocol {protocol!r}; expected {VALID_PROTOCOLS}"
            )

    raw_seeds = (
        noise_seeds_override
        if noise_seeds_override is not None
        else ev.get("noise_seeds", list(DEFAULT_NOISE_SEEDS))
    )
    noise_seeds = [int(seed) for seed in raw_seeds]
    if not noise_seeds:
        raise ValueError("evaluation.noise_seeds must contain at least one integer seed")
    batched_noise = bool(ev.get("batched_noise_sampling", True))

    references = dict(ev.get("references") or {})
    ref_action_src = str(references.get("action_prediction", "q_gello")).lower()
    ref_joint_src = str(references.get("joint_angle_reconstruction", "q_robot")).lower()
    ref_accel_src = str(references.get("acceleration", "q_gello")).lower()
    lowpass_hz = float(ev.get("target_velocity_lowpass_hz", 5.0))
    abs_limits = np.asarray(
        ev.get("action_abs_limits", [3.14] * 6), dtype=np.float64
    ).reshape(6)

    out_root = Path(ev["output_directory"]).expanduser().resolve()
    if out_root.exists() and any(out_root.iterdir()) and not ev.get("overwrite", False):
        raise FileExistsError(
            f"{out_root} exists and is non-empty; set evaluation.overwrite=true to replace"
        )
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[diffusion] Loading checkpoint(s) | seeds={noise_seeds} "
        f"(batched={batched_noise}) | execution_steps={execution_steps}",
        flush=True,
    )
    adapter = OfflineDiffusionPolicyAdapter(checkpoints, str(ev.get("device", "cuda")))
    if execution_steps > adapter.n_action_steps:
        raise ValueError(
            f"evaluation.execution_steps={execution_steps} exceeds policy "
            f"n_action_steps={adapter.n_action_steps}"
        )

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    val_root = Path(ds["root"]).expanduser().resolve()
    info_path = val_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {info_path}")
    dataset_info = json.loads(info_path.read_text(encoding="utf-8"))
    adapter.verify_dataset_compatibility(dataset_info.get("features", {}))

    lerobot_ds = LeRobotDataset(ds["repo_id"], root=val_root)
    metadata = getattr(lerobot_ds, "hf_dataset", None)
    if metadata is None or "episode_index" not in metadata.column_names:
        raise RuntimeError("LeRobot hf_dataset episode_index metadata is required")

    by_episode: dict[int, list[int]] = defaultdict(list)
    for row_idx, ep_idx in enumerate(metadata["episode_index"]):
        by_episode[int(ep_idx)].append(row_idx)

    raw_episode_ids = expand_episode_ids(ds.get("episode_ranges", [[101, 124]]))
    internal_ids = sorted(by_episode)
    if len(internal_ids) != len(raw_episode_ids):
        raise ValueError(
            f"Episode count mismatch: dataset has {len(internal_ids)}, "
            f"episode_ranges defines {len(raw_episode_ids)}"
        )

    raw_root = Path(ds["raw_root"]).expanduser().resolve()
    hit_csv = Path(ev.get("hit_csv", raw_root / "image_frame_index.csv"))
    positions_csv = Path(ev["positions_csv"])
    hit_frames = load_episode_column_map(
        hit_csv,
        ("idx_episode", "episode", "episode_index", "episode_id"),
        ("hit_frame_index", "image_frame_index", "hitting_frame", "frame_index"),
        as_int=True,
    )
    positions = load_episode_column_map(
        positions_csv,
        ("idx_episode", "episode", "episode_index", "episode_id"),
        ("position",),
        as_int=False,
    )
    for ep_id in raw_episode_ids:
        if ep_id not in hit_frames:
            raise ValueError(f"Episode {ep_id} missing from {hit_csv}")
        if ep_id not in positions:
            raise ValueError(f"Episode {ep_id} missing from {positions_csv}")

    protocol_summaries: dict[str, Any] = {}
    for protocol in selected_protocols:
        proto_dir = out_root / protocol
        ep_plot_dir = proto_dir / "plots" / "episodes"
        box_plot_dir = proto_dir / "plots" / "boxplots"
        ep_plot_dir.mkdir(parents=True, exist_ok=True)
        box_plot_dir.mkdir(parents=True, exist_ok=True)

        replan_interval = 1 if protocol == "teacher_forced" else execution_steps
        latencies_ms: list[float] = []
        episode_reports: list[dict[str, Any]] = []
        frame_errors: dict[str, dict[str, dict[str, list[float]]]] = {
            window_name: {metric: defaultdict(list) for metric in TRACKED_METRICS}
            for window_name in ("overall", "hit_pm2s")
        }

        with CSVWriter(proto_dir / "frame_predictions.csv") as frame_writer:
            for raw_id, internal_id in zip(raw_episode_ids, internal_ids, strict=True):
                ep_report, ep_latencies = _evaluate_episode(
                    adapter=adapter,
                    lerobot_ds=lerobot_ds,
                    dataset_indices=by_episode[internal_id],
                    raw_root=raw_root,
                    raw_id=raw_id,
                    hit_frame=hit_frames[raw_id],
                    pos_label=positions[raw_id],
                    protocol=protocol,
                    replan_interval=replan_interval,
                    noise_seeds=noise_seeds,
                    batched_noise=batched_noise,
                    ref_action_src=ref_action_src,
                    ref_joint_src=ref_joint_src,
                    ref_accel_src=ref_accel_src,
                    lowpass_hz=lowpass_hz,
                    abs_limits=abs_limits,
                    frame_writer=frame_writer,
                    ep_plot_dir=ep_plot_dir,
                    frame_errors=frame_errors,
                )
                episode_reports.append(ep_report)
                latencies_ms.extend(ep_latencies)

        protocol_summaries[protocol] = _write_protocol_summaries(
            proto_dir=proto_dir,
            box_plot_dir=box_plot_dir,
            protocol=protocol,
            replan_interval=replan_interval,
            adapter=adapter,
            noise_seeds=noise_seeds,
            batched_noise=batched_noise,
            episode_reports=episode_reports,
            frame_errors=frame_errors,
            latencies_ms=latencies_ms,
        )

    summary = {
        "architecture": "diffusion_policy",
        "checkpoints": [str(resolve_pretrained_model(ckpt)) for ckpt in checkpoints],
        "dataset": {
            "repo_id": ds["repo_id"],
            "root": str(val_root),
            "episodes": len(raw_episode_ids),
            "state_dim": adapter.expected_state_dim,
            "image_features": list(adapter.image_feature_keys),
        },
        "evaluation": {
            "execution_steps": execution_steps,
            "noise_seeds": noise_seeds,
            "batched_noise_sampling": batched_noise,
            "references": {
                "action_prediction": ref_action_src,
                "joint_angle_reconstruction": ref_joint_src,
                "acceleration": ref_accel_src,
            },
            "hit_window_sec": HIT_WINDOW_SEC,
        },
        "protocols": protocol_summaries,
        "wrench_evaluation": None,
    }
    write_json(out_root / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_pkg.evaluate_diffusion_protocols")
    parser.add_argument("--config", required=True, help="Path to evaluation YAML")
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=VALID_PROTOCOLS,
        default=None,
        help="Optional subset of protocols to execute",
    )
    parser.add_argument(
        "--noise-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Override fixed DDIM noise seeds (default: 0 1 2 3 4)",
    )
    args = parser.parse_args(argv)
    run_two_protocols(
        args.config,
        protocols=tuple(args.protocols) if args.protocols else None,
        noise_seeds_override=args.noise_seeds,
    )


if __name__ == "__main__":
    main()