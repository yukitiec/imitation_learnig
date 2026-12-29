"""Per-episode reconstruction plots and condition/subsetting boxplots for Diffusion Policy."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

JOINT_LABELS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)
EE_POSE_LABELS: tuple[str, ...] = (
    "EE X [m]",
    "EE Y [m]",
    "EE Z [m]",
    "EE Roll [deg]",
    "EE Pitch [deg]",
    "EE Yaw [deg]",
)


def rotation_matrices_to_rpy_deg(rotations: np.ndarray) -> np.ndarray:
    """Convert ``(T, 3, 3)`` rotation matrices to unwrapped XYZ Euler angles in degrees."""
    r = np.asarray(rotations, dtype=np.float64)
    sy = np.sqrt(r[:, 0, 0] ** 2 + r[:, 1, 0] ** 2)
    singular = sy < 1e-6

    roll = np.where(singular, np.arctan2(-r[:, 1, 2], r[:, 1, 1]), np.arctan2(r[:, 2, 1], r[:, 2, 2]))
    pitch = np.arctan2(-r[:, 2, 0], sy)
    yaw = np.where(singular, 0.0, np.arctan2(r[:, 1, 0], r[:, 0, 0]))

    rpy = np.stack((np.unwrap(roll), np.unwrap(pitch), np.unwrap(yaw)), axis=1)
    return np.degrees(rpy)


def six_panel(
    x: np.ndarray,
    primary: np.ndarray,
    path: str | Path,
    title: str,
    ylabel: str,
    secondary: np.ndarray | None = None,
    *,
    hit_time: float | None = None,
    hit_window: float = 2.0,
    labels: tuple[str, ...] = JOINT_LABELS,
) -> None:
    """Generic 3x2 panel trajectory plot with optional hitting-window highlight."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.asarray(x, dtype=np.float64)
    y1 = np.asarray(primary, dtype=np.float64)
    if y1.shape != (len(t), 6):
        raise ValueError(f"six_panel requires shape ({len(t)}, 6), got {y1.shape}")

    fig, axes = plt.subplots(3, 2, figsize=(14, 9.5), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(t, y1[:, j], label="Reference" if secondary is not None else "Value", color="#1f77b4", lw=1.2)
        if secondary is not None:
            ax.plot(
                t,
                np.asarray(secondary, dtype=np.float64)[:, j],
                label="Reconstructed",
                color="#d62728",
                lw=1.1,
                ls="--",
            )
        if hit_time is not None:
            ax.axvline(hit_time, color="#2ca02c", ls=":", lw=1.2, label="Hit" if j == 0 else None)
            ax.axvspan(hit_time - hit_window, hit_time + hit_window, color="#2ca02c", alpha=0.10)
        ax.set_title(labels[j], fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        if j == 0:
            ax.legend(loc="upper right", fontsize=8)

    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=140)
    plt.close(fig)


def plot_episode_joint_reconstruction(
    out_path: Path,
    episode_id: int,
    protocol: str,
    condition: str,
    position: str,
    times: np.ndarray,
    ref_joints: np.ndarray,
    rec_joints: np.ndarray,
    hit_time: float,
    overall_l2_med: float,
    hit_l2_med: float,
    *,
    per_seed_joints: np.ndarray | None = None,
) -> None:
    """Plot 6-joint reference vs. reconstructed trajectory (with optional multi-seed band)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(14, 9.5), sharex=True)
    for j, ax in enumerate(axes.flat):
        if per_seed_joints is not None and per_seed_joints.shape[0] > 1:
            q_min = per_seed_joints[:, :, j].min(axis=0)
            q_max = per_seed_joints[:, :, j].max(axis=0)
            ax.fill_between(
                times,
                q_min,
                q_max,
                color="#d62728",
                alpha=0.15,
                label="Seed min-max" if j == 0 else None,
            )
        ax.plot(times, ref_joints[:, j], label="Reference" if j == 0 else None, color="#1f77b4", lw=1.3)
        ax.plot(times, rec_joints[:, j], label="Reconstructed" if j == 0 else None, color="#d62728", lw=1.1, ls="--")
        ax.axvline(hit_time, color="#2ca02c", ls=":", lw=1.2, label="Hit" if j == 0 else None)
        ax.axvspan(hit_time - 2.0, hit_time + 2.0, color="#2ca02c", alpha=0.10)
        ax.set_title(JOINT_LABELS[j], fontsize=10)
        ax.set_ylabel("Angle [rad]")
        ax.grid(True, alpha=0.25)
        if j == 0:
            ax.legend(loc="upper right", fontsize=8)

    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")

    fig.suptitle(
        f"Episode {episode_id} ({condition} | pos={position}) — Joint Angles [{protocol}]\n"
        f"Median L2 Error: Overall={overall_l2_med:.4f} rad | Hit +/-2s={hit_l2_med:.4f} rad",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_episode_ee_pose_reconstruction(
    out_path: Path,
    episode_id: int,
    protocol: str,
    condition: str,
    position: str,
    times: np.ndarray,
    ref_pos: np.ndarray,
    ref_rot: np.ndarray,
    rec_pos: np.ndarray,
    rec_rot: np.ndarray,
    hit_time: float,
    overall_pos_med_m: float,
    hit_pos_med_m: float,
    overall_ori_med_deg: float,
    hit_ori_med_deg: float,
) -> None:
    """Plot 6-panel UR5e EE pose (XYZ position [m] and RPY orientation [deg])."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref_rpy = rotation_matrices_to_rpy_deg(ref_rot)
    rec_rpy = rotation_matrices_to_rpy_deg(rec_rot)
    ref_6 = np.concatenate((ref_pos, ref_rpy), axis=1)
    rec_6 = np.concatenate((rec_pos, rec_rpy), axis=1)

    fig, axes = plt.subplots(3, 2, figsize=(14, 9.5), sharex=True)
    # Left column: X, Y, Z; Right column: Roll, Pitch, Yaw.
    panel_map = [(0, 0, 0), (1, 0, 1), (2, 0, 2), (0, 1, 3), (1, 1, 4), (2, 1, 5)]
    for row, col, idx in panel_map:
        ax = axes[row, col]
        ax.plot(times, ref_6[:, idx], label="Reference FK", color="#1f77b4", lw=1.3)
        ax.plot(times, rec_6[:, idx], label="Reconstructed FK", color="#d62728", lw=1.1, ls="--")
        ax.axvline(hit_time, color="#2ca02c", ls=":", lw=1.2, label="Hit")
        ax.axvspan(hit_time - 2.0, hit_time + 2.0, color="#2ca02c", alpha=0.10)
        ax.set_ylabel(EE_POSE_LABELS[idx])
        ax.grid(True, alpha=0.25)
        if row == 0 and col == 0:
            ax.legend(loc="upper right", fontsize=8)

    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 1].set_xlabel("Time [s]")

    fig.suptitle(
        f"Episode {episode_id} ({condition} | pos={position}) — UR5e EE Pose [{protocol}]\n"
        f"Overall Med: pos={overall_pos_med_m*1000:.1f} mm, ori={overall_ori_med_deg:.2f} deg | "
        f"Hit +/-2s Med: pos={hit_pos_med_m*1000:.1f} mm, ori={hit_ori_med_deg:.2f} deg",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_metric_boxplots(
    boxplot_dir: Path,
    frame_errors: dict[str, dict[str, dict[str, list[float]]]],
    conditions: list[str],
    subsettings: list[str],
    protocol: str,
) -> None:
    """Generate holistic + 3-condition boxplots and 12-subsetting boxplots for Metrics 1–4."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    boxplot_dir.mkdir(parents=True, exist_ok=True)
    metric_specs = (
        ("joint_angle_error_rad", "Joint Angle L2 Error [rad]", "joint_angle_error"),
        ("ee_position_error_m", "EE Position Error [m]", "ee_position_error"),
        ("ee_orientation_error_deg", "EE Orientation Error [deg]", "ee_orientation_error"),
        ("action_velocity_error_rad_s", "Action Velocity L2 Error [rad/s]", "action_velocity_error"),
    )

    cond_groups = ["holistic", *conditions]
    for metric_key, ylabel, stem in metric_specs:
        for window in ("overall", "hit_pm2s"):
            # Holistic + 3 conditions
            data = [frame_errors[window][metric_key][g] for g in cond_groups]
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.boxplot(data, tick_labels=cond_groups, showfliers=False)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by Condition ({window}, {protocol})")
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(boxplot_dir / f"{stem}_{window}_conditions.png", dpi=150)
            plt.close(fig)

            # 12 subsettings (3 conditions x 4 positions)
            sub_data = [frame_errors[window][metric_key][s] for s in subsettings]
            fig, ax = plt.subplots(figsize=(14, 5.5))
            ax.boxplot(sub_data, tick_labels=subsettings, showfliers=False)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by 12 Subsettings ({window}, {protocol})")
            ax.tick_params(axis="x", rotation=35)
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(boxplot_dir / f"{stem}_{window}_subsettings.png", dpi=150)
            plt.close(fig)


def plot_diffusion_diversity_boxplots(
    boxplot_dir: Path,
    frame_errors: dict[str, dict[str, dict[str, list[float]]]],
    conditions: list[str],
    protocol: str,
    num_seeds: int,
) -> None:
    """Plot DDIM multi-seed accuracy (mean vs best-of-K) and sample diversity boxplots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    boxplot_dir.mkdir(parents=True, exist_ok=True)
    cond_groups = ["holistic", *conditions]

    # Panel 1: Mean sample action error vs Best-of-K vs Mean-prediction error (holistic)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, window, title in (
        (axes[0], "overall", f"Action Error Across {num_seeds} Seeds (overall)"),
        (axes[1], "hit_pm2s", f"Action Error Across {num_seeds} Seeds (hit +/-2s)"),
    ):
        series = [
            frame_errors[window]["sample_mean_action_error_rad_s"]["holistic"],
            frame_errors[window]["best_of_k_action_error_rad_s"]["holistic"],
            frame_errors[window]["action_velocity_error_rad_s"]["holistic"],
        ]
        ax.boxplot(
            series,
            tick_labels=["Mean of K seeds", f"Best-of-{num_seeds}", "Mean prediction"],
            showfliers=False,
        )
        ax.set_ylabel("Action Velocity L2 Error [rad/s]")
        ax.set_title(f"{title} [{protocol}]")
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(boxplot_dir / "ddim_multiseed_action_error.png", dpi=150)
    plt.close(fig)

    # Panel 2: Prediction std & Pairwise sample distance by condition
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    std_data = [frame_errors["overall"]["prediction_std_l2_rad_s"][g] for g in cond_groups]
    pair_data = [frame_errors["overall"]["pairwise_sample_distance_rad_s"][g] for g in cond_groups]

    axes[0].boxplot(std_data, tick_labels=cond_groups, showfliers=False)
    axes[0].set_ylabel("Prediction Std L2 [rad/s]")
    axes[0].set_title(f"DDIM Prediction Std ({num_seeds} seeds, {protocol})")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].boxplot(pair_data, tick_labels=cond_groups, showfliers=False)
    axes[1].set_ylabel("Pairwise Sample Distance L2 [rad/s]")
    axes[1].set_title(f"DDIM Pairwise Sample Diversity ({num_seeds} seeds, {protocol})")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(boxplot_dir / "ddim_sample_diversity_conditions.png", dpi=150)
    plt.close(fig)