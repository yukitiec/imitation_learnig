"""Publication-ready reconstruction and boxplot visualizers for UR5e evaluation.

Generates:
  1. Per-episode reconstruction plots (joint angles, EE pose, and optional wrench).
  2. Model-formulation boxplots (3 conditions and 12 subsettings).
  3. Cross-formulation & inter-model comparison boxplots (grouped or side-by-side).
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

JOINT_LABELS = ("Joint 0 (Base)", "Joint 1 (Shoulder)", "Joint 2 (Elbow)",
                "Joint 3 (Wrist 1)", "Joint 4 (Wrist 2)", "Joint 5 (Wrist 3)")
WRENCH_LABELS = ("Fx [N]", "Fy [N]", "Fz [N]", "Tx [Nm]", "Ty [Nm]", "Tz [Nm]")


def _save_figure(fig: plt.Figure, path: Path, dpi: int = 180) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def boxplot(
    values: Mapping[str, Sequence[float]],
    title: str,
    ylabel: str,
    path: Path,
) -> None:
    """Render a clean boxplot showing Q1, median (Q2), Q3, whiskers/Q4, and outliers."""
    labels = list(values.keys())
    series = [np.asarray(values[label], dtype=np.float64) for label in labels]

    fig_width = max(8.0, len(labels) * 1.15)
    fig, ax = plt.subplots(figsize=(fig_width, 5.2))
    box = ax.boxplot(
        series,
        tick_labels=labels,
        showfliers=True,
        patch_artist=True,
        medianprops={"color": "#d62728", "linewidth": 1.8},
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.4},
    )
    for patch in box["boxes"]:
        patch.set_facecolor("#cfe2f3")
        patch.set_edgecolor("#2b5c8f")

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.tick_params(axis="x", labelrotation=28)
    _save_figure(fig, path)


def grouped_boxplot(
    groups: Mapping[str, Mapping[str, Sequence[float]]],
    title: str,
    ylabel: str,
    path: Path,
) -> None:
    """Render side-by-side boxplots comparing multiple models/formulations per condition.

    ``groups`` maps ``series_label -> {condition_label -> values}``.
    """
    series_labels = list(groups.keys())
    if not series_labels:
        raise ValueError("grouped_boxplot requires at least one series")
    condition_labels = list(groups[series_labels[0]].keys())

    n_series = len(series_labels)
    n_conditions = len(condition_labels)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, ax = plt.subplots(figsize=(max(9.0, n_conditions * n_series * 0.9), 5.5))
    group_width = 0.78
    box_width = group_width / max(1, n_series)
    base_positions = np.arange(n_conditions, dtype=np.float64)

    legend_handles = []
    for s_idx, s_label in enumerate(series_labels):
        offset = (s_idx - 0.5 * (n_series - 1)) * box_width
        positions = base_positions + offset
        data = [np.asarray(groups[s_label].get(cond, []), dtype=np.float64) for cond in condition_labels]
        color = colors[s_idx % len(colors)]

        bp = ax.boxplot(
            data,
            positions=positions,
            widths=box_width * 0.85,
            patch_artist=True,
            showfliers=True,
            medianprops={"color": "#111111", "linewidth": 1.5},
            flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.35},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        legend_handles.append(bp["boxes"][0])

    ax.set_xticks(base_positions)
    ax.set_xticklabels(condition_labels, rotation=18)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(legend_handles, series_labels, frameon=True, loc="upper right")
    _save_figure(fig, path)


def plot_joint_reconstruction(
    times: np.ndarray,
    q_gt: np.ndarray,
    q_pred: np.ndarray,
    hit_time: float,
    title: str,
    path: Path,
    *,
    hitting_window_sec: float = 2.0,
) -> None:
    """Plot 6-DOF joint angle ground truth vs. reconstructed trajectory for one episode."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.axvspan(
            hit_time - hitting_window_sec,
            hit_time + hitting_window_sec,
            color="#ffe599",
            alpha=0.35,
            label=f"Hit +/- {hitting_window_sec:g}s" if j == 0 else None,
        )
        ax.axvline(hit_time, color="#cc0000", linestyle="--", linewidth=1.1,
                   label="Hit time" if j == 0 else None)
        ax.plot(times, q_gt[:, j], label="Ground Truth", linewidth=1.6, color="#1f77b4")
        ax.plot(times, q_pred[:, j], label="Reconstructed", linewidth=1.4,
                linestyle="-.", color="#ff7f0e")
        ax.set_title(JOINT_LABELS[j], fontsize=10)
        ax.set_ylabel("Angle [rad]")
        ax.grid(True, linestyle=":", alpha=0.5)
        if j == 0:
            ax.legend(loc="upper right", fontsize=8)

    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Time [s]")
    fig.suptitle(title, fontsize=12)
    _save_figure(fig, path)


def plot_ee_pose_reconstruction(
    times: np.ndarray,
    pose_gt: np.ndarray,
    pose_pred: np.ndarray,
    pos_error_mm: np.ndarray,
    orient_error_deg: np.ndarray,
    hit_time: float,
    title: str,
    path: Path,
    *,
    hitting_window_sec: float = 2.0,
) -> None:
    """Plot EE XYZ positions, position error [mm], and geodesic orientation error [deg]."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), sharex=True)

    # Left column: X, Y, Z coordinates in millimeters.
    for axis_idx, label in enumerate(("EE X [mm]", "EE Y [mm]", "EE Z [mm]")):
        ax = axes[axis_idx, 0]
        ax.axvspan(hit_time - hitting_window_sec, hit_time + hitting_window_sec,
                   color="#ffe599", alpha=0.35)
        ax.axvline(hit_time, color="#cc0000", linestyle="--", linewidth=1.1)
        ax.plot(times, pose_gt[:, axis_idx] * 1000.0, label="Ground Truth",
                linewidth=1.6, color="#1f77b4")
        ax.plot(times, pose_pred[:, axis_idx] * 1000.0, label="Reconstructed",
                linewidth=1.4, linestyle="-.", color="#ff7f0e")
        ax.set_ylabel(label)
        ax.grid(True, linestyle=":", alpha=0.5)
        if axis_idx == 0:
            ax.set_title("End-Effector Position Trajectory", fontsize=10)
            ax.legend(loc="upper right", fontsize=8)

    # Right column: Euclidean position error, geodesic orientation error, and quaternion trace.
    ax_pos = axes[0, 1]
    ax_pos.axvspan(hit_time - hitting_window_sec, hit_time + hitting_window_sec,
                   color="#ffe599", alpha=0.35)
    ax_pos.axvline(hit_time, color="#cc0000", linestyle="--", linewidth=1.1)
    ax_pos.plot(times, pos_error_mm, color="#2ca02c", linewidth=1.5)
    ax_pos.set_title("End-Effector Pose Errors & Orientation", fontsize=10)
    ax_pos.set_ylabel("Pos Error [mm]")
    ax_pos.grid(True, linestyle=":", alpha=0.5)

    ax_ori = axes[1, 1]
    ax_ori.axvspan(hit_time - hitting_window_sec, hit_time + hitting_window_sec,
                   color="#ffe599", alpha=0.35)
    ax_ori.axvline(hit_time, color="#cc0000", linestyle="--", linewidth=1.1)
    ax_ori.plot(times, orient_error_deg, color="#9467bd", linewidth=1.5)
    ax_ori.set_ylabel("Orient Error [deg]")
    ax_ori.grid(True, linestyle=":", alpha=0.5)

    # Plot unit-quaternion components with sign alignment against ground truth.
    quat_gt = pose_gt[:, 3:].copy()
    quat_pred = pose_pred[:, 3:].copy()
    flip_mask = np.sum(quat_gt * quat_pred, axis=1) < 0.0
    quat_pred[flip_mask] *= -1.0

    ax_q = axes[2, 1]
    ax_q.axvspan(hit_time - hitting_window_sec, hit_time + hitting_window_sec,
                 color="#ffe599", alpha=0.35)
    ax_q.axvline(hit_time, color="#cc0000", linestyle="--", linewidth=1.1)
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")
    for k in range(4):
        ax_q.plot(times, quat_gt[:, k], color=colors[k], linewidth=1.2, label=f"q{k} GT")
        ax_q.plot(times, quat_pred[:, k], color=colors[k], linewidth=1.1, linestyle="--")
    ax_q.set_ylabel("Quaternion")
    ax_q.grid(True, linestyle=":", alpha=0.5)
    ax_q.legend(loc="upper right", ncol=2, fontsize=7)

    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Time [s]")
    fig.suptitle(title, fontsize=12)
    _save_figure(fig, path)


def plot_wrench_reconstruction(
    times: np.ndarray,
    wrench_gt: np.ndarray,
    wrench_pred: np.ndarray,
    hit_time: float,
    title: str,
    path: Path,
    *,
    hitting_window_sec: float = 0.5,
    peak_stats: Mapping[str, float] | None = None,
) -> None:
    """Plot 6D end-effector wrench prediction vs. ground truth (wrench-dreaming models)."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), sharex=True)
    for idx, ax in enumerate(axes.flat):
        ax.axvspan(
            hit_time - hitting_window_sec,
            hit_time + hitting_window_sec,
            color="#f4cccc",
            alpha=0.45,
            label=f"Hit +/- {hitting_window_sec:g}s" if idx == 0 else None,
        )
        ax.axvline(hit_time, color="#cc0000", linestyle="--", linewidth=1.1,
                   label="Hit time" if idx == 0 else None)
        ax.plot(times, wrench_gt[:, idx], label="Ground Truth", linewidth=1.6, color="#1f77b4")
        ax.plot(times, wrench_pred[:, idx], label="Predicted", linewidth=1.4,
                linestyle="-.", color="#d62728")
        ax.set_ylabel(WRENCH_LABELS[idx])
        ax.grid(True, linestyle=":", alpha=0.5)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    if peak_stats:
        subtitle = (
            f"Peak |F| diff: {peak_stats['force_peak_abs_diff_N']:.2f} N "
            f"(dt={peak_stats['force_peak_time_diff_sec']*1000:.1f} ms) | "
            f"Peak |T| diff: {peak_stats['torque_peak_abs_diff_Nm']:.3f} Nm"
        )
        fig.suptitle(f"{title}\n{subtitle}", fontsize=11)
    else:
        fig.suptitle(title, fontsize=12)

    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Time [s]")
    _save_figure(fig, path)