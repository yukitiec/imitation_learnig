"""Matplotlib plotting utilities for Flow Matching offline evaluation.

Generates:
  1. Condition / 12-subsetting / per-axis boxplots (``showfliers=False``).
  2. Per-episode 6-DoF joint-angle reconstruction plots (q0..q5 [rad]).
  3. Per-episode 6-DoF end-effector pose reconstruction plots (XYZ [mm], RPY [deg]).
  4. Per-episode 6-DoF wrench forecast plots (Fx..Fz [N], Tx..Tz [Nm]) for force-dreaming.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike


def _save_figure(fig: plt.Figure, destination: str | Path) -> None:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def boxplot(
    distributions: Mapping[str, Sequence[float]],
    title: str,
    unit: str,
    path: str | Path,
) -> None:
    """Render a clean grouped boxplot (Q4 is reported in CSV/JSON as maximum)."""
    names = list(distributions)
    if not names or any(len(distributions[name]) == 0 for name in names):
        raise ValueError(f"Cannot render boxplot {title!r} with empty groups")

    fig_width = max(9.0, len(names) * 1.15)
    fig, ax = plt.subplots(figsize=(fig_width, 6.0))
    ax.boxplot(
        [distributions[name] for name in names],
        tick_labels=names,
        showfliers=False,
    )
    ax.set_ylabel(unit)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    _save_figure(fig, path)


def joint_angle_series_plot(
    times: ArrayLike,
    predicted: ArrayLike,
    measured: ArrayLike,
    hit_time: float,
    destination: str | Path,
    title: str,
    *,
    impact_half_window_sec: float = 2.0,
) -> None:
    """Plot 6-DoF reconstructed vs. reference joint angles [rad] around impact."""
    t_arr = np.asarray(times, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    truth = np.asarray(measured, dtype=np.float64)
    if pred.shape != truth.shape or pred.shape != (len(t_arr), 6):
        raise ValueError(
            f"Invalid joint plot shapes: times={t_arr.shape}, pred={pred.shape}, truth={truth.shape}"
        )

    fig, axes = plt.subplots(3, 2, figsize=(16, 11), sharex=True)
    for joint_idx, ax in enumerate(axes.flat):
        ax.plot(t_arr, truth[:, joint_idx], label="Reference", linewidth=1.8)
        ax.plot(t_arr, pred[:, joint_idx], label="Reconstructed", linewidth=1.5, alpha=0.85)
        ax.axvspan(
            hit_time - impact_half_window_sec,
            hit_time + impact_half_window_sec,
            color="orange",
            alpha=0.12,
            label=f"Hit +/- {impact_half_window_sec:g}s" if joint_idx == 0 else None,
        )
        ax.axvline(
            hit_time,
            color="black",
            linestyle=":",
            linewidth=1.1,
            label="Hit frame" if joint_idx == 0 else None,
        )
        ax.set_ylabel(f"Joint q{joint_idx} [rad]")
        ax.grid(alpha=0.25)
        if joint_idx == 0:
            ax.legend(loc="best")

    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.suptitle(title)
    fig.tight_layout()
    _save_figure(fig, destination)


def ee_pose_series_plot(
    times: ArrayLike,
    pred_pos_mm: ArrayLike,
    truth_pos_mm: ArrayLike,
    pred_rpy_deg: ArrayLike,
    truth_rpy_deg: ArrayLike,
    hit_time: float,
    destination: str | Path,
    title: str,
    *,
    impact_half_window_sec: float = 2.0,
) -> None:
    """Plot 6-DoF EE pose reconstruction: XYZ position [mm] and RPY orientation [deg]."""
    t_arr = np.asarray(times, dtype=np.float64)
    p_pos = np.asarray(pred_pos_mm, dtype=np.float64)
    t_pos = np.asarray(truth_pos_mm, dtype=np.float64)
    p_rpy = np.asarray(pred_rpy_deg, dtype=np.float64)
    t_rpy = np.asarray(truth_rpy_deg, dtype=np.float64)

    expected = (len(t_arr), 3)
    if any(arr.shape != expected for arr in (p_pos, t_pos, p_rpy, t_rpy)):
        raise ValueError(f"Expected EE pose arrays of shape {expected}")

    fig, axes = plt.subplots(3, 2, figsize=(16, 11), sharex=True)
    pos_labels = ("X [mm]", "Y [mm]", "Z [mm]")
    rpy_labels = ("Roll [deg]", "Pitch [deg]", "Yaw [deg]")

    for row_idx in range(3):
        # Left column: TCP position [mm]
        ax_pos = axes[row_idx, 0]
        ax_pos.plot(t_arr, t_pos[:, row_idx], label="Reference (FK)", linewidth=1.8)
        ax_pos.plot(t_arr, p_pos[:, row_idx], label="Reconstructed (FK)", linewidth=1.5, alpha=0.85)
        ax_pos.axvspan(
            hit_time - impact_half_window_sec,
            hit_time + impact_half_window_sec,
            color="orange",
            alpha=0.12,
            label=f"Hit +/- {impact_half_window_sec:g}s" if row_idx == 0 else None,
        )
        ax_pos.axvline(
            hit_time,
            color="black",
            linestyle=":",
            linewidth=1.1,
            label="Hit frame" if row_idx == 0 else None,
        )
        ax_pos.set_ylabel(pos_labels[row_idx])
        ax_pos.grid(alpha=0.25)
        if row_idx == 0:
            ax_pos.legend(loc="best")

        # Right column: TCP unwrapped ZYX Euler angles [deg]
        ax_ori = axes[row_idx, 1]
        ax_ori.plot(t_arr, t_rpy[:, row_idx], label="Reference (FK)", linewidth=1.8)
        ax_ori.plot(t_arr, p_rpy[:, row_idx], label="Reconstructed (FK)", linewidth=1.5, alpha=0.85)
        ax_ori.axvspan(
            hit_time - impact_half_window_sec,
            hit_time + impact_half_window_sec,
            color="orange",
            alpha=0.12,
        )
        ax_ori.axvline(hit_time, color="black", linestyle=":", linewidth=1.1)
        ax_ori.set_ylabel(rpy_labels[row_idx])
        ax_ori.grid(alpha=0.25)

    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.suptitle(title)
    fig.tight_layout()
    _save_figure(fig, destination)


def wrench_series_plot(
    times: ArrayLike,
    predicted: ArrayLike,
    measured: ArrayLike,
    hit_time: float,
    destination: str | Path,
    title: str,
    *,
    impact_half_window_sec: float = 0.5,
) -> None:
    """Plot 6-DoF physical wrench predictions (Fx..Fz [N], Tx..Tz [Nm]) vs. measured."""
    t_arr = np.asarray(times, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    truth = np.asarray(measured, dtype=np.float64)
    if pred.shape != truth.shape or pred.shape != (len(t_arr), 6):
        raise ValueError(
            f"Invalid wrench plot shapes: times={t_arr.shape}, pred={pred.shape}, truth={truth.shape}"
        )

    labels = ("Fx [N]", "Fy [N]", "Fz [N]", "Tx [Nm]", "Ty [Nm]", "Tz [Nm]")
    fig, axes = plt.subplots(3, 2, figsize=(16, 12), sharex=True)
    for axis_idx, ax in enumerate(axes.flat):
        ax.plot(t_arr, truth[:, axis_idx], label="Measured", linewidth=1.8)
        ax.plot(t_arr, pred[:, axis_idx], label="Predicted (t+1)", linewidth=1.5, alpha=0.85)
        ax.axvspan(
            hit_time - impact_half_window_sec,
            hit_time + impact_half_window_sec,
            color="orange",
            alpha=0.12,
            label=f"Hit +/- {impact_half_window_sec:g}s" if axis_idx == 0 else None,
        )
        ax.axvline(
            hit_time,
            color="black",
            linestyle=":",
            linewidth=1.1,
            label="Hit frame" if axis_idx == 0 else None,
        )
        ax.set_ylabel(labels[axis_idx])
        ax.grid(alpha=0.25)
        if axis_idx == 0:
            ax.legend(loc="best")

    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.suptitle(title)
    fig.tight_layout()
    _save_figure(fig, destination)


def wrench_error_boxplots(rows: Sequence[Mapping[str, Any]], root: str | Path) -> None:
    """Backward-compatible helper to plot per-axis absolute wrench error boxplots."""
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        in_impact = abs(float(row["time_s"]) - float(row["hit_time_s"])) <= 0.5
        for window, inside in (("overall", True), ("impact_pm0p5s", in_impact)):
            if inside:
                for axis in ("fx", "fy", "fz", "tx", "ty", "tz"):
                    grouped[(str(row["protocol"]), window, axis)].append(
                        abs(float(row[f"{axis}_error"]))
                    )

    out_root = Path(root)
    for (protocol, window, axis), values in sorted(grouped.items()):
        unit = "Absolute error [N]" if axis.startswith("f") else "Absolute error [Nm]"
        boxplot(
            {axis: values},
            f"{protocol}: {axis} ({window})",
            unit,
            out_root / f"{protocol}_{window}_{axis}_boxplot.png",
        )