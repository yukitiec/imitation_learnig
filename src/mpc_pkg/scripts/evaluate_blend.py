#!/usr/bin/env python3
"""Evaluation and visualization suite for hybrid IBVS + IL blending logs.

Reads CSV logs produced by ``display_blend_node.py`` (and optionally
``adaptive_prediction.csv`` and ``ibvs_blend.yaml``) and generates
title-free, high-visibility figures with large, bold typography:

  1. ``fig_blending_weights_and_similarity.png``
       Blending weights (w_ibvs, w_il, w_ibvs_raw, w_time), predicted arrival
       time, motion similarity metrics (combined, direction cos, magnitude),
       and joint velocity norms over the active blending window.
  2. ``fig_blend_mechanism.png``
       Smoothstep time-priority curve w_time(t_arr) and raw/applied IBVS weight
       vs. arrival time overlaid with actual logged ACTIVE samples.
  3. ``fig_pixel_convergence.png``
       Racket pixel position (cam1, cam2) vs. target coordinates and Euclidean
       pixel error over time.
  4. ``fig_racket_pixel_trajectory_2d.png``
       2D image-plane racket trajectory (u, v) colored by time with target
       markers for cam1 and cam2 (image-convention inverted v-axis).
  5. ``fig_estimated_parameters.png``
       Online RLS Jacobian estimator parameters from ``blend_diagnostics.csv``
       (cumulative updates, per-camera samples, rejected updates, and
       innovation residual [px]).
  6. ``fig_trajectory_parameters.png`` (optional, if ``adaptive_prediction.csv`` exists)
       Fitted parabolic/trajectory model coefficients and curvature.
  7. ``fig_joint_transition.png``
       6-DOF measured joint angles and velocities (with optional commanded
       ``qdot_cmd_transition.csv`` overlay).
  8. ``fig_qdot_sources.png``
       Per-joint velocity comparison of raw IL, raw IBVS, and safety-filtered
       command velocities during the active blending window.
  9. ``fig_ee_pose_transition.png``
       Robot end-effector Cartesian position (x, y, z) and orientation
       (unwrapped Roll/Pitch/Yaw [deg] or continuous quaternion) in base frame.
 10. ``fig_ee_trajectory_3d.png``
       3D end-effector spatial trajectory colored by time with ACTIVE span
       highlighted.

Usage:
python3 src/mpc_pkg/scripts/evaluate_blend.py /workspace/outputs/ibvs_blend_act_wrench_dream_runtime --config ibvs_blend.yaml
  python3 evaluate_blend.py .
  python3 evaluate_blend.py /workspace/outputs/ibvs_blend_runtime --config ibvs_blend.yaml
  python3 evaluate_blend.py . --out-dir ./blend_plots --format pdf
  python3 evaluate_blend.py . --full-range
  python3 evaluate_blend.py . --t-start 41.5 --t-end 43.5 --zoom-all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None

CAMERAS = ("cam1", "cam2")
JOINT_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

# Default fallback blending/tolerance settings (overridden by ibvs_blend.yaml if found).
DEFAULT_BLEND_PARAMS = {
    "arrival_near_sec": 0.30,
    "arrival_far_sec": 1.20,
    "time_weight_min": 0.55,
    "il_max_weight": 0.45,
    "min_cosine_similarity": 0.0,
    "tolerance_px": 5.0,
    "max_residual_px": 35.0,
}


# ---------------------------------------------------------------------------
# Styling Helpers (Large, Bold, Title-Free)
# ---------------------------------------------------------------------------

def configure_plot_style() -> None:
    """Apply large, bold typography and crisp axes across all figures (no titles)."""
    plt.rcParams.update({
        "font.size": 16,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.labelsize": 18,
        "axes.linewidth": 2.0,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "xtick.major.width": 2.0,
        "ytick.major.width": 2.0,
        "xtick.major.size": 6.5,
        "ytick.major.size": 6.5,
        "legend.fontsize": 13,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#333333",
        "grid.alpha": 0.35,
        "grid.linewidth": 1.1,
        "lines.linewidth": 2.6,
        "savefig.dpi": 300,
    })


def style_axes(
    ax: plt.Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    *,
    is_right_axis: bool = False,
) -> None:
    """Enforce bold labels, bold tick labels, clean grid, and zero titles."""
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=18, fontweight="bold", labelpad=8)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=18, fontweight="bold", labelpad=8)

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=15,
        width=2.0,
        length=6.5,
        direction="out",
    )
    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        label.set_fontweight("bold")
    offset_txt = ax.yaxis.get_offset_text()
    offset_txt.set_fontsize(13)
    offset_txt.set_fontweight("bold")

    if not is_right_axis:
        ax.grid(True, linestyle="--", alpha=0.35, linewidth=1.1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_linewidth(2.0)
        ax.spines["left"].set_linewidth(2.0)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_linewidth(2.0)


def bold_legend(ax: plt.Axes, **kwargs) -> None:
    """Create a legend with large bold labels if labeled artists exist."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    defaults = dict(loc="best", frameon=True, prop={"size": 13, "weight": "bold"})
    defaults.update(kwargs)
    ax.legend(**defaults)


def style_colorbar(cbar: matplotlib.colorbar.Colorbar, label: str = "Time [s]") -> None:
    cbar.set_label(label, fontsize=16, fontweight="bold", labelpad=8)
    cbar.ax.tick_params(labelsize=14, width=2.0, length=5.0)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontweight("bold")


# ---------------------------------------------------------------------------
# Loading, Config & Time Alignment Utilities
# ---------------------------------------------------------------------------

def load_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        return df if not df.empty else None
    except Exception as exc:
        print(f"[WARN] Could not read {path.name}: {exc}")
        return None


def load_blend_config(log_dir: Path, config_path: Path | None) -> dict[str, float]:
    """Read blending/tolerance thresholds from ibvs_blend.yaml when available."""
    params = dict(DEFAULT_BLEND_PARAMS)
    candidates = []
    if config_path is not None:
        candidates.append(config_path)
    candidates.extend([log_dir / "ibvs_blend.yaml", Path("ibvs_blend.yaml")])

    chosen = next((p for p in candidates if p.is_file()), None)
    if chosen is None or yaml is None:
        return params

    try:
        doc = yaml.safe_load(chosen.read_text()) or {}
        blending = doc.get("blending", {}) or {}
        ibvs_ctrl = doc.get("ibvs_control", {}) or {}
        online_jac = doc.get("online_jacobian_update", {}) or {}
        for key in (
            "arrival_near_sec",
            "arrival_far_sec",
            "time_weight_min",
            "il_max_weight",
            "min_cosine_similarity",
        ):
            if key in blending and blending[key] is not None:
                params[key] = float(blending[key])
        if ibvs_ctrl.get("tolerance_px") is not None:
            params["tolerance_px"] = float(ibvs_ctrl["tolerance_px"])
        if online_jac.get("max_residual_px") is not None:
            params["max_residual_px"] = float(online_jac["max_residual_px"])
        print(f"Loaded reference parameters from {chosen}")
    except Exception as exc:
        print(f"[WARN] Failed to parse {chosen}: {exc}; using defaults.")
    return params


def to_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def parse_json_array(value) -> np.ndarray | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        arr = np.asarray(json.loads(str(value)), dtype=float)
        return arr if arr.size > 0 and np.isfinite(arr).all() else None
    except (ValueError, TypeError):
        return None


def extract_time_col(df: pd.DataFrame) -> np.ndarray:
    """Return raw nanosecond timestamps from the best available column."""
    for col in ("stamp_ns", "time_ns", "receive_ns"):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            valid = vals[np.isfinite(vals) & (vals > 0)]
            if valid.size > 0:
                return vals
    raise ValueError("No valid nanosecond timestamp column found")


def find_global_t0(datasets: dict[str, pd.DataFrame | None]) -> float:
    candidates = []
    for df in datasets.values():
        if df is None:
            continue
        try:
            vals = extract_time_col(df)
            valid = vals[np.isfinite(vals) & (vals > 0)]
            if valid.size > 0:
                candidates.append(float(np.min(valid)))
        except ValueError:
            pass
    return min(candidates) if candidates else 0.0


def add_relative_time(df: pd.DataFrame | None, t0_ns: float) -> pd.DataFrame | None:
    if df is None:
        return None
    out = df.copy()
    vals = extract_time_col(out)
    out["t_sec"] = (vals - t0_ns) * 1e-9
    return out.sort_values("t_sec").reset_index(drop=True)


def infer_active_window(
    diag_df: pd.DataFrame | None,
    ibvs_raw_df: pd.DataFrame | None,
    pad_sec: float = 0.8,
) -> tuple[float, float] | None:
    """Detect the ACTIVE IBVS+IL blending interval."""
    times: list[float] = []
    if diag_df is not None and "phase" in diag_df.columns:
        act = diag_df[
            (diag_df["phase"] == "ACTIVE")
            | diag_df["control_mode"].isin(["BLENDED", "IBVS_ONLY"])
        ]
        if not act.empty:
            times.extend([float(act["t_sec"].min()), float(act["t_sec"].max())])
    if not times and ibvs_raw_df is not None and not ibvs_raw_df.empty:
        times.extend([float(ibvs_raw_df["t_sec"].min()), float(ibvs_raw_df["t_sec"].max())])
    if not times:
        return None
    return max(0.0, min(times) - pad_sec), max(times) + pad_sec


def infer_session_window(
    diag_df: pd.DataFrame | None,
    pad_sec: float = 1.5,
) -> tuple[float, float] | None:
    """Detect the control session from PRE_ENABLE/ARMED through STOPPING."""
    if diag_df is None or "phase" not in diag_df.columns:
        return None
    non_idle = diag_df[diag_df["phase"].isin(["PRE_ENABLE", "ARMED", "ACTIVE", "STOPPING"])]
    if non_idle.empty:
        return None
    return max(0.0, float(non_idle["t_sec"].min()) - pad_sec), float(non_idle["t_sec"].max()) + pad_sec


def clip_window(
    df: pd.DataFrame | None, window: tuple[float, float] | None
) -> pd.DataFrame | None:
    if df is None or window is None or "t_sec" not in df.columns:
        return df
    lo, hi = window
    clipped = df[(df["t_sec"] >= lo) & (df["t_sec"] <= hi)]
    return clipped if not clipped.empty else None


def shade_state_spans(
    ax: plt.Axes,
    diag_df: pd.DataFrame | None,
    column: str,
    state_value: str,
    color: str,
    alpha: float = 0.16,
    label: str | None = None,
) -> None:
    """Shade time spans where ``diag_df[column] == state_value``."""
    if diag_df is None or column not in diag_df.columns or diag_df.empty:
        return
    times = diag_df["t_sec"].to_numpy(dtype=float)
    mask = (diag_df[column].astype(str) == state_value).to_numpy()
    if not mask.any():
        return
    diffs = np.diff(times)
    pos_diffs = diffs[diffs > 0]
    half_dt = 0.5 * float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.03

    in_span = False
    start = times[0]
    labeled = False
    for i, flag in enumerate(mask):
        if flag and not in_span:
            start = times[i]
            in_span = True
        elif not flag and in_span:
            end = times[i - 1]
            span_lo = start - half_dt if start == end else start - 0.35 * half_dt
            span_hi = end + half_dt if start == end else end + 0.35 * half_dt
            ax.axvspan(
                span_lo,
                span_hi,
                color=color,
                alpha=alpha,
                label=label if (label and not labeled) else None,
            )
            labeled = True
            in_span = False
    if in_span:
        end = times[-1]
        ax.axvspan(
            start - half_dt if start == end else start - 0.35 * half_dt,
            end + half_dt,
            color=color,
            alpha=alpha,
            label=label if (label and not labeled) else None,
        )


def compute_w_time_curve(
    arrival_sec: np.ndarray,
    arrival_near_sec: float,
    arrival_far_sec: float,
    time_weight_min: float,
) -> np.ndarray:
    """Exact cubic smoothstep matching ``motion_blending.MotionBlender._compute_time_weight``."""
    span = arrival_far_sec - arrival_near_sec
    u = np.clip((arrival_far_sec - arrival_sec) / span, 0.0, 1.0)
    smooth = 3.0 * u * u - 2.0 * u * u * u
    return time_weight_min + (1.0 - time_weight_min) * smooth


def quat_to_rpy_deg(qw: np.ndarray, qx: np.ndarray, qy: np.ndarray, qz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert quaternion arrays (w, x, y, z) to unwrapped Roll, Pitch, Yaw [deg] (ZYX)."""
    norms = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    safe = np.where(norms > 1e-12, norms, 1.0)
    w, x, y, z = qw / safe, qx / safe, qy / safe, qz / safe

    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    return (
        np.degrees(np.unwrap(roll)),
        np.degrees(np.unwrap(pitch)),
        np.degrees(np.unwrap(yaw)),
    )


def enforce_quat_continuity(qw: np.ndarray, qx: np.ndarray, qy: np.ndarray, qz: np.ndarray) -> np.ndarray:
    """Normalize and align quaternion signs to prevent q / -q discontinuities."""
    q = np.column_stack([qw, qx, qy, qz]).astype(float)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(norms > 1e-12, norms, 1.0)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0.0:
            q[i] = -q[i]
    return q


# ---------------------------------------------------------------------------
# Figure 1: Blending Weights, Arrival Time, Motion Similarity & Velocity Norms
# ---------------------------------------------------------------------------

def plot_blending_weights_and_similarity(
    diag_df: pd.DataFrame,
    params: dict[str, float],
    out_path: Path,
) -> bool:
    if diag_df is None or diag_df.empty:
        print("[SKIP] blend_diagnostics.csv empty in selected window.")
        return False

    fig, axes = plt.subplots(4, 1, figsize=(13, 14.5), sharex=True)
    t = diag_df["t_sec"]

    for ax in axes:
        shade_state_spans(
            ax, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.14,
            label="ACTIVE" if ax is axes[0] else None,
        )
        shade_state_spans(
            ax, diag_df, "control_mode", "HOLD_ZERO", "#ff7f0e", alpha=0.22,
            label="HOLD_ZERO" if ax is axes[0] else None,
        )

    # Panel 1: Blending weights
    ax_w = axes[0]
    w_ibvs = pd.to_numeric(diag_df["w_ibvs"], errors="coerce")
    w_il = pd.to_numeric(diag_df["w_il"], errors="coerce")
    w_ibvs_raw = pd.to_numeric(diag_df["w_ibvs_raw"], errors="coerce")
    w_time = pd.to_numeric(diag_df["w_time"], errors="coerce")

    ax_w.plot(t, w_ibvs, color="#1f77b4", marker="o", markersize=5.0, linewidth=2.7, label=r"$w_{\mathrm{IBVS}}$")
    ax_w.plot(t, w_il, color="#d62728", marker="s", markersize=4.5, linewidth=2.5, label=r"$w_{\mathrm{IL}}$")
    ax_w.plot(t, w_ibvs_raw, color="#17becf", linestyle="--", linewidth=2.1, label=r"$w_{\mathrm{IBVS,raw}}$")
    ax_w.plot(t, w_time, color="#2ca02c", linestyle="-.", linewidth=2.3, label=r"$w_{\mathrm{time}}$")
    ax_w.axhline(
        params["time_weight_min"], color="#2ca02c", linestyle=":", linewidth=1.6, alpha=0.85,
        label=rf"$w_{{\min}}={params['time_weight_min']:.2f}$",
    )
    ax_w.axhline(
        params["il_max_weight"], color="#d62728", linestyle=":", linewidth=1.6, alpha=0.85,
        label=rf"$w_{{\mathrm{{IL,max}}}}={params['il_max_weight']:.2f}$",
    )
    ax_w.set_ylim(-0.06, 1.08)
    style_axes(ax_w, ylabel="Weight [-]")
    bold_legend(ax_w, ncol=4, loc="center left", bbox_to_anchor=(0.0, 1.15))

    # Panel 2: Predicted arrival time
    ax_t = axes[1]
    t_arr = pd.to_numeric(diag_df["arrival_time_sec"], errors="coerce")
    if t_arr.notna().any():
        ax_t.plot(t, t_arr, color="#1f77b4", marker="o", markersize=6.0, linewidth=2.6, label=r"$t_{\mathrm{arr}}$")
        ax_t.axhline(
            params["arrival_near_sec"], color="#d62728", linestyle="--", linewidth=1.9,
            label=rf"$t_{{\mathrm{{near}}}}={params['arrival_near_sec']:.2f}$ s",
        )
        ax_t.axhline(
            params["arrival_far_sec"], color="#2ca02c", linestyle="--", linewidth=1.9,
            label=rf"$t_{{\mathrm{{far}}}}={params['arrival_far_sec']:.2f}$ s",
        )
        ymax = max(float(t_arr.max()) * 1.18, params["arrival_far_sec"] * 1.08)
        ax_t.set_ylim(-0.05, ymax)
    style_axes(ax_t, ylabel="Arrival Time [s]")
    bold_legend(ax_t, ncol=3)

    # Panel 3: Motion similarity components
    ax_s = axes[2]
    sim = pd.to_numeric(diag_df["motion_similarity"], errors="coerce")
    dcos = pd.to_numeric(diag_df["direction_cos"], errors="coerce")
    msim = pd.to_numeric(diag_df["magnitude_sim"], errors="coerce")
    space_vals = diag_df["similarity_space"].dropna().unique()
    space_tag = f" ({space_vals[0]})" if len(space_vals) == 1 else ""

    ax_s.plot(t, sim, color="#111111", marker="o", markersize=6.0, linewidth=2.6, label=rf"Similarity{space_tag}")
    if dcos.notna().any():
        ax_s.plot(t, dcos, color="#ff7f0e", marker="s", markersize=5.5, linestyle="--", linewidth=2.2, label="Direction cos")
    if msim.notna().any():
        ax_s.plot(t, msim, color="#9467bd", marker="^", markersize=5.5, linestyle=":", linewidth=2.3, label="Magnitude sim")
    ax_s.axhline(params["min_cosine_similarity"], color="#555555", linestyle="-.", linewidth=1.5, alpha=0.8)
    ax_s.set_ylim(-1.08, 1.12)
    style_axes(ax_s, ylabel="Similarity [-]")
    bold_legend(ax_s, ncol=3)

    # Panel 4: Velocity norms
    ax_v = axes[3]
    for col, label, color, ls in (
        ("ibvs_qdot_norm", r"$\|\dot{q}_{\mathrm{IBVS}}\|_2$", "#1f77b4", "-"),
        ("il_qdot_norm", r"$\|\dot{q}_{\mathrm{IL}}\|_2$", "#d62728", "--"),
        ("blend_qdot_norm", r"$\|\dot{q}_{\mathrm{blend}}\|_2$", "#9467bd", "-."),
        ("cmd_qdot_norm", r"$\|\dot{q}_{\mathrm{cmd}}\|_2$", "#111111", "-"),
    ):
        if col in diag_df.columns:
            vals = pd.to_numeric(diag_df[col], errors="coerce")
            ax_v.plot(t, vals, color=color, linestyle=ls, linewidth=2.4, label=label)

    if "filter_clipped" in diag_df.columns:
        clipped = to_bool_series(diag_df["filter_clipped"])
        if clipped.any():
            ax_v.scatter(
                t[clipped],
                pd.to_numeric(diag_df.loc[clipped, "cmd_qdot_norm"], errors="coerce"),
                color="#d62728",
                marker="x",
                s=95,
                linewidths=2.4,
                zorder=6,
                label="Filter clipped",
            )
    style_axes(ax_v, xlabel="Time [s]", ylabel=r"$\|\dot{q}\|_2$ [rad/s]")
    bold_legend(ax_v, ncol=4)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 2: Blending Law Mapping (Logged Samples vs. Theoretical Curve)
# ---------------------------------------------------------------------------

def plot_blend_mechanism(
    diag_full: pd.DataFrame,
    params: dict[str, float],
    out_path: Path,
) -> bool:
    act = diag_full[
        diag_full["phase"].eq("ACTIVE")
        & pd.to_numeric(diag_full["arrival_time_sec"], errors="coerce").notna()
        & (pd.to_numeric(diag_full["w_time"], errors="coerce") > 0)
    ].copy()
    if act.empty:
        print("[SKIP] No ACTIVE samples with valid arrival_time_sec for blend mechanism plot.")
        return False

    t_arr = pd.to_numeric(act["arrival_time_sec"], errors="coerce").to_numpy()
    w_time = pd.to_numeric(act["w_time"], errors="coerce").to_numpy()
    w_ibvs_raw = pd.to_numeric(act["w_ibvs_raw"], errors="coerce").to_numpy()
    w_ibvs = pd.to_numeric(act["w_ibvs"], errors="coerce").to_numpy()
    sim = pd.to_numeric(act["motion_similarity"], errors="coerce").to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Left: w_time(t_arr) smoothstep vs logged points
    ax_l = axes[0]
    t_grid = np.linspace(0.0, max(params["arrival_far_sec"] * 1.15, float(np.nanmax(t_arr)) * 1.15), 300)
    w_curve = compute_w_time_curve(
        t_grid,
        params["arrival_near_sec"],
        params["arrival_far_sec"],
        params["time_weight_min"],
    )
    ax_l.plot(t_grid, w_curve, color="#2ca02c", linewidth=2.8, label="Smoothstep law")
    ax_l.scatter(
        t_arr, w_time, color="#1f77b4", edgecolor="#111111", s=95, zorder=5,
        linewidths=1.2, label="Logged ACTIVE samples",
    )
    ax_l.axvline(params["arrival_near_sec"], color="#d62728", linestyle="--", linewidth=1.8, label=r"$t_{\mathrm{near}}$")
    ax_l.axvline(params["arrival_far_sec"], color="#555555", linestyle="--", linewidth=1.8, label=r"$t_{\mathrm{far}}$")
    ax_l.set_ylim(max(0.0, params["time_weight_min"] - 0.1), 1.05)
    style_axes(ax_l, xlabel="Arrival Time [s]", ylabel=r"$w_{\mathrm{time}}$ [-]")
    bold_legend(ax_l, loc="lower left")

    # Right: w_ibvs / w_ibvs_raw vs arrival time, colored by motion_similarity
    ax_r = axes[1]
    w_il_bound = np.minimum(params["il_max_weight"], 1.0 - w_curve)
    ax_r.plot(t_grid, w_curve, color="#2ca02c", linestyle="--", linewidth=2.2, label=r"Min $w_{\mathrm{IBVS}}$ (sim=1)")
    ax_r.plot(t_grid, 1.0 - w_il_bound, color="#888888", linestyle=":", linewidth=2.0, label=r"$1 - \min(w_{\mathrm{IL,max}}, 1-w_{\mathrm{time}})$")

    norm = mcolors.Normalize(vmin=0.0, vmax=max(1.0, float(np.nanmax(sim))))
    sc = ax_r.scatter(
        t_arr, w_ibvs_raw, c=sim, cmap=plt.cm.viridis, norm=norm,
        marker="o", s=110, edgecolor="#111111", linewidths=1.2, zorder=5, label=r"$w_{\mathrm{IBVS,raw}}$",
    )
    ax_r.scatter(
        t_arr, w_ibvs, c=sim, cmap=plt.cm.viridis, norm=norm,
        marker="s", s=85, alpha=0.65, edgecolor="#111111", linewidths=1.0, zorder=4, label=r"$w_{\mathrm{IBVS}}$ (LPF)",
    )
    cbar = fig.colorbar(sc, ax=ax_r)
    style_colorbar(cbar, label="Motion Similarity [-]")
    ax_r.set_ylim(max(0.0, params["time_weight_min"] - 0.1), 1.05)
    style_axes(ax_r, xlabel="Arrival Time [s]", ylabel=r"IBVS Weight [-]")
    bold_legend(ax_r, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 3: Racket Pixel Position Convergence & Error
# ---------------------------------------------------------------------------

def plot_pixel_convergence(
    diag_df: pd.DataFrame,
    params: dict[str, float],
    out_path: Path,
) -> bool:
    if diag_df is None or diag_df.empty:
        print("[SKIP] No blend diagnostics available for pixel convergence plot.")
        return False

    fig, axes = plt.subplots(3, 1, figsize=(13, 12.5), sharex=True)
    t = diag_df["t_sec"]

    for ax in axes:
        shade_state_spans(
            ax, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.14,
            label="ACTIVE" if ax is axes[0] else None,
        )

    for ax, cam in zip(axes[:2], CAMERAS):
        u = pd.to_numeric(diag_df[f"{cam}_u"], errors="coerce")
        v = pd.to_numeric(diag_df[f"{cam}_v"], errors="coerce")
        tu = pd.to_numeric(diag_df[f"target_{cam}_u"], errors="coerce")
        tv = pd.to_numeric(diag_df[f"target_{cam}_v"], errors="coerce")

        if u.notna().any():
            ax.plot(t, u, color="#1f77b4", marker="o", markersize=4.5, linewidth=2.6, label=f"{cam} $u$")
        if v.notna().any():
            ax.plot(t, v, color="#d62728", marker="s", markersize=4.5, linewidth=2.6, label=f"{cam} $v$")
        if tu.notna().any():
            ax.plot(t, tu, color="#1f77b4", linestyle="--", linewidth=2.2, alpha=0.9, label=f"{cam} $u^*$")
            ax.scatter(t[tu.notna()], tu[tu.notna()], color="#1f77b4", marker="*", s=155, zorder=6)
        if tv.notna().any():
            ax.plot(t, tv, color="#d62728", linestyle="--", linewidth=2.2, alpha=0.9, label=f"{cam} $v^*$")
            ax.scatter(t[tv.notna()], tv[tv.notna()], color="#d62728", marker="*", s=155, zorder=6)

        style_axes(ax, ylabel=f"{cam} Pixel [px]")
        bold_legend(ax, ncol=3)

    ax_err = axes[2]
    for col, label, color, ls, mk in (
        ("cam1_error_px", r"cam1 $\|e\|_2$", "#1f77b4", "-", "o"),
        ("cam2_error_px", r"cam2 $\|e\|_2$", "#d62728", "--", "s"),
        ("error_px", r"Controller $\|e\|_2$", "#111111", ":", "^"),
    ):
        vals = pd.to_numeric(diag_df[col], errors="coerce")
        if vals.notna().any():
            ax_err.plot(t, vals, color=color, linestyle=ls, marker=mk, markersize=6.0, linewidth=2.5, label=label)

    ax_err.axhline(
        params["tolerance_px"], color="#2ca02c", linestyle="--", linewidth=2.0,
        label=rf"Tolerance ({params['tolerance_px']:.1f} px)",
    )
    ax_err.set_ylim(bottom=0.0)
    style_axes(ax_err, xlabel="Time [s]", ylabel="Pixel Error [px]")
    bold_legend(ax_err, ncol=4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 4: 2D Image-Plane Racket Trajectory
# ---------------------------------------------------------------------------

def plot_racket_pixel_trajectory_2d(
    diag_df: pd.DataFrame,
    out_path: Path,
) -> bool:
    if diag_df is None or diag_df.empty:
        return False
    has_any = any(
        pd.to_numeric(diag_df[f"{cam}_u"], errors="coerce").notna().any()
        and pd.to_numeric(diag_df[f"{cam}_v"], errors="coerce").notna().any()
        for cam in CAMERAS
    )
    if not has_any:
        print("[SKIP] No valid racket pixel observations for 2D trajectory plot.")
        return False

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    t_all = diag_df["t_sec"].to_numpy(dtype=float)
    norm = mcolors.Normalize(vmin=float(np.nanmin(t_all)), vmax=float(np.nanmax(t_all)))

    for ax, cam in zip(axes, CAMERAS):
        u = pd.to_numeric(diag_df[f"{cam}_u"], errors="coerce").to_numpy()
        v = pd.to_numeric(diag_df[f"{cam}_v"], errors="coerce").to_numpy()
        tu = pd.to_numeric(diag_df[f"target_{cam}_u"], errors="coerce").to_numpy()
        tv = pd.to_numeric(diag_df[f"target_{cam}_v"], errors="coerce").to_numpy()
        valid = np.isfinite(u) & np.isfinite(v)

        if valid.any():
            ax.plot(u[valid], v[valid], color="#777777", linewidth=1.8, alpha=0.65, zorder=2)
            sc = ax.scatter(
                u[valid], v[valid], c=t_all[valid], cmap=plt.cm.viridis, norm=norm,
                s=70, edgecolor="#111111", linewidths=0.7, zorder=3, label=f"{cam} racket",
            )
            ax.scatter(
                u[valid][0], v[valid][0], color="#2ca02c", marker="o", s=165,
                edgecolor="#111111", linewidths=1.6, zorder=5, label="Start",
            )
            ax.scatter(
                u[valid][-1], v[valid][-1], color="#ff7f0e", marker="D", s=155,
                edgecolor="#111111", linewidths=1.6, zorder=5, label="End",
            )
            cbar = fig.colorbar(sc, ax=ax)
            style_colorbar(cbar, label="Time [s]")

        tvalid = np.isfinite(tu) & np.isfinite(tv)
        if tvalid.any():
            uniq = np.unique(np.round(np.column_stack([tu[tvalid], tv[tvalid]]), 2), axis=0)
            ax.scatter(
                uniq[:, 0], uniq[:, 1], color="#d62728", marker="*", s=320,
                edgecolor="#111111", linewidths=1.2, zorder=6, label=f"{cam} target*",
            )

        ax.invert_yaxis()
        style_axes(ax, xlabel=f"{cam} $u$ [px]", ylabel=f"{cam} $v$ [px]")
        bold_legend(ax, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 5: Estimated Parameters (Online RLS Jacobian Estimator)
# ---------------------------------------------------------------------------

def plot_estimated_parameters(
    diag_df: pd.DataFrame,
    params: dict[str, float],
    out_path: Path,
    *,
    show_residual_limit: bool = False,
) -> bool:
    if diag_df is None or diag_df.empty:
        print("[SKIP] No blend diagnostics available for estimated parameters plot.")
        return False

    required = {
        "online_jacobian_updates",
        "online_jacobian_rejected",
        "online_jacobian_residual_px",
        "cam1_jac_samples",
        "cam2_jac_samples",
    }
    if not required.issubset(diag_df.columns):
        print("[SKIP] blend_diagnostics.csv missing online Jacobian columns.")
        return False

    fig, axes = plt.subplots(3, 1, figsize=(13, 12.2), sharex=True)
    t = diag_df["t_sec"]

    for ax in axes:
        shade_state_spans(
            ax, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.16,
            label="ACTIVE" if ax is axes[0] else None,
        )

    # Row 1: Accepted RLS updates & per-camera Jacobian sample counts
    ax_u = axes[0]
    ax_u.plot(
        t, pd.to_numeric(diag_df["cam1_jac_samples"], errors="coerce"),
        color="#1f77b4", linewidth=2.6, label="cam1 samples",
    )
    ax_u.plot(
        t, pd.to_numeric(diag_df["cam2_jac_samples"], errors="coerce"),
        color="#d62728", linewidth=2.6, label="cam2 samples",
    )
    ax_u.plot(
        t, pd.to_numeric(diag_df["online_jacobian_updates"], errors="coerce"),
        color="#111111", linestyle="--", linewidth=2.6, label="Online updates",
    )
    style_axes(ax_u, ylabel="Sample / Update Count")
    bold_legend(ax_u, ncol=2)

    # Row 2: Rejected updates (left axis) & jacobian_ready flag (right axis)
    ax_r = axes[1]
    rej = pd.to_numeric(diag_df["online_jacobian_rejected"], errors="coerce")
    ax_r.step(t, rej, where="post", color="#d62728", linewidth=2.7, label="Rejected updates")
    ax_r.set_ylim(-0.15, max(1.5, float(rej.max()) * 1.25 if rej.notna().any() else 1.5))
    style_axes(ax_r, ylabel="Rejected Count")

    if "jacobian_ready" in diag_df.columns:
        ax_ready = ax_r.twinx()
        ready = to_bool_series(diag_df["jacobian_ready"]).astype(float)
        ax_ready.step(
            t, ready, where="post", color="#2ca02c", linestyle=":", linewidth=2.2, label="Jacobian ready",
        )
        ax_ready.set_ylim(-0.15, 1.25)
        ax_ready.set_yticks([0.0, 1.0])
        ax_ready.set_yticklabels(["False", "True"])
        style_axes(ax_ready, ylabel="Ready", is_right_axis=True)
        h1, l1 = ax_r.get_legend_handles_labels()
        h2, l2 = ax_ready.get_legend_handles_labels()
        ax_r.legend(h1 + h2, l1 + l2, loc="best", frameon=True, prop={"size": 13, "weight": "bold"})
    else:
        bold_legend(ax_r)

    # Row 3: Innovation residual ||ds - J*dq||_2 [px]
    ax_res = axes[2]
    res = pd.to_numeric(diag_df["online_jacobian_residual_px"], errors="coerce")
    valid = res.notna()
    if valid.any():
        ax_res.plot(t[valid], res[valid], color="#9467bd", linewidth=2.0, alpha=0.8, label="Innovation residual")
        ax_res.scatter(t[valid], res[valid], color="#9467bd", s=22, alpha=0.75)
        if show_residual_limit or float(res[valid].max()) > 0.5 * params["max_residual_px"]:
            ax_res.axhline(
                params["max_residual_px"], color="#d62728", linestyle="--", linewidth=2.0,
                label=rf"Reject limit ({params['max_residual_px']:.1f} px)",
            )
    ax_res.set_ylim(bottom=0.0)
    style_axes(ax_res, xlabel="Time [s]", ylabel="Residual [px]")
    bold_legend(ax_res, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


def plot_trajectory_parameters_optional(
    ap_df: pd.DataFrame,
    diag_df: pd.DataFrame | None,
    out_path: Path,
) -> bool:
    """Optional plot for fitted trajectory coefficients if adaptive_prediction.csv exists."""
    if "model_kind" not in ap_df.columns:
        return False
    fitted = ap_df[ap_df["model_kind"].notna()].copy()
    if fitted.empty:
        return False

    records = []
    for _, row in fitted.iterrows():
        coeffs = parse_json_array(row.get("coefficients"))
        origin = parse_json_array(row.get("origin"))
        scale = parse_json_array(row.get("scale"))
        if coeffs is None:
            continue
        rec = {
            "t_sec": float(row["t_sec"]),
            "camera": str(row["camera"]),
            "accepted": int(row.get("target_accepted", 0)) == 1,
            "p0": float(coeffs[0]) if len(coeffs) >= 1 else np.nan,
            "p1": float(coeffs[1]) if len(coeffs) >= 2 else np.nan,
            "p2": float(coeffs[2]) if len(coeffs) >= 3 else np.nan,
            "phys_A": np.nan,
        }
        if str(row["model_kind"]) == "parabolic" and len(coeffs) == 3 and origin is not None and scale is not None:
            su, sv = float(scale[0]), float(scale[1])
            if su > 0.0 and sv > 0.0:
                rec["phys_A"] = float(coeffs[0] * sv / (su * su))
        records.append(rec)

    if not records:
        return False

    pdf = pd.DataFrame(records).sort_values("t_sec")
    fig, axes = plt.subplots(4, 1, figsize=(13, 13.5), sharex=True)
    specs = [
        ("p0", r"Norm. $a$"),
        ("p1", r"Norm. $b$"),
        ("p2", r"Norm. $c$"),
        ("phys_A", r"Curvature $A$ [px$^{-1}$]"),
    ]
    cam_styles = {"cam1": ("#1f77b4", "o"), "cam2": ("#d62728", "s")}

    for ax, (col, ylabel) in zip(axes, specs):
        shade_state_spans(ax, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.14)
        for cam in CAMERAS:
            sub = pdf[pdf["camera"] == cam]
            if sub.empty:
                continue
            color, marker = cam_styles[cam]
            rej = sub[~sub["accepted"] & sub[col].notna()]
            acc = sub[sub["accepted"] & sub[col].notna()]
            if not rej.empty:
                ax.scatter(rej["t_sec"], rej[col], facecolors="none", edgecolors=color, marker=marker, s=60, linewidths=1.8, alpha=0.55, label=f"{cam} (rejected)")
            if not acc.empty:
                ax.plot(acc["t_sec"], acc[col], color=color, marker=marker, markersize=7.5, linewidth=2.4, label=f"{cam} (accepted)")
        style_axes(ax, ylabel=ylabel)
        if ax is axes[0]:
            bold_legend(ax, ncol=2)

    style_axes(axes[-1], xlabel="Time [s]")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 6: Joint Angle & Velocity Transition
# ---------------------------------------------------------------------------

def plot_joint_transition(
    joint_df: pd.DataFrame | None,
    qdot_cmd_df: pd.DataFrame | None,
    diag_df: pd.DataFrame | None,
    out_path: Path,
    *,
    use_degrees: bool = False,
) -> bool:
    if joint_df is None or joint_df.empty:
        print("[SKIP] joint_transition.csv not available.")
        return False

    q_cols = [f"q{i + 1}_rad" for i in range(6)]
    qd_cols = [f"qd{i + 1}_rad_s" for i in range(6)]
    if not set(q_cols).issubset(joint_df.columns):
        print("[SKIP] joint_transition.csv missing q1_rad..q6_rad.")
        return False

    has_qd = set(qd_cols).issubset(joint_df.columns) and joint_df[qd_cols].notna().any().any()
    scale = (180.0 / np.pi) if use_degrees else 1.0
    pos_unit = "deg" if use_degrees else "rad"
    vel_unit = "deg/s" if use_degrees else "rad/s"

    n_rows = 2 if (has_qd or qdot_cmd_df is not None) else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(13, 5.4 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    ax_q = axes[0]
    shade_state_spans(ax_q, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.16, label="ACTIVE")
    for i, col in enumerate(q_cols):
        ax_q.plot(
            joint_df["t_sec"],
            pd.to_numeric(joint_df[col], errors="coerce") * scale,
            color=JOINT_COLORS[i],
            linewidth=2.5,
            label=rf"$q_{i + 1}$",
        )
    style_axes(ax_q, ylabel=f"Joint Angle [{pos_unit}]")
    bold_legend(ax_q, ncol=4)

    if n_rows == 2:
        ax_qd = axes[1]
        shade_state_spans(ax_qd, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.16)
        if has_qd:
            for i, col in enumerate(qd_cols):
                ax_qd.plot(
                    joint_df["t_sec"],
                    pd.to_numeric(joint_df[col], errors="coerce") * scale,
                    color=JOINT_COLORS[i],
                    linewidth=2.3,
                    label=rf"$\dot{{q}}_{i + 1}$",
                )
        if qdot_cmd_df is not None and not qdot_cmd_df.empty:
            for i in range(6):
                cmd_col = f"qdot_cmd{i + 1}_rad_s"
                if cmd_col in qdot_cmd_df.columns:
                    ax_qd.plot(
                        qdot_cmd_df["t_sec"],
                        pd.to_numeric(qdot_cmd_df[cmd_col], errors="coerce") * scale,
                        color=JOINT_COLORS[i],
                        linestyle="--",
                        linewidth=1.9,
                        alpha=0.85,
                        label=rf"$\dot{{q}}_{{{i + 1},\mathrm{{cmd}}}}$" if not has_qd else None,
                    )
        style_axes(ax_qd, xlabel="Time [s]", ylabel=f"Joint Velocity [{vel_unit}]")
        bold_legend(ax_qd, ncol=3)
    else:
        style_axes(ax_q, xlabel="Time [s]")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 7: Per-Joint Velocity Source Comparison (IL vs IBVS vs Command)
# ---------------------------------------------------------------------------

def plot_qdot_sources(
    il_raw_df: pd.DataFrame | None,
    ibvs_raw_df: pd.DataFrame | None,
    cmd_df: pd.DataFrame | None,
    diag_df: pd.DataFrame | None,
    out_path: Path,
) -> bool:
    if all(df is None or df.empty for df in (il_raw_df, ibvs_raw_df, cmd_df)):
        print("[SKIP] No qdot source logs available.")
        return False

    fig, axes = plt.subplots(3, 2, figsize=(15, 11.5), sharex=True)
    for idx, ax in enumerate(axes.flat):
        shade_state_spans(ax, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.14, label="ACTIVE" if idx == 0 else None)
        if il_raw_df is not None and f"learned_qdot{idx + 1}_rad_s" in il_raw_df.columns:
            ax.plot(
                il_raw_df["t_sec"],
                pd.to_numeric(il_raw_df[f"learned_qdot{idx + 1}_rad_s"], errors="coerce"),
                color="#d62728", linestyle="--", linewidth=2.2, alpha=0.9, label="IL raw",
            )
        if ibvs_raw_df is not None and f"ibvs_qdot{idx + 1}_rad_s" in ibvs_raw_df.columns:
            ax.plot(
                ibvs_raw_df["t_sec"],
                pd.to_numeric(ibvs_raw_df[f"ibvs_qdot{idx + 1}_rad_s"], errors="coerce"),
                color="#1f77b4", marker="o", markersize=4.5, linewidth=2.5, label="IBVS raw",
            )
        if cmd_df is not None and f"qdot_cmd{idx + 1}_rad_s" in cmd_df.columns:
            ax.plot(
                cmd_df["t_sec"],
                pd.to_numeric(cmd_df[f"qdot_cmd{idx + 1}_rad_s"], errors="coerce"),
                color="#111111", linewidth=2.4, label="Filtered cmd",
            )
        ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.2, alpha=0.7)
        style_axes(
            ax,
            xlabel="Time [s]" if idx >= 4 else None,
            ylabel=rf"$\dot{{q}}_{idx + 1}$ [rad/s]",
        )
        if idx == 0:
            bold_legend(ax, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 8: Robot End-Effector Pose Transition (Position + Orientation)
# ---------------------------------------------------------------------------

def plot_ee_pose_transition(
    pose_df: pd.DataFrame | None,
    diag_df: pd.DataFrame | None,
    out_path: Path,
    *,
    orientation_mode: str = "rpy",
) -> bool:
    if pose_df is None or pose_df.empty or not {"x_m", "y_m", "z_m"}.issubset(pose_df.columns):
        print("[SKIP] ee_pose_transition.csv not available.")
        return False

    has_quat = {"qw", "qx", "qy", "qz"}.issubset(pose_df.columns)
    n_rows = 2 if has_quat else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(13, 5.4 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    t = pose_df["t_sec"]

    # Panel 1: Cartesian position
    ax_p = axes[0]
    shade_state_spans(ax_p, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.16, label="ACTIVE")
    for col, label, color in (
        ("x_m", "X [m]", "#1f77b4"),
        ("y_m", "Y [m]", "#d62728"),
        ("z_m", "Z [m]", "#2ca02c"),
    ):
        ax_p.plot(t, pd.to_numeric(pose_df[col], errors="coerce"), color=color, linewidth=2.6, label=label)
    style_axes(ax_p, ylabel="EE Position [m]", xlabel="Time [s]" if n_rows == 1 else None)
    bold_legend(ax_p, ncol=4)

    # Panel 2: Orientation
    if has_quat:
        ax_o = axes[1]
        shade_state_spans(ax_o, diag_df, "phase", "ACTIVE", "#2ca02c", alpha=0.16)
        qw = pd.to_numeric(pose_df["qw"], errors="coerce").to_numpy()
        qx = pd.to_numeric(pose_df["qx"], errors="coerce").to_numpy()
        qy = pd.to_numeric(pose_df["qy"], errors="coerce").to_numpy()
        qz = pd.to_numeric(pose_df["qz"], errors="coerce").to_numpy()
        valid = np.isfinite(qw) & np.isfinite(qx) & np.isfinite(qy) & np.isfinite(qz)
        tv = t.to_numpy()[valid]

        if orientation_mode == "quat":
            qc = enforce_quat_continuity(qw[valid], qx[valid], qy[valid], qz[valid])
            for k, (lbl, col) in enumerate((("qw", "#111111"), ("qx", "#1f77b4"), ("qy", "#d62728"), ("qz", "#2ca02c"))):
                ax_o.plot(tv, qc[:, k], color=col, linewidth=2.5, label=lbl)
            style_axes(ax_o, xlabel="Time [s]", ylabel="Quaternion [-]")
            bold_legend(ax_o, ncol=4)
        else:
            roll, pitch, yaw = quat_to_rpy_deg(qw[valid], qx[valid], qy[valid], qz[valid])
            ax_o.plot(tv, roll, color="#1f77b4", linewidth=2.5, label="Roll [deg]")
            ax_o.plot(tv, pitch, color="#d62728", linewidth=2.5, label="Pitch [deg]")
            ax_o.plot(tv, yaw, color="#2ca02c", linewidth=2.5, label="Yaw [deg]")
            style_axes(ax_o, xlabel="Time [s]", ylabel="EE Orientation [deg]")
            bold_legend(ax_o, ncol=3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


def plot_ee_trajectory_3d(
    pose_df: pd.DataFrame | None,
    diag_df: pd.DataFrame | None,
    out_path: Path,
) -> bool:
    if pose_df is None or pose_df.empty or not {"x_m", "y_m", "z_m"}.issubset(pose_df.columns):
        return False

    x = pd.to_numeric(pose_df["x_m"], errors="coerce").to_numpy()
    y = pd.to_numeric(pose_df["y_m"], errors="coerce").to_numpy()
    z = pd.to_numeric(pose_df["z_m"], errors="coerce").to_numpy()
    t = pose_df["t_sec"].to_numpy()
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if not valid.any():
        return False

    fig = plt.figure(figsize=(10.5, 8.2))
    ax = fig.add_subplot(111, projection="3d")
    norm = mcolors.Normalize(vmin=float(t[valid].min()), vmax=float(t[valid].max()))

    ax.plot(x[valid], y[valid], z[valid], color="#777777", linewidth=1.6, alpha=0.55)
    sc = ax.scatter(
        x[valid], y[valid], z[valid], c=t[valid], cmap=plt.cm.viridis, norm=norm,
        s=14, alpha=0.75, label="EE path",
    )

    if diag_df is not None and "phase" in diag_df.columns:
        act = diag_df[diag_df["phase"] == "ACTIVE"]
        if not act.empty:
            t_lo, t_hi = float(act["t_sec"].min()), float(act["t_sec"].max())
            amask = valid & (t >= t_lo) & (t <= t_hi)
            if amask.any():
                ax.plot(
                    x[amask], y[amask], z[amask], color="#d62728", linewidth=4.2,
                    zorder=6, label="ACTIVE blend span",
                )

    ax.scatter(x[valid][0], y[valid][0], z[valid][0], color="#2ca02c", s=130, edgecolor="#111111", label="Start")
    ax.scatter(x[valid][-1], y[valid][-1], z[valid][-1], color="#ff7f0e", marker="D", s=120, edgecolor="#111111", label="End")

    ax.set_xlabel("X [m]", fontsize=16, fontweight="bold", labelpad=10)
    ax.set_ylabel("Y [m]", fontsize=16, fontweight="bold", labelpad=10)
    ax.set_zlabel("Z [m]", fontsize=16, fontweight="bold", labelpad=10)
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.tick_params(axis="z", which="major", labelsize=13)
    for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + list(ax.get_zticklabels()):
        lbl.set_fontweight("bold")

    cbar = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.10)
    style_colorbar(cbar, label="Time [s]")
    bold_legend(ax, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate and plot hybrid IBVS + IL blending runtime logs."
    )
    parser.add_argument(
        "log_dir",
        nargs="?",
        default="/workspace/outputs/ibvs_blend_runtime",
        help="Directory containing logged CSV files.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to ibvs_blend.yaml for reference threshold lines.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for figures (default: <log_dir>/evaluation_plots).",
    )
    parser.add_argument(
        "--format",
        choices=("png", "pdf"),
        default="png",
        help="Output image format (default: png).",
    )
    parser.add_argument(
        "--full-range",
        action="store_true",
        help="Plot the full recording for all figures.",
    )
    parser.add_argument(
        "--zoom-all",
        action="store_true",
        help="Apply the active blending time window to parameter/joint/EE plots too.",
    )
    parser.add_argument("--t-start", type=float, default=None, help="Manual start time [s].")
    parser.add_argument("--t-end", type=float, default=None, help="Manual end time [s].")
    parser.add_argument(
        "--pad-sec",
        type=float,
        default=0.8,
        help="Margin [s] around the auto-detected ACTIVE window (default: 0.8).",
    )
    parser.add_argument(
        "--deg",
        action="store_true",
        help="Plot joint angles and velocities in degrees / deg/s instead of radians.",
    )
    parser.add_argument(
        "--orientation",
        choices=("rpy", "quat"),
        default="rpy",
        help="End-effector orientation representation (default: rpy).",
    )
    parser.add_argument(
        "--show-residual-limit",
        action="store_true",
        help="Always draw max_residual_px line on the Jacobian residual panel.",
    )
    args = parser.parse_args()

    configure_plot_style()
    log_dir = Path(args.log_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (log_dir / "evaluation_plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config).resolve() if args.config else None
    params = load_blend_config(log_dir, config_path)

    raw_datasets = {
        "blend_diagnostics": load_csv_if_exists(log_dir / "blend_diagnostics.csv"),
        "joint_transition": load_csv_if_exists(log_dir / "joint_transition.csv"),
        "ee_pose_transition": load_csv_if_exists(log_dir / "ee_pose_transition.csv"),
        "qdot_cmd_transition": load_csv_if_exists(log_dir / "qdot_cmd_transition.csv"),
        "learned_qdot_raw": load_csv_if_exists(log_dir / "learned_qdot_raw.csv"),
        "ibvs_qdot_raw": load_csv_if_exists(log_dir / "ibvs_qdot_raw.csv"),
        "adaptive_prediction": load_csv_if_exists(log_dir / "adaptive_prediction.csv"),
    }
    found = [k for k, v in raw_datasets.items() if v is not None]
    print(f"Loaded logs from {log_dir}: {found}")
    if not found:
        raise SystemExit(f"No CSV logs found in {log_dir}")

    t0_ns = find_global_t0(raw_datasets)
    ds = {k: add_relative_time(v, t0_ns) for k, v in raw_datasets.items()}

    all_max = max(float(df["t_sec"].max()) for df in ds.values() if df is not None)
    if args.t_start is not None or args.t_end is not None:
        manual_win = (
            args.t_start if args.t_start is not None else 0.0,
            args.t_end if args.t_end is not None else all_max,
        )
        blend_win = manual_win
        session_win = manual_win
    elif args.full_range:
        blend_win = None
        session_win = None
    else:
        blend_win = infer_active_window(
            ds["blend_diagnostics"], ds["ibvs_qdot_raw"], pad_sec=args.pad_sec
        )
        session_win = blend_win if args.zoom_all else infer_session_window(ds["blend_diagnostics"])

    if blend_win is not None:
        print(f"Active blend window: [{blend_win[0]:.2f}s, {blend_win[1]:.2f}s]")
    if session_win is not None:
        print(f"Session window:      [{session_win[0]:.2f}s, {session_win[1]:.2f}s]")

    diag_full = ds["blend_diagnostics"]
    diag_blend = clip_window(diag_full, blend_win)
    diag_session = clip_window(diag_full, session_win)
    ext = args.format

    if diag_full is not None:
        plot_blending_weights_and_similarity(
            diag_blend, params, out_dir / f"fig_blending_weights_and_similarity.{ext}"
        )
        plot_blend_mechanism(
            diag_full, params, out_dir / f"fig_blend_mechanism.{ext}"
        )
        plot_pixel_convergence(
            diag_blend, params, out_dir / f"fig_pixel_convergence.{ext}"
        )
        plot_racket_pixel_trajectory_2d(
            diag_blend, out_dir / f"fig_racket_pixel_trajectory_2d.{ext}"
        )
        plot_estimated_parameters(
            diag_session,
            params,
            out_dir / f"fig_estimated_parameters.{ext}",
            show_residual_limit=args.show_residual_limit,
        )

    if ds["adaptive_prediction"] is not None:
        plot_trajectory_parameters_optional(
            clip_window(ds["adaptive_prediction"], session_win),
            diag_session,
            out_dir / f"fig_trajectory_parameters.{ext}",
        )

    plot_joint_transition(
        joint_df=clip_window(ds["joint_transition"], session_win),
        qdot_cmd_df=clip_window(ds["qdot_cmd_transition"], session_win),
        diag_df=diag_session,
        out_path=out_dir / f"fig_joint_transition.{ext}",
        use_degrees=args.deg,
    )

    plot_qdot_sources(
        il_raw_df=clip_window(ds["learned_qdot_raw"], blend_win),
        ibvs_raw_df=clip_window(ds["ibvs_qdot_raw"], blend_win),
        cmd_df=clip_window(ds["qdot_cmd_transition"], blend_win),
        diag_df=diag_blend,
        out_path=out_dir / f"fig_qdot_sources.{ext}",
    )

    plot_ee_pose_transition(
        pose_df=clip_window(ds["ee_pose_transition"], session_win),
        diag_df=diag_session,
        out_path=out_dir / f"fig_ee_pose_transition.{ext}",
        orientation_mode=args.orientation,
    )

    plot_ee_trajectory_3d(
        pose_df=clip_window(ds["ee_pose_transition"], session_win),
        diag_df=diag_session,
        out_path=out_dir / f"fig_ee_trajectory_3d.{ext}",
    )


if __name__ == "__main__":
    main()