#!/usr/bin/env python3
"""Evaluation and visualization suite for IBVS hitting and target-reaching logs.

Reads logged CSV files from `/workspace/outputs/ibvs_runtime` (or a user-supplied
directory) and produces publication-ready figures with large, bold typography and
no titles:
  1. `fig_estimated_parameters.png`
       Transition of fitted trajectory parameters (normalized coefficients &
       physical pixel curvature) per camera from `adaptive_prediction.csv`.
  2. `fig_estimated_target.png`
       Transition of estimated adaptive target coordinates (u*, v*) and
       predicted time-to-target per camera from `adaptive_prediction.csv`.
  3. `fig_pixel_tracking_and_error.png`
       End-effector (racket) pixel position vs. adaptive target position and
       Euclidean pixel error over time (uses `hit_diagnostics.csv` or
       `target_reach_diagnostics.csv` when available, and automatically falls
       back to aligning `tracking.csv` + `adaptive_prediction.csv`).
  4. `fig_joint_transition.png`
       6-DOF robot joint angles (rad) and joint velocities (rad/s) from
       `joint_transition.csv` (overlays commanded velocities from
       `qdot_cmd_transition.csv` when available).
  5. `fig_ee_pose_transition.png`
       3D end-effector Cartesian position (x, y, z) from `ee_pose_transition.csv`.

Usage:
  python3 evaluate_ibvs_hit.py
  python3 evaluate_ibvs_hit.py /workspace/outputs/ibvs_runtime --out-dir ./plots
  python3 evaluate_ibvs_hit.py /workspace/outputs/ibvs_runtime --full-range
  python3 evaluate_ibvs_hit.py /workspace/outputs/ibvs_runtime --t-start 46.5 --t-end 55.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CAMERAS = ("cam1", "cam2")
JOINT_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]


# ---------------------------------------------------------------------------
# Styling Helpers (Large, Bold, Title-Free)
# ---------------------------------------------------------------------------

def configure_plot_style() -> None:
    """Apply large, bold typography and crisp axes across all figures (no titles)."""
    plt.rcParams.update({
        "font.size": 15,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.labelsize": 17,
        "axes.linewidth": 1.8,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "xtick.major.width": 1.8,
        "ytick.major.width": 1.8,
        "xtick.major.size": 6.0,
        "ytick.major.size": 6.0,
        "legend.fontsize": 13,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#444444",
        "grid.alpha": 0.35,
        "grid.linewidth": 1.0,
        "lines.linewidth": 2.4,
        "savefig.dpi": 300,
    })


def style_axes(ax: plt.Axes, xlabel: str | None = None, ylabel: str | None = None) -> None:
    """Enforce bold labels, bold tick labels, clean grid, and zero titles."""
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=17, fontweight="bold", labelpad=8)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=17, fontweight="bold", labelpad=8)

    ax.tick_params(axis="both", which="major", labelsize=14, width=1.8, length=6, direction="out")
    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        label.set_fontweight("bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=1.0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_linewidth(1.8)


def bold_legend(ax: plt.Axes, **kwargs) -> None:
    """Create a legend with large bold labels if any labeled artists exist."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    defaults = dict(loc="best", frameon=True, prop={"size": 13, "weight": "bold"})
    defaults.update(kwargs)
    ax.legend(**defaults)


# ---------------------------------------------------------------------------
# CSV Loading & Time Alignment Utilities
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


def parse_json_array(value) -> np.ndarray | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        arr = np.asarray(json.loads(str(value)), dtype=float)
        return arr if arr.size > 0 and np.isfinite(arr).all() else None
    except (ValueError, TypeError):
        return None


def extract_time_col(df: pd.DataFrame) -> np.ndarray:
    """Return raw nanosecond timestamps from the best available timestamp column."""
    for col in ("stamp_ns", "time_ns", "receive_ns"):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            valid = vals[np.isfinite(vals) & (vals > 0)]
            if valid.size > 0:
                return vals
    raise ValueError("No valid nanosecond timestamp column found")


def find_global_t0(datasets: dict[str, pd.DataFrame | None]) -> float:
    """Find a common start timestamp (ns) across all loaded logs."""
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
    return out


def infer_active_window(
    datasets: dict[str, pd.DataFrame | None],
    pad_sec: float = 1.0,
) -> tuple[float, float] | None:
    """Focus plots on the active prediction / robot-motion window when idle stretches exist."""
    active_times: list[float] = []

    ap = datasets.get("adaptive_prediction")
    if ap is not None and "model_kind" in ap.columns:
        fitted = ap[ap["model_kind"].notna()]
        if not fitted.empty:
            active_times.extend([float(fitted["t_sec"].min()), float(fitted["t_sec"].max())])

    hit = datasets.get("hit_diagnostics")
    if hit is not None and "phase" in hit.columns:
        active_hit = hit[hit["phase"].isin(["ACTIVE", "STOPPING"])]
        if not active_hit.empty:
            active_times.extend([float(active_hit["t_sec"].min()), float(active_hit["t_sec"].max())])

    tr = datasets.get("tracking")
    if tr is not None and {"object", "found", "x", "y"}.issubset(tr.columns):
        for cam in CAMERAS:
            r = tr[(tr["camera"] == cam) & (tr["object"] == "racket") & (tr["found"] == 1)]
            if len(r) > 2:
                moved = r[(r["x"].diff().abs() > 0.5) | (r["y"].diff().abs() > 0.5)]
                if not moved.empty:
                    active_times.extend([float(moved["t_sec"].min()), float(moved["t_sec"].max())])

    if not active_times:
        return None
    lo, hi = min(active_times) - pad_sec, max(active_times) + pad_sec
    return max(0.0, lo), hi


def clip_window(
    df: pd.DataFrame | None, window: tuple[float, float] | None
) -> pd.DataFrame | None:
    if df is None or window is None or "t_sec" not in df.columns:
        return df
    lo, hi = window
    clipped = df[(df["t_sec"] >= lo) & (df["t_sec"] <= hi)]
    return clipped if not clipped.empty else df


def shade_active_phases(ax: plt.Axes, hit_df: pd.DataFrame | None) -> None:
    """Shade intervals where hitting IBVS phase == ACTIVE."""
    if hit_df is None or "phase" not in hit_df.columns or hit_df.empty:
        return
    is_active = (hit_df["phase"] == "ACTIVE").to_numpy()
    times = hit_df["t_sec"].to_numpy()
    if not is_active.any():
        return
    in_span = False
    start = times[0]
    labeled = False
    for idx, flag in enumerate(is_active):
        if flag and not in_span:
            start = times[idx]
            in_span = True
        elif not flag and in_span:
            ax.axvspan(
                start,
                times[idx],
                color="#2ca02c",
                alpha=0.14,
                label="ACTIVE Phase" if not labeled else None,
            )
            labeled = True
            in_span = False
    if in_span:
        ax.axvspan(
            start,
            times[-1],
            color="#2ca02c",
            alpha=0.14,
            label="ACTIVE Phase" if not labeled else None,
        )


# ---------------------------------------------------------------------------
# Figure 1: Estimated Trajectory Parameters
# ---------------------------------------------------------------------------

def plot_estimated_parameters(
    ap_df: pd.DataFrame, out_path: Path, hit_df: pd.DataFrame | None = None
) -> bool:
    """Plot fitted trajectory model coefficients (normalized & physical) per camera."""
    fitted = ap_df[ap_df["model_kind"].notna()].copy()
    if fitted.empty:
        print("[SKIP] No fitted trajectory models in adaptive_prediction.csv.")
        return False

    records = []
    for _, row in fitted.iterrows():
        coeffs = parse_json_array(row.get("coefficients"))
        origin = parse_json_array(row.get("origin"))
        scale = parse_json_array(row.get("scale"))
        if coeffs is None:
            continue
        kind = str(row["model_kind"])
        rec = {
            "t_sec": float(row["t_sec"]),
            "camera": str(row["camera"]),
            "kind": kind,
            "accepted": int(row.get("target_accepted", 0)) == 1,
            "samples": float(row["samples"]) if pd.notna(row.get("samples")) else np.nan,
            "p0": float(coeffs[0]) if len(coeffs) >= 1 else np.nan,
            "p1": float(coeffs[1]) if len(coeffs) >= 2 else np.nan,
            "p2": float(coeffs[2]) if len(coeffs) >= 3 else np.nan,
            "phys_A": np.nan,
        }
        # Physical parabolic curvature A in v(u) = A*u^2 + B*u + C (units: px^-1)
        if kind == "parabolic" and len(coeffs) == 3 and origin is not None and scale is not None:
            su, sv = float(scale[0]), float(scale[1])
            if su > 0.0 and sv > 0.0:
                rec["phys_A"] = float(coeffs[0] * sv / (su * su))
        records.append(rec)

    if not records:
        print("[SKIP] Fitted models lacked parseable coefficients.")
        return False

    pdf = pd.DataFrame(records).sort_values("t_sec")
    fig, axes = plt.subplots(4, 1, figsize=(12, 13), sharex=True)

    param_specs = [
        ("p0", r"Norm. $a$"),
        ("p1", r"Norm. $b$"),
        ("p2", r"Norm. $c$"),
        ("phys_A", r"Curvature $A$ [px$^{-1}$]"),
    ]
    cam_styles = {
        "cam1": {"color": "#1f77b4", "marker": "o"},
        "cam2": {"color": "#d62728", "marker": "s"},
    }

    for ax, (col, ylabel) in zip(axes, param_specs):
        shade_active_phases(ax, hit_df)
        for cam in CAMERAS:
            sub = pdf[pdf["camera"] == cam]
            if sub.empty:
                continue
            style = cam_styles[cam]
            rej = sub[~sub["accepted"] & sub[col].notna()]
            acc = sub[sub["accepted"] & sub[col].notna()]

            if not rej.empty:
                ax.scatter(
                    rej["t_sec"],
                    rej[col],
                    facecolors="none",
                    edgecolors=style["color"],
                    marker=style["marker"],
                    s=55,
                    linewidths=1.8,
                    alpha=0.55,
                    label=f"{cam} (rejected)",
                )
            if not acc.empty:
                ax.plot(
                    acc["t_sec"],
                    acc[col],
                    color=style["color"],
                    marker=style["marker"],
                    markersize=7.5,
                    linewidth=2.2,
                    label=f"{cam} (accepted)",
                )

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
# Figure 2: Estimated Adaptive Target Position & Arrival Time
# ---------------------------------------------------------------------------

def plot_estimated_target(
    ap_df: pd.DataFrame, out_path: Path, hit_df: pd.DataFrame | None = None
) -> bool:
    """Plot estimated target (u*, v*) and predicted time-to-target per camera."""
    has_target = ap_df[ap_df["target_x"].notna() & ap_df["target_y"].notna()].copy()
    if has_target.empty:
        print("[SKIP] No estimated targets in adaptive_prediction.csv.")
        return False

    fig, axes = plt.subplots(3, 1, figsize=(12, 10.5), sharex=True)
    cam_styles = {
        "cam1": {"color": "#1f77b4", "marker": "o"},
        "cam2": {"color": "#d62728", "marker": "s"},
    }
    specs = [
        ("target_x", r"Target $u^*$ [px]"),
        ("target_y", r"Target $v^*$ [px]"),
        ("time_to_target_sec", r"Est. Arrival $t_{\mathrm{arr}}$ [s]"),
    ]

    for ax, (col, ylabel) in zip(axes, specs):
        shade_active_phases(ax, hit_df)
        for cam in CAMERAS:
            sub = has_target[(has_target["camera"] == cam) & has_target[col].notna()].sort_values("t_sec")
            if sub.empty:
                continue
            style = cam_styles[cam]
            rej = sub[sub["target_accepted"] == 0]
            acc = sub[sub["target_accepted"] == 1]

            if not rej.empty:
                ax.scatter(
                    rej["t_sec"],
                    rej[col],
                    facecolors="none",
                    edgecolors=style["color"],
                    marker=style["marker"],
                    s=55,
                    linewidths=1.8,
                    alpha=0.5,
                    label=f"{cam} (rejected)",
                )
            if not acc.empty:
                ax.plot(
                    acc["t_sec"],
                    acc[col],
                    color=style["color"],
                    marker=style["marker"],
                    markersize=7.5,
                    linewidth=2.2,
                    label=f"{cam} (accepted)",
                )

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
# Figure 3: Pixel-Based End-Effector vs. Adaptive Target & Pixel Error
# ---------------------------------------------------------------------------

def _build_pixel_series(
    hit_df: pd.DataFrame | None,
    reach_df: pd.DataFrame | None,
    tracking_df: pd.DataFrame | None,
    ap_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame | None, str]:
    """Build unified pixel tracking dataframe from diagnostics or tracking+prediction logs."""
    # Prefer direct controller diagnostics when present and populated with racket pixels.
    for name, df in (("hit_diagnostics", hit_df), ("target_reach_diagnostics", reach_df)):
        if df is not None and {"cam1_u", "cam1_v", "cam2_u", "cam2_v"}.issubset(df.columns):
            if df[["cam1_u", "cam2_u"]].notna().any().any():
                out = df.copy().sort_values("t_sec")
                for cam in CAMERAS:
                    err_col = f"{cam}_error_px"
                    if err_col not in out.columns or out[err_col].isna().all():
                        du = out[f"target_{cam}_u"] - out[f"{cam}_u"]
                        dv = out[f"target_{cam}_v"] - out[f"{cam}_v"]
                        out[err_col] = np.hypot(du, dv)
                return out, name

    # Fallback: align racket pixels from tracking.csv with accepted targets from adaptive_prediction.csv.
    if tracking_df is None:
        return None, "none"

    racket = tracking_df[(tracking_df["object"] == "racket") & (tracking_df["found"] == 1)].copy()
    if racket.empty:
        return None, "none"

    piv_u = racket.pivot_table(index="stamp_ns", columns="camera", values="x", aggfunc="last")
    piv_v = racket.pivot_table(index="stamp_ns", columns="camera", values="y", aggfunc="last")
    piv_t = racket.groupby("stamp_ns")["t_sec"].last()

    merged = pd.DataFrame(index=piv_t.index)
    merged["t_sec"] = piv_t
    for cam in CAMERAS:
        merged[f"{cam}_u"] = piv_u[cam] if cam in piv_u.columns else np.nan
        merged[f"{cam}_v"] = piv_v[cam] if cam in piv_v.columns else np.nan
        merged[f"target_{cam}_u"] = np.nan
        merged[f"target_{cam}_v"] = np.nan

    if ap_df is not None:
        accepted = ap_df[ap_df["target_accepted"] == 1].copy()
        if "selected" in accepted.columns and (accepted["selected"] == 1).any():
            accepted = accepted[accepted["selected"] == 1]
        for cam in CAMERAS:
            sub = accepted[accepted["camera"] == cam].groupby("stamp_ns")[["target_x", "target_y"]].last()
            if not sub.empty:
                merged.loc[merged.index.isin(sub.index), f"target_{cam}_u"] = sub["target_x"]
                merged.loc[merged.index.isin(sub.index), f"target_{cam}_v"] = sub["target_y"]

    # Hold the latest accepted target briefly (0.6 s) to visualize continuous tracking error during swing.
    merged = merged.reset_index().sort_values("t_sec")
    for cam in CAMERAS:
        u_col, v_col = f"target_{cam}_u", f"target_{cam}_v"
        last_t = None
        last_u, last_v = np.nan, np.nan
        held_u, held_v = [], []
        for t, tu, tv in zip(merged["t_sec"], merged[u_col], merged[v_col]):
            if np.isfinite(tu) and np.isfinite(tv):
                last_t, last_u, last_v = t, tu, tv
                held_u.append(tu)
                held_v.append(tv)
            elif last_t is not None and (t - last_t) <= 0.6:
                held_u.append(last_u)
                held_v.append(last_v)
            else:
                held_u.append(np.nan)
                held_v.append(np.nan)
        merged[f"held_target_{cam}_u"] = held_u
        merged[f"held_target_{cam}_v"] = held_v
        merged[f"{cam}_error_px"] = np.hypot(
            merged[f"held_target_{cam}_u"] - merged[f"{cam}_u"],
            merged[f"held_target_{cam}_v"] - merged[f"{cam}_v"],
        )

    return merged, "tracking+adaptive_prediction"


def plot_pixel_tracking_and_error(
    hit_df: pd.DataFrame | None,
    reach_df: pd.DataFrame | None,
    tracking_df: pd.DataFrame | None,
    ap_df: pd.DataFrame | None,
    out_path: Path,
) -> bool:
    """Plot cam1/cam2 end-effector pixel transitions vs. adaptive target and pixel error."""
    df, source = _build_pixel_series(hit_df, reach_df, tracking_df, ap_df)
    if df is None or df.empty:
        print("[SKIP] No pixel tracking data available.")
        return False

    fig, axes = plt.subplots(3, 1, figsize=(12, 11.5), sharex=True)

    # Top: cam1 u, v vs target; Middle: cam2 u, v vs target
    for ax, cam in zip(axes[:2], CAMERAS):
        shade_active_phases(ax, hit_df)
        ax.plot(df["t_sec"], df[f"{cam}_u"], color="#1f77b4", linewidth=2.5, label=f"{cam} EE $u$")
        ax.plot(df["t_sec"], df[f"{cam}_v"], color="#d62728", linewidth=2.5, label=f"{cam} EE $v$")

        # Plot discrete accepted targets + held target curve when present
        tu_col = f"held_target_{cam}_u" if f"held_target_{cam}_u" in df.columns else f"target_{cam}_u"
        tv_col = f"held_target_{cam}_v" if f"held_target_{cam}_v" in df.columns else f"target_{cam}_v"
        if df[tu_col].notna().any():
            ax.plot(
                df["t_sec"],
                df[tu_col],
                color="#1f77b4",
                linestyle="--",
                linewidth=2.0,
                alpha=0.85,
                label=f"{cam} Target $u^*$",
            )
            ax.plot(
                df["t_sec"],
                df[tv_col],
                color="#d62728",
                linestyle="--",
                linewidth=2.0,
                alpha=0.85,
                label=f"{cam} Target $v^*$",
            )
        raw_mask = df[f"target_{cam}_u"].notna() & df[f"target_{cam}_v"].notna()
        if raw_mask.any() and source == "tracking+adaptive_prediction":
            ax.scatter(
                df.loc[raw_mask, "t_sec"],
                df.loc[raw_mask, f"target_{cam}_u"],
                color="#1f77b4",
                marker="*",
                s=110,
                zorder=5,
            )
            ax.scatter(
                df.loc[raw_mask, "t_sec"],
                df.loc[raw_mask, f"target_{cam}_v"],
                color="#d62728",
                marker="*",
                s=110,
                zorder=5,
            )

        style_axes(ax, ylabel=f"{cam} Pixel [px]")
        bold_legend(ax, ncol=2)

    # Bottom: pixel error
    ax_err = axes[2]
    shade_active_phases(ax_err, hit_df)
    if df["cam1_error_px"].notna().any():
        ax_err.plot(
            df["t_sec"],
            df["cam1_error_px"],
            color="#1f77b4",
            linewidth=2.4,
            label=r"cam1 $\|e\|_2$",
        )
    if df["cam2_error_px"].notna().any():
        ax_err.plot(
            df["t_sec"],
            df["cam2_error_px"],
            color="#d62728",
            linewidth=2.4,
            label=r"cam2 $\|e\|_2$",
        )
    if "error_px" in df.columns and df["error_px"].notna().any():
        ax_err.plot(
            df["t_sec"],
            df["error_px"],
            color="#111111",
            linestyle=":",
            linewidth=2.4,
            label=r"Controller $\|e\|_2$",
        )

    style_axes(ax_err, xlabel="Time [s]", ylabel="Pixel Error [px]")
    bold_legend(ax_err, ncol=3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path} (source={source})")
    return True


# ---------------------------------------------------------------------------
# Figure 4: Robot Joint Transition (Positions & Velocities)
# ---------------------------------------------------------------------------

def plot_joint_transition(
    joint_df: pd.DataFrame | None,
    qdot_cmd_df: pd.DataFrame | None,
    hit_df: pd.DataFrame | None,
    out_path: Path,
) -> bool:
    """Plot 6-DOF joint angles and joint velocities (with optional commanded qdot)."""
    if joint_df is None or joint_df.empty:
        print("[SKIP] joint_transition.csv not found; skipping robot joint transition plot.")
        return False

    q_cols = [f"q{i + 1}_rad" for i in range(6)]
    qd_cols = [f"qd{i + 1}_rad_s" for i in range(6)]
    if not set(q_cols).issubset(joint_df.columns):
        print("[SKIP] joint_transition.csv missing q1_rad..q6_rad columns.")
        return False

    has_qd = set(qd_cols).issubset(joint_df.columns) and joint_df[qd_cols].notna().any().any()
    n_rows = 2 if (has_qd or qdot_cmd_df is not None) else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 5.2 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    # Joint positions
    ax_q = axes[0]
    shade_active_phases(ax_q, hit_df)
    for i, col in enumerate(q_cols):
        ax_q.plot(
            joint_df["t_sec"],
            joint_df[col],
            color=JOINT_COLORS[i],
            linewidth=2.4,
            label=rf"$q_{i + 1}$",
        )
    style_axes(ax_q, ylabel="Joint Angle [rad]")
    bold_legend(ax_q, ncol=3)

    # Joint velocities (measured solid, commanded dashed if available)
    if n_rows == 2:
        ax_qd = axes[1]
        shade_active_phases(ax_qd, hit_df)
        if has_qd:
            for i, col in enumerate(qd_cols):
                ax_qd.plot(
                    joint_df["t_sec"],
                    joint_df[col],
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
                        qdot_cmd_df[cmd_col],
                        color=JOINT_COLORS[i],
                        linestyle="--",
                        linewidth=1.9,
                        alpha=0.85,
                        label=rf"$\dot{{q}}_{{{i + 1},\mathrm{{cmd}}}}$" if not has_qd else None,
                    )
        style_axes(ax_qd, xlabel="Time [s]", ylabel="Joint Velocity [rad/s]")
        bold_legend(ax_qd, ncol=3)
    else:
        style_axes(ax_q, xlabel="Time [s]")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_path}")
    return True


# ---------------------------------------------------------------------------
# Figure 5: 3D End-Effector Pose Transition (Optional)
# ---------------------------------------------------------------------------

def plot_ee_pose_transition(
    pose_df: pd.DataFrame | None,
    hit_df: pd.DataFrame | None,
    out_path: Path,
) -> bool:
    """Plot 3D Cartesian end-effector position (x, y, z) over time."""
    if pose_df is None or pose_df.empty or not {"x_m", "y_m", "z_m"}.issubset(pose_df.columns):
        print("[SKIP] ee_pose_transition.csv not found; skipping 3D EE pose plot.")
        return False

    fig, ax = plt.subplots(1, 1, figsize=(12, 5.2))
    shade_active_phases(ax, hit_df)
    for col, label, color in (
        ("x_m", "X [m]", "#1f77b4"),
        ("y_m", "Y [m]", "#d62728"),
        ("z_m", "Z [m]", "#2ca02c"),
    ):
        ax.plot(pose_df["t_sec"], pose_df[col], color=color, linewidth=2.5, label=label)

    style_axes(ax, xlabel="Time [s]", ylabel="EE Position [m]")
    bold_legend(ax, ncol=3)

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
        description="Evaluate and plot IBVS hitting & target-reaching runtime logs."
    )
    parser.add_argument(
        "log_dir",
        nargs="?",
        default="/workspace/outputs/ibvs_runtime",
        help="Directory containing logged CSV files (default: /workspace/outputs/ibvs_runtime).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for generated figures (default: <log_dir>/evaluation_plots).",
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
        help="Plot the full recording instead of zooming to the active prediction/motion window.",
    )
    parser.add_argument("--t-start", type=float, default=None, help="Manual start time [s].")
    parser.add_argument("--t-end", type=float, default=None, help="Manual end time [s].")
    parser.add_argument(
        "--pad-sec",
        type=float,
        default=1.0,
        help="Margin [s] around auto-detected active window (default: 1.0).",
    )
    args = parser.parse_args()

    configure_plot_style()
    log_dir = Path(args.log_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (log_dir / "evaluation_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_datasets = {
        "tracking": load_csv_if_exists(log_dir / "tracking.csv"),
        "adaptive_prediction": load_csv_if_exists(log_dir / "adaptive_prediction.csv"),
        "hit_diagnostics": load_csv_if_exists(log_dir / "hit_diagnostics.csv"),
        "target_reach_diagnostics": load_csv_if_exists(log_dir / "target_reach_diagnostics.csv"),
        "joint_transition": load_csv_if_exists(log_dir / "joint_transition.csv"),
        "ee_pose_transition": load_csv_if_exists(log_dir / "ee_pose_transition.csv"),
        "qdot_cmd_transition": load_csv_if_exists(log_dir / "qdot_cmd_transition.csv"),
    }
    found_names = [name for name, df in raw_datasets.items() if df is not None]
    print(f"Loaded logs from {log_dir}: {found_names}")
    if not found_names:
        raise SystemExit(f"No CSV logs found in {log_dir}")

    t0_ns = find_global_t0(raw_datasets)
    datasets = {name: add_relative_time(df, t0_ns) for name, df in raw_datasets.items()}

    if args.t_start is not None or args.t_end is not None:
        all_max = max(
            float(df["t_sec"].max()) for df in datasets.values() if df is not None
        )
        window = (
            args.t_start if args.t_start is not None else 0.0,
            args.t_end if args.t_end is not None else all_max,
        )
    elif args.full_range:
        window = None
    else:
        window = infer_active_window(datasets, pad_sec=args.pad_sec)

    if window is not None:
        print(f"Focusing plots on time window: [{window[0]:.2f}s, {window[1]:.2f}s]")
        datasets = {name: clip_window(df, window) for name, df in datasets.items()}

    ext = args.format
    hit_df = datasets["hit_diagnostics"]

    if datasets["adaptive_prediction"] is not None:
        plot_estimated_parameters(
            datasets["adaptive_prediction"],
            out_dir / f"fig_estimated_parameters.{ext}",
            hit_df=hit_df,
        )
        plot_estimated_target(
            datasets["adaptive_prediction"],
            out_dir / f"fig_estimated_target.{ext}",
            hit_df=hit_df,
        )
    else:
        print("[SKIP] adaptive_prediction.csv not found.")

    plot_pixel_tracking_and_error(
        hit_df=hit_df,
        reach_df=datasets["target_reach_diagnostics"],
        tracking_df=datasets["tracking"],
        ap_df=datasets["adaptive_prediction"],
        out_path=out_dir / f"fig_pixel_tracking_and_error.{ext}",
    )

    plot_joint_transition(
        joint_df=datasets["joint_transition"],
        qdot_cmd_df=datasets["qdot_cmd_transition"],
        hit_df=hit_df,
        out_path=out_dir / f"fig_joint_transition.{ext}",
    )

    plot_ee_pose_transition(
        pose_df=datasets["ee_pose_transition"],
        hit_df=hit_df,
        out_path=out_dir / f"fig_ee_pose_transition.{ext}",
    )


if __name__ == "__main__":
    main()
