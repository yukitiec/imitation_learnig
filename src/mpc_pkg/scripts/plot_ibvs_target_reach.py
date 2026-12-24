#!/usr/bin/env python3
"""Plot IBVS pixel error, end-effector pixel position, and target position.

Loads a designated IBVS CSV log from command-line arguments and saves
high-visibility figures with large, bold axis labels and tick parameters
(no titles).

Usage:
    python3 plot_ibvs_log.py /path/to/ibvs_log.csv
    python3 plot_ibvs_log.py --csv /path/to/ibvs_log.csv --out-dir ./plots
    python3 plot_ibvs_log.py /path/to/ibvs_log.csv --active-only --show
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd


LABEL_FONTSIZE = 20
TICK_FONTSIZE = 16
LEGEND_FONTSIZE = 15
LINE_WIDTH = 2.8
TARGET_LINE_WIDTH = 2.6
SPINE_WIDTH = 2.0


def configure_style() -> None:
    """Apply large, bold typography and crisp axes globally."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.labelsize": LABEL_FONTSIZE,
            "axes.linewidth": SPINE_WIDTH,
            "xtick.labelsize": TICK_FONTSIZE,
            "ytick.labelsize": TICK_FONTSIZE,
            "xtick.major.width": SPINE_WIDTH,
            "ytick.major.width": SPINE_WIDTH,
            "xtick.major.size": 7,
            "ytick.major.size": 7,
            "legend.fontsize": LEGEND_FONTSIZE,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "0.3",
            "grid.alpha": 0.35,
            "grid.linewidth": 1.0,
        }
    )


def style_axes(ax, xlabel: str | None = None, ylabel: str | None = None) -> None:
    """Enforce bold, large labels and tick parameters with no title."""
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE, fontweight="bold", labelpad=10)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=LABEL_FONTSIZE, fontweight="bold", labelpad=10)

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_FONTSIZE,
        width=SPINE_WIDTH,
        length=7,
        direction="in",
        top=True,
        right=True,
    )
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)

    ax.grid(True, linestyle="--")


def load_log(
    csv_path: Path,
    active_only: bool = False,
    trim_leading_nan: bool = False,
) -> pd.DataFrame:
    """Load IBVS CSV log, parse timestamps, and prepare numeric columns."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if "time_ns" not in df.columns:
        raise ValueError("CSV must contain a 'time_ns' column.")
    if df.empty:
        raise ValueError("CSV file contains no rows.")

    numeric_cols = [
        "time_ns",
        "cam1_u",
        "cam1_v",
        "cam2_u",
        "cam2_v",
        "target_cam1_u",
        "target_cam1_v",
        "target_cam2_u",
        "target_cam2_v",
        "error_px",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if "active" in df.columns:
        df["active"] = (
            df["active"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "yes"})
        )
    else:
        df["active"] = False

    if active_only:
        df = df[df["active"]].copy()
        if df.empty:
            raise ValueError("No rows with active == True found in CSV.")
    elif trim_leading_nan:
        valid_mask = df[["cam1_u", "cam1_v", "cam2_u", "cam2_v"]].notna().any(axis=1)
        if valid_mask.any():
            df = df.loc[valid_mask.idxmax() :].copy()

    df = df.reset_index(drop=True)
    df["time_s"] = (df["time_ns"] - df["time_ns"].iloc[0]) * 1e-9

    # Compute 4D stereo Euclidean pixel error when error_px is missing but
    # both end-effector and target pixel coordinates are available.
    computed_err = np.sqrt(
        (df["cam1_u"] - df["target_cam1_u"]) ** 2
        + (df["cam1_v"] - df["target_cam1_v"]) ** 2
        + (df["cam2_u"] - df["target_cam2_u"]) ** 2
        + (df["cam2_v"] - df["target_cam2_v"]) ** 2
    )
    df["plot_error_px"] = df["error_px"].fillna(computed_err)

    return df


def shade_active_regions(ax, t: np.ndarray, active: np.ndarray) -> None:
    """Lightly shade time intervals where IBVS control is active."""
    if not np.any(active):
        return
    padded = np.concatenate(([False], active, [False]))
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    for i, (s_idx, e_idx) in enumerate(zip(starts, ends)):
        ax.axvspan(
            t[s_idx],
            t[e_idx],
            color="#2ca02c",
            alpha=0.10,
            label="Active" if i == 0 else None,
        )


def plot_timeseries(df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    """Plot pixel error, Cam1 (u, v) vs target, and Cam2 (u, v) vs target."""
    import matplotlib.pyplot as plt

    t = df["time_s"].to_numpy()
    active = df["active"].to_numpy()

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 13), sharex=True, constrained_layout=True
    )

    # 1. Pixel Error
    ax_err = axes[0]
    shade_active_regions(ax_err, t, active)
    err = df["plot_error_px"].to_numpy()
    if np.isfinite(err).any():
        ax_err.plot(
            t,
            err,
            color="#d62728",
            linewidth=LINE_WIDTH,
            label="Pixel Error",
        )
        ax_err.set_ylim(bottom=0.0)
    else:
        ax_err.text(
            0.5,
            0.5,
            "No error_px or target data in log",
            transform=ax_err.transAxes,
            ha="center",
            va="center",
            fontsize=TICK_FONTSIZE,
            fontweight="bold",
            color="0.35",
        )
    style_axes(ax_err, ylabel="Pixel Error [px]")
    handles, _ = ax_err.get_legend_handles_labels()
    if handles:
        ax_err.legend(
            loc="upper right",
            prop={"size": LEGEND_FONTSIZE, "weight": "bold"},
            frameon=True,
        )

    # 2. Camera 1 End-Effector & Target Position
    ax_c1 = axes[1]
    shade_active_regions(ax_c1, t, active)
    ax_c1.plot(t, df["cam1_u"], color="#1f77b4", linewidth=LINE_WIDTH, label="Cam1 u")
    ax_c1.plot(t, df["cam1_v"], color="#ff7f0e", linewidth=LINE_WIDTH, label="Cam1 v")
    if df["target_cam1_u"].notna().any():
        ax_c1.plot(
            t,
            df["target_cam1_u"],
            color="#1f77b4",
            linestyle="--",
            linewidth=TARGET_LINE_WIDTH,
            label="Target Cam1 u",
        )
    if df["target_cam1_v"].notna().any():
        ax_c1.plot(
            t,
            df["target_cam1_v"],
            color="#ff7f0e",
            linestyle="--",
            linewidth=TARGET_LINE_WIDTH,
            label="Target Cam1 v",
        )
    style_axes(ax_c1, ylabel="Cam1 Position [px]")
    ax_c1.legend(
        loc="best",
        ncol=2,
        prop={"size": LEGEND_FONTSIZE, "weight": "bold"},
        frameon=True,
    )

    # 3. Camera 2 End-Effector & Target Position
    ax_c2 = axes[2]
    shade_active_regions(ax_c2, t, active)
    ax_c2.plot(t, df["cam2_u"], color="#1f77b4", linewidth=LINE_WIDTH, label="Cam2 u")
    ax_c2.plot(t, df["cam2_v"], color="#ff7f0e", linewidth=LINE_WIDTH, label="Cam2 v")
    if df["target_cam2_u"].notna().any():
        ax_c2.plot(
            t,
            df["target_cam2_u"],
            color="#1f77b4",
            linestyle="--",
            linewidth=TARGET_LINE_WIDTH,
            label="Target Cam2 u",
        )
    if df["target_cam2_v"].notna().any():
        ax_c2.plot(
            t,
            df["target_cam2_v"],
            color="#ff7f0e",
            linestyle="--",
            linewidth=TARGET_LINE_WIDTH,
            label="Target Cam2 v",
        )
    style_axes(ax_c2, xlabel="Time [s]", ylabel="Cam2 Position [px]")
    ax_c2.legend(
        loc="best",
        ncol=2,
        prop={"size": LEGEND_FONTSIZE, "weight": "bold"},
        frameon=True,
    )

    if len(t) > 1:
        ax_c2.set_xlim(t[0], t[-1])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


def plot_image_plane(df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    """Plot 2D image-plane (u, v) end-effector trajectories and target points."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)

    cam_specs = [
        ("cam1_u", "cam1_v", "target_cam1_u", "target_cam1_v", "Cam1 u [px]", "Cam1 v [px]"),
        ("cam2_u", "cam2_v", "target_cam2_u", "target_cam2_v", "Cam2 u [px]", "Cam2 v [px]"),
    ]

    for ax, (u_col, v_col, tu_col, tv_col, xlabel, ylabel) in zip(axes, cam_specs):
        valid = df[[u_col, v_col]].dropna()
        if not valid.empty:
            u = valid[u_col].to_numpy()
            v = valid[v_col].to_numpy()
            ax.plot(
                u,
                v,
                color="#1f77b4",
                linewidth=LINE_WIDTH,
                label="End-Effector",
                zorder=2,
            )
            ax.scatter(
                u[0],
                v[0],
                color="#2ca02c",
                s=130,
                marker="o",
                edgecolor="black",
                linewidth=1.5,
                label="Start",
                zorder=4,
            )
            ax.scatter(
                u[-1],
                v[-1],
                color="#ff7f0e",
                s=130,
                marker="s",
                edgecolor="black",
                linewidth=1.5,
                label="End",
                zorder=4,
            )

        target_valid = df[[tu_col, tv_col]].dropna()
        if not target_valid.empty:
            tu = target_valid[tu_col].to_numpy()
            tv = target_valid[tv_col].to_numpy()
            if len(np.unique(np.column_stack((tu, tv)), axis=0)) > 1:
                ax.plot(
                    tu,
                    tv,
                    color="#d62728",
                    linestyle="--",
                    linewidth=TARGET_LINE_WIDTH,
                    label="Target Path",
                    zorder=3,
                )
            ax.scatter(
                tu[-1],
                tv[-1],
                color="#d62728",
                s=260,
                marker="*",
                edgecolor="black",
                linewidth=1.3,
                label="Target",
                zorder=5,
            )

        # Standard image coordinates: origin at top-left (v increases downward).
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        style_axes(ax, xlabel=xlabel, ylabel=ylabel)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                loc="best",
                prop={"size": LEGEND_FONTSIZE, "weight": "bold"},
                frameon=True,
            )

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot IBVS pixel error, end-effector pixel position, and target position."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=None,
        help="Path to the IBVS CSV log file (positional).",
    )
    parser.add_argument(
        "-c",
        "--csv",
        dest="csv_flag",
        type=Path,
        default=None,
        help="Path to the IBVS CSV log file (named flag alternative).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for figures (defaults to the CSV file's directory).",
    )
    parser.add_argument(
        "--format",
        choices=("png", "pdf", "svg"),
        default="png",
        help="Output image format (default: png).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI (default: 300).")
    parser.add_argument(
        "--active-only",
        action="store_true",
        help="Plot only rows where active == True.",
    )
    parser.add_argument(
        "--trim-leading-nan",
        action="store_true",
        help="Trim initial rows before the first valid pixel detection.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively in addition to saving them.",
    )
    args = parser.parse_args()
    csv_path = args.csv_flag or args.csv_path
    if csv_path is None:
        parser.error("A CSV file path is required (pass as positional argument or via --csv).")
    args.csv_path = csv_path
    return args


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    configure_style()
    df = load_log(
        args.csv_path,
        active_only=args.active_only,
        trim_leading_nan=args.trim_leading_nan,
    )

    out_dir = args.out_dir if args.out_dir is not None else args.csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.csv_path.stem

    ts_path = out_dir / f"{stem}_timeseries.{args.format}"
    uv_path = out_dir / f"{stem}_image_plane.{args.format}"

    plot_timeseries(df, ts_path, dpi=args.dpi)
    plot_image_plane(df, uv_path, dpi=args.dpi)

    print(f"Saved: {ts_path}")
    print(f"Saved: {uv_path}")

    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
