"""Wrench forecasting evaluation and plotting for ForceDreamingDiffusion (Metrics 5 & 6).

Modes:
  - ``chunked`` (default): Re-infer every ``execution_steps`` frames and roll out future
    wrench predictions ``pred[0..execution_steps-1]`` aligned to frames ``t+1..t+steps``.
    Matches ``touch_pkg``'s ``inference_chunked`` for cross-backbone comparison.
  - ``one_step``: Re-infer at every frame and evaluate the immediate ``t+1`` forecast.
  - ``all``: Run both ``chunked`` and ``one_step`` into separate subdirectories.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import load_yaml, write_json
from .evaluate_diffusion_protocols import (
    episode_condition,
    load_episode_column_map,
    load_raw_episode,
)
from .evaluation_policy_adapter import resolve_pretrained_model
from .evaluation_streaming import CSVWriter, summarize_quantiles
from .evaluation_wrench_metrics import WRENCH_AXIS_LABELS, wrench_metrics
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingDiffusion

VALID_WRENCH_MODES: tuple[str, ...] = ("chunked", "one_step")
IMPACT_WINDOW_SEC = 0.5


def _plot_episode_wrench(
    out_path: Path,
    episode_id: int,
    cond_label: str,
    pos_label: str,
    times: np.ndarray,
    predicted: np.ndarray,
    measured: np.ndarray,
    hit_time: float,
    metrics: dict[str, Any],
    mode: str,
) -> None:
    """Save 6-axis (Fx, Fy, Fz, Tx, Ty, Tz) predicted vs measured wrench plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), sharex=True)
    panel_map = [(0, 0, 0), (1, 0, 1), (2, 0, 2), (0, 1, 3), (1, 1, 4), (2, 1, 5)]

    for row, col, idx in panel_map:
        ax = axes[row, col]
        ax.plot(times, measured[:, idx], label="Measured", color="#1f77b4", lw=1.2)
        ax.plot(times, predicted[:, idx], label="Predicted", color="#d62728", lw=1.1, ls="--")
        ax.axvline(hit_time, color="#2ca02c", ls=":", lw=1.2, label="Hit")
        ax.axvspan(
            hit_time - IMPACT_WINDOW_SEC,
            hit_time + IMPACT_WINDOW_SEC,
            color="#2ca02c",
            alpha=0.10,
        )
        ax.set_ylabel(WRENCH_AXIS_LABELS[idx])
        ax.grid(True, alpha=0.3)
        if row == 0 and col == 0:
            ax.legend(loc="upper right", fontsize=8)

    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 1].set_xlabel("Time [s]")

    f_mae = metrics["impact_pm0p5s"]["force_norm_error_N"]["mae"]
    t_mae = metrics["impact_pm0p5s"]["torque_norm_error_Nm"]["mae"]
    peak_df = metrics["impact_peaks"]["force"]["signed_magnitude_error"]
    peak_dt_ms = metrics["impact_peaks"]["force"]["signed_timing_error_s"] * 1000.0
    fig.suptitle(
        f"Episode {episode_id} ({cond_label} | pos={pos_label}) — DP Wrench [{mode}]\n"
        f"Impact +/-0.5s: Force MAE={f_mae:.2f} N, Torque MAE={t_mae:.3f} Nm | "
        f"Peak dF={peak_df:+.2f} N, dt={peak_dt_ms:+.1f} ms",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_wrench_boxplots(
    boxplot_dir: Path,
    frame_errors: dict[str, dict[str, dict[str, list[float]]]],
    reports: list[dict[str, Any]],
    mode: str,
) -> None:
    """Save holistic + 3-condition, 12-subsetting, and impact-peak error boxplots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    boxplot_dir.mkdir(parents=True, exist_ok=True)
    conditions = sorted({r["condition"] for r in reports})
    subsettings = sorted({f"{r['condition']}_{r['position']}" for r in reports})
    cond_groups = ["holistic", *conditions]

    for metric_key, ylabel, stem in (
        ("force_norm_error_N", "Force Norm Error [N]", "force_norm_error"),
        ("torque_norm_error_Nm", "Torque Norm Error [Nm]", "torque_norm_error"),
    ):
        for window in ("overall", "impact_pm0p5s"):
            data = [frame_errors[window][metric_key][g] for g in cond_groups]
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.boxplot(data, tick_labels=cond_groups, showfliers=False)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by Condition ({window}, {mode})")
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(boxplot_dir / f"{stem}_{window}_conditions.png", dpi=150)
            plt.close(fig)

            sub_data = [frame_errors[window][metric_key][s] for s in subsettings]
            fig, ax = plt.subplots(figsize=(14, 5.5))
            ax.boxplot(sub_data, tick_labels=subsettings, showfliers=False)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by 12 Subsettings ({window}, {mode})")
            ax.tick_params(axis="x", rotation=35)
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(boxplot_dir / f"{stem}_{window}_subsettings.png", dpi=150)
            plt.close(fig)

    # Impact peak force magnitude & timing errors across conditions.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    mag_series = [
        [
            r["impact_peaks"]["force"]["absolute_magnitude_error"]
            for r in reports
            if g == "holistic" or r["condition"] == g
        ]
        for g in cond_groups
    ]
    time_series = [
        [
            r["impact_peaks"]["force"]["absolute_timing_error_s"] * 1000.0
            for r in reports
            if g == "holistic" or r["condition"] == g
        ]
        for g in cond_groups
    ]
    axes[0].boxplot(mag_series, tick_labels=cond_groups, showfliers=False)
    axes[0].set_ylabel("|Peak Force Error| [N]")
    axes[0].set_title(f"Impact Peak Force Magnitude Error ({mode})")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].boxplot(time_series, tick_labels=cond_groups, showfliers=False)
    axes[1].set_ylabel("|Peak Force Timing Error| [ms]")
    axes[1].set_title(f"Impact Peak Timing Error ({mode})")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(boxplot_dir / "impact_peak_errors_conditions.png", dpi=150)
    plt.close(fig)


def evaluate_wrench(
    config_path: str | Path,
    *,
    wrench_mode: str = "chunked",
) -> Path:
    """Evaluate 6D wrench prediction accuracy, peak impact errors, and generate plots."""
    if wrench_mode not in VALID_WRENCH_MODES:
        raise ValueError(
            f"Invalid wrench_mode={wrench_mode!r}; expected one of {VALID_WRENCH_MODES}"
        )

    doc = load_yaml(config_path)
    ds = doc["dataset"]
    ev = doc["evaluation"]
    torch.set_num_threads(max(1, int(ev.get("torch_num_threads", 2))))

    checkpoints = ev.get("checkpoints")
    if not isinstance(checkpoints, list) or len(checkpoints) != 1:
        raise ValueError("Wrench evaluation requires exactly one Force-Dreaming checkpoint")

    policy_path = resolve_pretrained_model(checkpoints[0])
    head_path = policy_path.parent / "force_dream_head.pt"
    if not head_path.is_file():
        raise FileNotFoundError(f"Missing Force-Dreaming auxiliary head: {head_path}")

    train_stats_root = Path(
        ds.get("training_stats_root") or ev.get("training_stats_root", "")
    ).expanduser().resolve()
    stats_path = train_stats_root / "meta" / "stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing training statistics for F/T unnormalization: {stats_path}")
    state_stats = json.loads(stats_path.read_text(encoding="utf-8"))["observation.state"]
    ft_mean = np.asarray(state_stats["mean"][-6:], dtype=np.float64)
    ft_std = np.maximum(np.asarray(state_stats["std"][-6:], dtype=np.float64), 1e-6)
    if ft_mean.shape != (6,) or not np.isfinite(ft_mean).all() or not np.isfinite(ft_std).all():
        raise ValueError(f"Invalid 6D F/T training statistics in {stats_path}")

    fps = float(ds["fps"])
    if ds.get("episode_ranges") != [[101, 124]]:
        raise ValueError("Wrench evaluation requires dataset.episode_ranges == [[101, 124]]")
    episode_names = [f"episode_{i:06d}" for i in range(101, 125)]

    hit_frames = load_episode_column_map(
        Path(ev["hit_csv"]),
        ("idx_episode", "episode", "episode_index", "episode_id"),
        ("hit_frame_index", "image_frame_index", "hitting_frame", "frame_index"),
        as_int=True,
    )
    positions = load_episode_column_map(
        Path(ev["positions_csv"]),
        ("idx_episode", "episode", "episode_index", "episode_id"),
        ("position",),
        as_int=False,
    )
    for ep_id in range(101, 125):
        if ep_id not in hit_frames or ep_id not in positions:
            raise ValueError(f"Missing hit/position metadata for episode {ep_id}")
        valid_pos = "abcd" if ep_id <= 108 else "efgh"
        if positions[ep_id] not in valid_pos:
            raise ValueError(f"Invalid position {positions[ep_id]!r} for episode {ep_id}")

    device = torch.device(ev.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for wrench evaluation but unavailable")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = DiffusionPolicy.from_pretrained(policy_path).to(device).eval()
    horizon = int(policy.config.horizon)
    expected_horizon = int(ev.get("horizon", horizon))
    if horizon != expected_horizon:
        raise ValueError(
            f"Config horizon={expected_horizon} does not match checkpoint horizon={horizon}"
        )
    execution_steps = min(int(ev.get("execution_steps", 8)), horizon)

    preprocessor, _ = make_pre_post_processors(policy.config, policy_path)
    delta_timestamps = {
        "action": [i / fps for i in policy.config.action_delta_indices],
        "observation.state": [i / fps for i in policy.config.observation_delta_indices],
    }
    delta_timestamps.update(
        {
            k: [i / fps for i in policy.config.observation_delta_indices]
            for k in policy.config.image_features
        }
    )

    base_ds = LeRobotDataset(
        ds["repo_id"], root=Path(ds["root"]).expanduser().resolve(), delta_timestamps=delta_timestamps
    )
    dataset = ForceDreamingDataset(base_ds, ds["prepared_root"], horizon, episode_names)
    model = ForceDreamingDiffusion(policy, horizon).to(device).eval()
    head_weights = torch.load(head_path, map_location="cpu", weights_only=True)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(ev.get("num_workers", 0)),
        pin_memory=False,
    )

    out_dir = Path(ev["output_directory"]).expanduser().resolve() / f"wrench_{wrench_mode}"
    if out_dir.exists() and any(out_dir.iterdir()) and not ev.get("overwrite", False):
        raise FileExistsError(f"{out_dir} exists; set evaluation.overwrite=true to replace")
    episode_plot_dir = out_dir / "plots" / "episodes"
    boxplot_dir = out_dir / "plots" / "boxplots"
    episode_plot_dir.mkdir(parents=True, exist_ok=True)
    boxplot_dir.mkdir(parents=True, exist_ok=True)

    raw_root = Path(ds["raw_root"]).expanduser().resolve()
    episode_reports: list[dict[str, Any]] = []
    frame_errors: dict[str, dict[str, dict[str, list[float]]]] = {
        win: {
            m: defaultdict(list)
            for m in ("force_norm_error_N", "torque_norm_error_Nm")
        }
        for win in ("overall", "impact_pm0p5s")
    }

    current_internal: int | None = None
    records: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    internal_seen: list[int] = []
    head_loaded = False

    def _run_model(raw_batch: dict[str, Any]) -> np.ndarray:
        obs = {k: v for k, v in raw_batch.items() if k.startswith("observation.")}
        processed = preprocessor(obs)
        processed = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in processed.items()
        }
        return model.predict_wrench_chunk(processed)[0].detach().cpu().numpy()

    def _finalize_episode(
        internal_ep: int | None,
        ep_rows: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
        frame_writer: CSVWriter,
    ) -> None:
        if internal_ep is None:
            return
        raw_id = 101 + len(internal_seen) - 1
        if raw_id > 124:
            raise ValueError("More than 24 validation episodes encountered")

        ordered = sorted(ep_rows, key=lambda r: r[0])
        frames = [r[0] for r in ordered]
        if frames != list(range(len(frames))):
            raise ValueError(f"Non-contiguous frame indices in episode {raw_id}")

        raw_ep = load_raw_episode(raw_root, raw_id)
        raw_times = raw_ep["times"]
        raw_frame_ids = raw_ep["frame_index"]
        hit_frame = hit_frames[raw_id]
        hit_matches = np.where(raw_frame_ids == hit_frame)[0]
        hit_time = (
            float(raw_times[int(hit_matches[0])])
            if len(hit_matches) > 0
            else float(hit_frame / fps)
        )

        # Assemble target-frame -> (predicted_wrench, measured_wrench) according to mode.
        aligned: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if wrench_mode == "one_step":
            for frame_idx, pred_chunk, target_chunk, valid_mask in ordered:
                if valid_mask[0]:
                    aligned[frame_idx + 1] = (pred_chunk[0], target_chunk[0])
        else:
            # Chunked multi-step rollout: re-predict every execution_steps frames.
            for frame_idx, pred_chunk, target_chunk, valid_mask in ordered:
                if frame_idx % execution_steps != 0:
                    continue
                for offset in range(execution_steps):
                    if offset < len(valid_mask) and valid_mask[offset]:
                        aligned[frame_idx + 1 + offset] = (
                            pred_chunk[offset],
                            target_chunk[offset],
                        )

        if not aligned:
            raise ValueError(f"No valid future wrench targets found for episode {raw_id}")

        target_frames = np.asarray(sorted(aligned), dtype=np.int64)
        times = np.asarray(
            [
                float(raw_times[f]) if f < len(raw_times) else float(f / fps)
                for f in target_frames
            ],
            dtype=np.float64,
        )
        preds = np.asarray([aligned[int(f)][0] for f in target_frames], dtype=np.float64)
        targets = np.asarray([aligned[int(f)][1] for f in target_frames], dtype=np.float64)

        cond_label = episode_condition(raw_id)
        pos_label = positions[raw_id]
        subset_label = f"{cond_label}_{pos_label}"

        ep_metrics = wrench_metrics(times, preds, targets, hit_time, window=IMPACT_WINDOW_SEC)
        episode_reports.append(
            {"episode": raw_id, "condition": cond_label, "position": pos_label, **ep_metrics}
        )

        for t_frame, t_sec, pr, gt in zip(target_frames, times, preds, targets, strict=True):
            row: dict[str, Any] = {
                "episode": raw_id,
                "condition": cond_label,
                "position": pos_label,
                "target_frame": int(t_frame),
                "time_s": float(t_sec),
            }
            for j, axis in enumerate(("fx", "fy", "fz", "tx", "ty", "tz")):
                row[f"pred_{axis}"] = float(pr[j])
                row[f"target_{axis}"] = float(gt[j])
            frame_writer.append(row)

        delta = preds - targets
        force_err = np.linalg.norm(delta[:, :3], axis=1)
        torque_err = np.linalg.norm(delta[:, 3:], axis=1)
        impact_mask = np.abs(times - hit_time) <= IMPACT_WINDOW_SEC

        for window_name, mask in (
            ("overall", np.ones(len(times), dtype=bool)),
            ("impact_pm0p5s", impact_mask),
        ):
            for grp in ("holistic", cond_label, subset_label):
                frame_errors[window_name]["force_norm_error_N"][grp].extend(
                    force_err[mask].tolist()
                )
                frame_errors[window_name]["torque_norm_error_Nm"][grp].extend(
                    torque_err[mask].tolist()
                )

        _plot_episode_wrench(
            episode_plot_dir / f"episode_{raw_id:06d}_wrench.png",
            raw_id,
            cond_label,
            pos_label,
            times,
            preds,
            targets,
            hit_time,
            ep_metrics,
            wrench_mode,
        )
        print(
            f"[diffusion wrench:{wrench_mode}] ep={raw_id} ({cond_label}/{pos_label}) | "
            f"impact_force_mae={ep_metrics['impact_pm0p5s']['force_norm_error_N']['mae']:.2f}N | "
            f"peak_dt={ep_metrics['impact_peaks']['force']['signed_timing_error_s']*1000:+.1f}ms",
            flush=True,
        )

    with CSVWriter(out_dir / "frame_predictions.csv") as frame_writer:
        for raw_batch in loader:
            internal = int(torch.as_tensor(raw_batch["episode_index"]).reshape(-1)[0])
            if internal != current_internal:
                if current_internal is not None:
                    _finalize_episode(current_internal, records, frame_writer)
                if internal in internal_seen:
                    raise ValueError("Validation episodes are not contiguous in dataset")
                internal_seen.append(internal)
                current_internal = internal
                records = []

            frame_idx = int(torch.as_tensor(raw_batch["frame_index"]).reshape(-1)[0])
            if not head_loaded:
                # Materialize LazyLinear input dimension with one conditioning pass before load.
                _run_model(raw_batch)
                model.force_head.load_state_dict(head_weights, strict=True)
                head_loaded = True

            # Skip non-replan frames in chunked mode to avoid redundant encoder passes.
            if wrench_mode == "chunked" and frame_idx % execution_steps != 0:
                dummy_pred = np.zeros((horizon, 6), dtype=np.float64)
                target = raw_batch["future_ft"].cpu().numpy()[0]
                valid = ~raw_batch["future_ft_is_pad"].cpu().numpy()[0].astype(bool)
                records.append((frame_idx, dummy_pred, target, valid))
                continue

            pred_norm = _run_model(raw_batch)
			#unnormalize
            pred_phys = pred_norm.astype(np.float64) * ft_std + ft_mean
            target = raw_batch["future_ft"].cpu().numpy()[0].astype(np.float64)
            valid = ~raw_batch["future_ft_is_pad"].cpu().numpy()[0].astype(bool)
            records.append((frame_idx, pred_phys, target, valid))

        _finalize_episode(current_internal, records, frame_writer)

    if len(episode_reports) != 24:
        raise ValueError(f"Expected 24 validation episodes, processed {len(episode_reports)}")

    write_json(out_dir / "episode_metrics.json", episode_reports)

    all_groups = (
        ["holistic"]
        + sorted({r["condition"] for r in episode_reports})
        + sorted({f"{r['condition']}_{r['position']}" for r in episode_reports})
    )

    with CSVWriter(out_dir / "frame_level_summary.csv") as f_csv, CSVWriter(
        out_dir / "episode_balanced_summary.csv"
    ) as e_csv:
        for group in all_groups:
            chosen = [
                r
                for r in episode_reports
                if group == "holistic"
                or r["condition"] == group
                or f"{r['condition']}_{r['position']}" == group
            ]
            for window in ("overall", "impact_pm0p5s"):
                for metric in ("force_norm_error_N", "torque_norm_error_Nm"):
                    f_csv.append(
                        {
                            "group": group,
                            "window": window,
                            "metric": metric,
                            **summarize_quantiles(frame_errors[window][metric][group]),
                        }
                    )
                    ep_maes = np.asarray(
                        [r[window][metric]["mae"] for r in chosen], dtype=np.float64
                    )
                    e_csv.append(
                        {
                            "group": group,
                            "window": window,
                            "metric": metric,
                            **summarize_quantiles(ep_maes),
                        }
                    )

    with CSVWriter(out_dir / "impact_peaks_summary.csv") as p_csv:
        for group in all_groups:
            chosen = [
                r
                for r in episode_reports
                if group == "holistic"
                or r["condition"] == group
                or f"{r['condition']}_{r['position']}" == group
            ]
            for channel in ("force", "torque"):
                for field in (
                    "absolute_magnitude_error",
                    "signed_magnitude_error",
                    "absolute_timing_error_s",
                    "signed_timing_error_s",
                ):
                    vals = np.asarray(
                        [r["impact_peaks"][channel][field] for r in chosen], dtype=np.float64
                    )
                    p_csv.append(
                        {
                            "group": group,
                            "channel": channel,
                            "metric": field,
                            **summarize_quantiles(vals),
                        }
                    )

    _plot_wrench_boxplots(boxplot_dir, frame_errors, episode_reports, wrench_mode)

    write_json(
        out_dir / "manifest.json",
        {
            "wrench_mode": wrench_mode,
            "execution_steps": execution_steps if wrench_mode == "chunked" else 1,
            "checkpoint": str(policy_path),
            "head": str(head_path),
            "training_stats_root": str(train_stats_root),
            "conditioning": "recorded observations only (no DDIM noise, no future actions)",
            "episodes": 24,
            "impact_window_s": IMPACT_WINDOW_SEC,
        },
    )
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_runner wrench-evaluate")
    parser.add_argument("--config", required=True, help="Path to evaluate_force_dreaming_diffusion.yaml")
    parser.add_argument(
        "--wrench-mode",
        choices=(*VALID_WRENCH_MODES, "all"),
        default="chunked",
        help="Wrench forecasting protocol: 'chunked' (default), 'one_step' (t+1), or 'all'",
    )
    args = parser.parse_args(argv)

    modes = VALID_WRENCH_MODES if args.wrench_mode == "all" else (args.wrench_mode,)
    for mode in modes:
        out_path = evaluate_wrench(args.config, wrench_mode=mode)
        print(f"[diffusion_pkg] Wrench evaluation ({mode}) written to: {out_path}", flush=True)


if __name__ == "__main__":
    main()