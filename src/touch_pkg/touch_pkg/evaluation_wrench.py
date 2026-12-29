"""Wrench (F/T) forecasting evaluation and plotting for ForceDreamingACT.

Supports three modes:
  - ``inference_chunked`` (default, deployable): Runs ACT in ``eval()`` mode (z=0,
    no future actions leaked) every ``execution_steps`` frames and evaluates predicted
    future wrench tokens ``0..execution_steps-1`` against measured F/T.
  - ``inference_one_step`` (deployable): Runs ACT in ``eval()`` mode at every frame
    and evaluates token 0.
  - ``teacher_conditioned`` (diagnostic only): Runs ACT's VAE training branch with
    dropout/BN frozen and ground-truth future actions (NOT deployable).

Preprocessing contract:
  - All visual (RGB / DIS flow) and 12D state inputs are normalized by the checkpoint's
    saved LeRobot ``preprocessor`` (identical to training and deployment).
  - Predicted normalized wrench outputs are unnormalized using the **training**
    dataset's ``observation.state[-6:]`` mean and std (``training_stats_root``).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .evaluation_wrench_metrics import WRENCH_AXIS_LABELS, evaluate_wrench, summarize

VALID_WRENCH_MODES: tuple[str, ...] = (
    "inference_chunked",
    "inference_one_step",
    "teacher_conditioned",
)
IMPACT_WINDOW_SEC = 0.5


def _load_training_stats(training_stats_root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load training mean/std for 12D observation.state and 6D action."""
    stats_path = training_stats_root / "meta" / "stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Training stats not found: {stats_path}")
    data = json.loads(stats_path.read_text(encoding="utf-8"))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for feature, size in (("observation.state", 12), ("action", 6)):
        mean = np.asarray(data[feature]["mean"], dtype=np.float32).reshape(-1)
        std = np.asarray(data[feature]["std"], dtype=np.float32).reshape(-1)
        if (
            len(mean) != size
            or len(std) != size
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
        ):
            raise ValueError(f"Invalid training statistics for '{feature}' in {stats_path}")
        out[feature] = (mean, np.maximum(std, 1e-6))
    return out


def _resolve_dreaming_checkpoint(path: str | Path) -> Path:
    """Resolve checkpoint root containing both ``pretrained_model/`` and ``force_dream_head.pt``."""
    ckpt = Path(path).expanduser().resolve()
    if ckpt.name == "pretrained_model":
        ckpt = ckpt.parent
    if not (ckpt / "force_dream_head.pt").is_file() or not (ckpt / "pretrained_model").is_dir():
        raise FileNotFoundError(
            f"Incomplete force-dreaming checkpoint (needs pretrained_model/ and "
            f"force_dream_head.pt): {ckpt}"
        )
    return ckpt


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _enable_teacher_conditioned_vae(policy: nn.Module) -> None:
    """Enable ACT's VAE training branch while keeping dropout/BatchNorm frozen."""
    policy.train()
    for module in policy.modules():
        if isinstance(
            module,
            (
                nn.modules.batchnorm._BatchNorm,
                nn.modules.dropout._DropoutNd,
                nn.AlphaDropout,
                nn.FeatureAlphaDropout,
            ),
        ):
            module.eval()
    if not policy.training:
        raise RuntimeError("ACT VAE training branch failed to activate")
    if getattr(policy.config, "use_vae", True) is False:
        raise ValueError("Teacher-conditioned wrench diagnostic requires ACT use_vae=True")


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
    order = [(0, 0, 0), (1, 0, 1), (2, 0, 2), (0, 1, 3), (1, 1, 4), (2, 1, 5)]

    for row, col, idx in order:
        ax = axes[row, col]
        ax.plot(times, measured[:, idx], label="Measured", color="#1f77b4", linewidth=1.2)
        ax.plot(
            times,
            predicted[:, idx],
            label="Predicted",
            color="#d62728",
            linewidth=1.1,
            linestyle="--",
        )
        ax.axvline(hit_time, color="#2ca02c", linestyle=":", linewidth=1.2, label="Hit")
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
    peak_f_err = metrics["impact_peaks"]["force"]["signed_magnitude_error"]
    peak_dt_ms = metrics["impact_peaks"]["force"]["signed_timing_error_s"] * 1000.0
    fig.suptitle(
        f"Episode {episode_id} ({cond_label} | pos={pos_label}) — Wrench [{mode}]\n"
        f"Impact +/-0.5s: Force MAE={f_mae:.2f} N, Torque MAE={t_mae:.3f} Nm | "
        f"Peak dF={peak_f_err:+.2f} N, dt={peak_dt_ms:+.1f} ms",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_wrench_boxplots(
    boxplot_dir: Path,
    frame_errors: dict[str, dict[str, dict[str, list[float]]]],
    reports: list[dict[str, Any]],
    mode: str,
) -> None:
    """Generate 3-condition + holistic boxplots, 12-subsetting boxplots, and peak plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    boxplot_dir.mkdir(parents=True, exist_ok=True)
    conditions = sorted({r["condition"] for r in reports})
    subsettings = sorted({f"{r['condition']}_{r['position']}" for r in reports})

    # 1. Condition-level (holistic + 3 conditions) and 12-subsetting boxplots.
    for metric_key, ylabel, filename_stem in (
        ("force_norm_error_N", "Force Norm Error [N]", "force_norm_error"),
        ("torque_norm_error_Nm", "Torque Norm Error [Nm]", "torque_norm_error"),
    ):
        for window in ("overall", "impact_pm0p5s"):
            # Holistic + 3 conditions
            groups = ["holistic", *conditions]
            data = [frame_errors[window][metric_key][g] for g in groups]
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.boxplot(data, tick_labels=groups, showfliers=False)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by Condition ({window}, {mode})")
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(boxplot_dir / f"{filename_stem}_{window}_conditions.png", dpi=150)
            plt.close(fig)

            # 12 subsettings (3 conditions x 4 positions)
            sub_data = [frame_errors[window][metric_key][s] for s in subsettings]
            fig, ax = plt.subplots(figsize=(14, 5.5))
            ax.boxplot(sub_data, tick_labels=subsettings, showfliers=False)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} by 12 Subsettings ({window}, {mode})")
            ax.tick_params(axis="x", rotation=35)
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(boxplot_dir / f"{filename_stem}_{window}_subsettings.png", dpi=150)
            plt.close(fig)

    # 2. Impact peak magnitude error & timing offset boxplots across conditions.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    groups = ["holistic", *conditions]
    mag_series = [
        [
            r["impact_peaks"]["force"]["absolute_magnitude_error"]
            for r in reports
            if g == "holistic" or r["condition"] == g
        ]
        for g in groups
    ]
    time_series = [
        [
            r["impact_peaks"]["force"]["absolute_timing_error_s"] * 1000.0
            for r in reports
            if g == "holistic" or r["condition"] == g
        ]
        for g in groups
    ]
    axes[0].boxplot(mag_series, tick_labels=groups, showfliers=False)
    axes[0].set_ylabel("|Peak Force Error| [N]")
    axes[0].set_title(f"Impact Peak Force Magnitude Error ({mode})")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].boxplot(time_series, tick_labels=groups, showfliers=False)
    axes[1].set_ylabel("|Peak Force Timing Error| [ms]")
    axes[1].set_title(f"Impact Peak Timing Error ({mode})")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(boxplot_dir / "impact_peak_errors_conditions.png", dpi=150)
    plt.close(fig)


def run_wrench_diagnostic(
    evaluation: dict[str, Any],
    dataset: dict[str, Any],
    *,
    wrench_mode: str = "inference_chunked",
) -> Path:
    """Evaluate 6D wrench prediction accuracy, peak impact errors, and generate plots."""
    del dataset
    if wrench_mode not in VALID_WRENCH_MODES:
        raise ValueError(
            f"Invalid wrench_mode={wrench_mode!r}; expected one of {VALID_WRENCH_MODES}"
        )

    from act_pkg.evaluation_conditions import load_positions
    from act_pkg.evaluation_metrics import condition, hit_events
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    from .force_dreaming_model import ForceDreamingACT

    cfg = evaluation["evaluation"]
    ds = evaluation["dataset"]
    val_root = Path(ds["root"]).expanduser().resolve()
    train_stats_root = Path(cfg["training_stats_root"]).expanduser().resolve()

    checkpoint_list = cfg["checkpoints"]
    if len(checkpoint_list) != 1:
        raise ValueError("Wrench evaluation expects exactly one Force-Dreaming checkpoint")
    ckpt = _resolve_dreaming_checkpoint(checkpoint_list[0])

    device = torch.device(cfg.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")

    torch.set_num_threads(max(1, int(cfg.get("torch_num_threads", 2))))
    seed = int(cfg.get("wrench_seed", 0))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    print(f"[touch wrench] loading Force-Dreaming checkpoint ({wrench_mode})", flush=True)
    pretrained_dir = ckpt / "pretrained_model"
    policy = ACTPolicy.from_pretrained(pretrained_dir).to(device).eval()
    preprocessor, _ = make_pre_post_processors(policy.config, pretrained_dir)

    model = ForceDreamingACT(policy).to(device).eval()
    state_dict = torch.load(ckpt / "force_dream_head.pt", map_location="cpu", weights_only=True)
    model.force_head.load_state_dict(state_dict, strict=True)

    if wrench_mode == "teacher_conditioned":
        _enable_teacher_conditioned_vae(policy)
        if model.force_head.training:
            raise RuntimeError("force_head must remain in eval() mode")
        print(
            "[touch wrench] teacher-conditioned ACT VAE enabled (diagnostic only; no grads)",
            flush=True,
        )

    train_stats = _load_training_stats(train_stats_root)
    state_mean, state_std = train_stats["observation.state"]
    ft_mean = state_mean[-6:].astype(np.float64)
    ft_std = state_std[-6:].astype(np.float64)
    act_mean_t = torch.as_tensor(train_stats["action"][0], device=device)
    act_std_t = torch.as_tensor(train_stats["action"][1], device=device)

    fps = float(ds.get("fps", 60))
    chunk_size = int(policy.config.chunk_size)
    execution_steps = int(cfg.get("execution_steps", 8))
    if chunk_size < 1 or execution_steps < 1:
        raise ValueError(f"Invalid chunk_size={chunk_size} or execution_steps={execution_steps}")
    effective_exec_steps = min(execution_steps, chunk_size)

    delta_timestamps = (
        {"action": [i / fps for i in range(chunk_size)]}
        if wrench_mode == "teacher_conditioned"
        else None
    )
    lerobot_ds = LeRobotDataset(
        ds["repo_id"], root=val_root, delta_timestamps=delta_timestamps
    )

    # Index episode ranges from metadata table without decoding images up front.
    table = getattr(lerobot_ds, "hf_dataset", None)
    if table is None or "episode_index" not in table.column_names:
        raise RuntimeError("LeRobot episode metadata unavailable")
    by_episode: dict[int, list[int]] = defaultdict(list)
    for row_idx, episode_index in enumerate(table["episode_index"]):
        by_episode[int(episode_index)].append(row_idx)
    if len(by_episode) != 24:
        raise ValueError(f"Expected 24 validation episodes, found {len(by_episode)}")

    hits = hit_events(Path(cfg["hit_csv"]))
    positions = load_positions(Path(cfg["positions_csv"]))

    subdir_name = f"wrench_{wrench_mode}"
    out_dir = Path(cfg["output_directory"]).expanduser().resolve() / subdir_name
    if out_dir.exists() and any(out_dir.iterdir()) and not cfg.get("overwrite", False):
        raise FileExistsError(f"{out_dir} exists; set evaluation.overwrite=true to replace")
    episode_plot_dir = out_dir / "plots" / "episodes"
    boxplot_dir = out_dir / "plots" / "boxplots"
    episode_plot_dir.mkdir(parents=True, exist_ok=True)
    boxplot_dir.mkdir(parents=True, exist_ok=True)

    reports: list[dict[str, Any]] = []
    # Collect frame-level error arrays by window -> metric -> group for boxplots & CSVs.
    frame_errors: dict[str, dict[str, dict[str, list[float]]]] = {
        window: {
            metric: defaultdict(list)
            for metric in ("force_norm_error_N", "torque_norm_error_Nm")
        }
        for window in ("overall", "impact_pm0p5s")
    }

    frame_path = out_dir / "frame_predictions.csv"
    frame_stream = frame_path.open("w", newline="", encoding="utf-8")
    frame_writer: csv.DictWriter[str] | None = None

    try:
        for raw_id, internal_id in zip(range(101, 125), sorted(by_episode), strict=True):
            indices = by_episode[internal_id]
            raw_csv = Path(ds["raw_root"]).expanduser().resolve() / f"episode_{raw_id:06d}" / "data.csv"
            with raw_csv.open(newline="", encoding="utf-8") as handle:
                records = list(csv.DictReader(handle))
            if len(records) != len(indices):
                raise ValueError(f"Raw/converted frame count mismatch for episode {raw_id}")

            times = np.asarray([float(r["time"]) for r in records], dtype=np.float64)
            hit_time, hit_frame = hits[raw_id]
            raw_frames = [int(r["frame_index"]) for r in records]
            if hit_frame not in raw_frames or abs(times[raw_frames.index(hit_frame)] - hit_time) > 0.1:
                raise ValueError(f"Hit timestamp alignment mismatch for episode {raw_id}")

            cond_label = condition(raw_id)
            pos_label = positions[raw_id]
            subset_label = f"{cond_label}_{pos_label}"

            predictions = np.zeros((len(indices), 6), dtype=np.float64)
            targets = np.zeros((len(indices), 6), dtype=np.float64)

            if wrench_mode == "inference_chunked":
                # Re-infer every effective_exec_steps and roll out predicted future wrench chunk.
                for start in range(0, len(indices), effective_exec_steps):
                    sample = lerobot_ds[indices[start]]
                    raw_obs = {
                        k: v.unsqueeze(0)
                        for k, v in sample.items()
                        if k.startswith("observation.") and torch.is_tensor(v)
                    }
                    processed = preprocessor(raw_obs)
                    processed = {
                        k: v.to(device) if torch.is_tensor(v) else v
                        for k, v in processed.items()
                    }
                    pred_chunk_norm = model.predict_wrench_chunk(processed).squeeze(0).cpu().numpy()
                    pred_chunk_phys = pred_chunk_norm.astype(np.float64) * ft_std + ft_mean

                    span = min(effective_exec_steps, len(indices) - start)
                    for offset in range(span):
                        frame_idx = start + offset
                        predictions[frame_idx] = pred_chunk_phys[offset]
                        # Read measured calibrated F/T directly from converted state[-6:].
                        step_sample = (
                            sample if offset == 0 else lerobot_ds[indices[frame_idx]]
                        )
                        targets[frame_idx] = (
                            step_sample["observation.state"][-6:].numpy().astype(np.float64)
                        )
            else:
                # Per-frame evaluation: inference_one_step or teacher_conditioned.
                for frame_idx, dataset_index in enumerate(indices):
                    sample = lerobot_ds[dataset_index]
                    raw_obs = {
                        k: v.unsqueeze(0)
                        for k, v in sample.items()
                        if k.startswith("observation.") and torch.is_tensor(v)
                    }
                    processed = preprocessor(raw_obs)
                    processed = {
                        k: v.to(device) if torch.is_tensor(v) else v
                        for k, v in processed.items()
                    }

                    if wrench_mode == "inference_one_step":
                        pred_chunk_norm = model.predict_wrench_chunk(processed)
                        pred_norm = pred_chunk_norm[0, 0].cpu().numpy().astype(np.float64)
                    else:
                        action = sample["action"].to(device).float()
                        if action.shape != (chunk_size, 6):
                            raise ValueError(
                                f"Expected action [{chunk_size}, 6], got {tuple(action.shape)}"
                            )
                        processed["action"] = ((action - act_mean_t) / act_std_t).unsqueeze(0)
                        pad = sample.get("action_is_pad", torch.zeros(chunk_size, dtype=torch.bool))
                        processed["action_is_pad"] = (
                            torch.as_tensor(pad, device=device).bool().reshape(1, chunk_size)
                        )
                        if bool(processed["action_is_pad"][0, 0]):
                            raise ValueError(
                                f"Padded first action at episode {raw_id}, frame {frame_idx}"
                            )
                        pred_chunk_norm = model.predict_wrench_chunk_teacher_conditioned(processed)
                        pred_norm = pred_chunk_norm[0, 0].cpu().numpy().astype(np.float64)

                    predictions[frame_idx] = pred_norm * ft_std + ft_mean
                    targets[frame_idx] = (
                        sample["observation.state"][-6:].numpy().astype(np.float64)
                    )

            # Write per-frame CSV rows.
            for frame_idx in range(len(indices)):
                row = {
                    "episode": raw_id,
                    "condition": cond_label,
                    "position": pos_label,
                    "frame": frame_idx,
                    "time_s": float(times[frame_idx]),
                    **{f"pred_{j}": float(predictions[frame_idx, j]) for j in range(6)},
                    **{f"target_{j}": float(targets[frame_idx, j]) for j in range(6)},
                }
                if frame_writer is None:
                    frame_writer = csv.DictWriter(frame_stream, fieldnames=list(row))
                    frame_writer.writeheader()
                frame_writer.writerow(row)

            # Accumulate frame-level norm errors for overall and +/-0.5s impact windows.
            delta = predictions - targets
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

            ep_metrics = evaluate_wrench(
                times, predictions, targets, hit_time, window=IMPACT_WINDOW_SEC
            )
            reports.append(
                {
                    "episode": raw_id,
                    "condition": cond_label,
                    "position": pos_label,
                    **ep_metrics,
                }
            )
            _plot_episode_wrench(
                episode_plot_dir / f"episode_{raw_id:06d}_wrench.png",
                raw_id,
                cond_label,
                pos_label,
                times,
                predictions,
                targets,
                hit_time,
                ep_metrics,
                wrench_mode,
            )
            print(
                f"[touch wrench:{wrench_mode}] episode={raw_id} "
                f"impact_force_mae={ep_metrics['impact_pm0p5s']['force_norm_error_N']['mae']:.2f}N "
                f"peak_dt={ep_metrics['impact_peaks']['force']['signed_timing_error_s']*1000:+.1f}ms",
                flush=True,
            )
    finally:
        model.close()
        frame_stream.close()

    # Save JSON episode metrics, frame-level summary, episode-balanced summary, and peak summary.
    (out_dir / "episode_metrics.json").write_text(
        json.dumps(reports, indent=2) + "\n", encoding="utf-8"
    )

    all_groups = (
        ["holistic"]
        + sorted({r["condition"] for r in reports})
        + sorted({f"{r['condition']}_{r['position']}" for r in reports})
    )

    frame_summary_rows: list[dict[str, Any]] = []
    episode_summary_rows: list[dict[str, Any]] = []
    for group in all_groups:
        chosen = [
            r
            for r in reports
            if group == "holistic"
            or r["condition"] == group
            or f"{r['condition']}_{r['position']}" == group
        ]
        for window in ("overall", "impact_pm0p5s"):
            for metric in ("force_norm_error_N", "torque_norm_error_Nm"):
                frame_summary_rows.append(
                    {
                        "group": group,
                        "window": window,
                        "metric": metric,
                        **summarize(frame_errors[window][metric][group]),
                    }
                )
                ep_maes = np.asarray([r[window][metric]["mae"] for r in chosen], dtype=np.float64)
                episode_summary_rows.append(
                    {
                        "group": group,
                        "window": window,
                        "metric": metric,
                        **summarize(ep_maes),
                    }
                )

    peak_summary_rows: list[dict[str, Any]] = []
    for group in all_groups:
        chosen = [
            r
            for r in reports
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
                peak_summary_rows.append(
                    {
                        "group": group,
                        "channel": channel,
                        "metric": field,
                        **summarize(vals),
                    }
                )

    _write_csv(out_dir / "frame_level_summary.csv", frame_summary_rows)
    _write_csv(out_dir / "episode_balanced_summary.csv", episode_summary_rows)
    _write_csv(out_dir / "impact_peaks_summary.csv", peak_summary_rows)

    _plot_wrench_boxplots(boxplot_dir, frame_errors, reports, wrench_mode)

    manifest = {
        "wrench_mode": wrench_mode,
        "deployable_forecast": wrench_mode != "teacher_conditioned",
        "execution_steps": effective_exec_steps if wrench_mode == "inference_chunked" else 1,
        "preprocessing": "checkpoint saved LeRobot preprocessor (RGB/DIS + 12D state)",
        "wrench_unnormalization": str(train_stats_root / "meta" / "stats.json"),
        "head": "force_dream_head.pt",
        "checkpoint": str(ckpt),
        "episodes": 24,
        "impact_window_s": IMPACT_WINDOW_SEC,
        "wrench_seed": seed,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir