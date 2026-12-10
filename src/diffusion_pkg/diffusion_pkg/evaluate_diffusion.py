from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import load_yaml, write_json
from .policy_adapter import DiffusionPolicyAdapter, resolve_pretrained_model

DOF = 6
JOINT_LABELS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
FT_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
FT_UNITS = ("N", "N", "N", "N m", "N m", "N m")


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def style_axis(axis: plt.Axes, ylabel: str, xlabel: str | None = None) -> None:
    axis.set_ylabel(ylabel, fontsize=16, fontweight="bold")
    if xlabel:
        axis.set_xlabel(xlabel, fontsize=16, fontweight="bold")
    axis.tick_params(axis="both", which="major", labelsize=13, width=1.5, length=6)
    axis.grid(True, alpha=0.3, linewidth=1.0)
    for label in (*axis.get_xticklabels(), *axis.get_yticklabels()):
        label.set_fontweight("bold")
    for spine in axis.spines.values():
        spine.set_linewidth(1.5)


def save_six_panel(
    x: np.ndarray,
    primary: np.ndarray,
    output: Path,
    title: str,
    ylabel_factory,
    labels: tuple[str, ...],
    *,
    secondary: np.ndarray | None = None,
    primary_label: str = "Ground truth",
    secondary_label: str = "Prediction",
) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True)
    for index, axis in enumerate(axes.ravel()):
        axis.plot(x, primary[:, index], linewidth=2.3, label=primary_label)
        if secondary is not None:
            axis.plot(x, secondary[:, index], "--", linewidth=2.1, label=secondary_label)
        axis.set_title(labels[index], fontsize=17, fontweight="bold")
        style_axis(axis, ylabel_factory(index), "Elapsed time [s]" if index >= 4 else None)
        if index == 0:
            legend = axis.legend(fontsize=13, frameon=True)
            for text in legend.get_texts():
                text.set_fontweight("bold")
    figure.suptitle(title, fontsize=22, fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def episode_names(ranges: Any) -> list[str]:
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("dataset.episode_ranges must be a non-empty list")
    return [f"episode_{index:06d}" for first, last in ranges for index in range(int(first), int(last) + 1)]


def verify_dataset(root: Path, expected_state_dim: int) -> dict[str, Any]:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(info_path)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    shape = info.get("features", {}).get("observation.state", {}).get("shape")
    if shape != [expected_state_dim]:
        raise ValueError(f"Dataset state shape {shape}; checkpoint expects [{expected_state_dim}]")
    return info


def read_raw_positions(raw_root: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    path = raw_root / name / "data.csv"
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = np.asarray([float(row["time"]) for row in rows], dtype=np.float64)
    q = np.asarray([[float(row[f"q_robot_{joint}"]) for joint in range(DOF)] for row in rows])
    if len(times) < 2 or not np.isfinite(times).all() or not np.isfinite(q).all():
        raise ValueError(f"Invalid raw episode: {path}")
    return times, q


def integrate_velocity(initial: np.ndarray, velocity: np.ndarray, times: np.ndarray) -> np.ndarray:
    result = np.empty_like(velocity, dtype=np.float64)
    result[0] = initial
    increments = 0.5 * (velocity[:-1] + velocity[1:]) * np.diff(times)[:, None]
    result[1:] = initial + np.cumsum(increments, axis=0)
    return result


def evaluate_force_head(
    checkpoint: Path,
    dataset_cfg: dict[str, Any],
    evaluation_cfg: dict[str, Any],
    plot_root: Path,
) -> dict[str, Any] | None:
    head_path = checkpoint.parent / "force_dream_head.pt"
    if not head_path.is_file():
        return None

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from .force_dreaming_dataset import ForceDreamingDataset
    from .force_dreaming_model import ForceDreamingDiffusion

    device = torch.device(str(evaluation_cfg.get("device", "cuda")))
    policy = DiffusionPolicy.from_pretrained(checkpoint).to(device).eval()
    preprocessor, _ = make_pre_post_processors(policy.config, checkpoint)
    fps = float(dataset_cfg["fps"])
    delta = {
        "action": [index / fps for index in policy.config.action_delta_indices],
        "observation.state": [index / fps for index in policy.config.observation_delta_indices],
    }
    delta |= {key: [index / fps for index in policy.config.observation_delta_indices] for key in policy.config.image_features}
    base = LeRobotDataset(dataset_cfg["repo_id"], root=Path(dataset_cfg["root"]), delta_timestamps=delta)
    horizon = int(policy.config.horizon)
    dataset = ForceDreamingDataset(base, dataset_cfg["prepared_root"], horizon, episode_names(dataset_cfg["episode_ranges"]))
    loader = DataLoader(dataset, batch_size=int(evaluation_cfg.get("batch_size", 1)), shuffle=False, num_workers=int(evaluation_cfg.get("num_workers", 4)))
    model = ForceDreamingDiffusion(policy, horizon).to(device).eval()
    model.force_head.load_state_dict(torch.load(head_path, map_location=device, weights_only=True), strict=True)

    stats = json.loads((Path(dataset_cfg["training_stats_root"]) / "meta" / "stats.json").read_text())
    mean = torch.as_tensor(stats["observation.state"]["mean"][-6:], device=device).float()
    std = torch.as_tensor(stats["observation.state"]["std"][-6:], device=device).float().clamp_min(1e-6)
    predicted_rows, target_rows, valid_rows = [], [], []
    with torch.inference_mode():
        for raw in loader:
            target = raw.pop("future_ft").to(device).float()
            pad = raw.pop("future_ft_is_pad").to(device).bool()
            batch = preprocessor(raw)
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            # DiffusionPolicy.forward() normally assembles camera-specific keys
            # into the canonical [B,S,N,C,H,W] observation.images tensor before
            # calling _prepare_global_conditioning(). The force-head evaluator
            # calls the conditioning helper directly, so perform that assembly.
            if policy.config.image_features:
                image_steps = []
                for image_key in policy.config.image_features:
                    image = batch[image_key]
                    if image.ndim == 4:
                        image = image.unsqueeze(1)
                    if image.ndim != 5:
                        raise ValueError(
                            f"{image_key} must be [B,C,H,W] or [B,S,C,H,W]; got {tuple(image.shape)}"
                        )
                    image_steps.append(image)
                batch["observation.images"] = torch.stack(image_steps, dim=2)
            conditioning = model.policy.diffusion._prepare_global_conditioning(batch)
            prediction = model.force_head(conditioning).reshape(conditioning.shape[0], horizon, 6)
            prediction = prediction * std + mean
            predicted_rows.append(prediction.cpu().numpy())
            target_rows.append(target.cpu().numpy())
            valid_rows.append((~pad).cpu().numpy())

    predicted = np.concatenate(predicted_rows)
    target = np.concatenate(target_rows)
    valid = np.concatenate(valid_rows)
    error = predicted - target
    masked = valid[..., None]
    count = masked.sum(axis=(0, 1)).clip(min=1)
    mae = (np.abs(error) * masked).sum(axis=(0, 1)) / count
    rmse = np.sqrt(((error**2) * masked).sum(axis=(0, 1)) / count)

    # Horizon profiles improve visibility without producing one figure per frame.
    horizon_mae = np.asarray([
        np.abs(error[:, step][valid[:, step]]).mean(axis=0) if valid[:, step].any() else np.full(6, np.nan)
        for step in range(horizon)
    ])
    horizon_rmse = np.asarray([
        np.sqrt((error[:, step][valid[:, step]] ** 2).mean(axis=0)) if valid[:, step].any() else np.full(6, np.nan)
        for step in range(horizon)
    ])
    seconds = (np.arange(horizon) + 1) / fps
    save_six_panel(seconds, horizon_mae, plot_root / "force_prediction_mae_by_horizon.png", "Future F/T prediction MAE by horizon", lambda i: f"MAE [{FT_UNITS[i]}]", FT_LABELS, primary_label="MAE")
    save_six_panel(seconds, horizon_rmse, plot_root / "force_prediction_rmse_by_horizon.png", "Future F/T prediction RMSE by horizon", lambda i: f"RMSE [{FT_UNITS[i]}]", FT_LABELS, primary_label="RMSE")

    # Plot one representative validation trajectory at the first forecast step.
    first_pred, first_target = predicted[:, 0], target[:, 0]
    trajectory_time = np.arange(len(first_pred)) / fps
    save_six_panel(trajectory_time, first_target, plot_root / "force_prediction_t_plus_1.png", "Future F/T prediction at t+1", lambda i: f"{FT_LABELS[i]} [{FT_UNITS[i]}]", FT_LABELS, secondary=first_pred, secondary_label="Predicted")
    save_six_panel(trajectory_time, first_pred - first_target, plot_root / "force_prediction_error_t_plus_1.png", "Future F/T prediction error at t+1", lambda i: f"Error [{FT_UNITS[i]}]", FT_LABELS, primary_label="Predicted - target")
    return {"per_axis_mae": mae.tolist(), "per_axis_rmse": rmse.tolist(), "figures": [str(path) for path in sorted(plot_root.glob("force_*.png"))]}


def evaluate(config_path: str) -> dict[str, Any]:
    config = load_yaml(config_path)
    dataset_cfg = require_mapping(config, "dataset")
    evaluation_cfg = require_mapping(config, "evaluation")
    root = Path(dataset_cfg["root"]).expanduser().resolve()
    checkpoints = evaluation_cfg.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("evaluation.checkpoints must be a non-empty list")
    output_path = Path(evaluation_cfg["output"]).expanduser().resolve()
    plot_root = Path(
        evaluation_cfg.get("plot_directory", output_path.parent / "evaluation_plots")
    ).expanduser().resolve()
    plot_root.mkdir(parents=True, exist_ok=True)

    adapter = DiffusionPolicyAdapter(checkpoints, str(evaluation_cfg.get("device", "cuda")))
    info = verify_dataset(root, adapter.expected_state_dim)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(str(dataset_cfg["repo_id"]), root=root)
    loader = DataLoader(dataset, batch_size=int(evaluation_cfg.get("batch_size", 1)), shuffle=False, num_workers=int(evaluation_cfg.get("num_workers", 4)), pin_memory=adapter.device.type == "cuda")

    predictions, targets, uncertainties, episode_ids, latencies = [], [], [], [], []
    for raw in loader:
        target = torch.as_tensor(raw["action"]).cpu().numpy()
        if target.ndim == 3:
            target = target[:, 0, :]
        batch = {key: value for key, value in raw.items() if key.startswith("observation.")}
        if adapter.device.type == "cuda": torch.cuda.synchronize()
        started = time.perf_counter()
        prediction, uncertainty = adapter.predict_batch(batch)
        if adapter.device.type == "cuda": torch.cuda.synchronize()
        latencies.append(time.perf_counter() - started)
        predictions.append(prediction); targets.append(target); uncertainties.append(uncertainty)
        episode_ids.extend(torch.as_tensor(raw["episode_index"]).reshape(-1).tolist())

    predicted = np.concatenate(predictions); target = np.concatenate(targets); uncertainty = np.concatenate(uncertainties)
    error = predicted - target
    fps = float(dataset_cfg.get("fps", 60))
    sample_time = np.arange(len(predicted)) / fps
    save_six_panel(sample_time, target, plot_root / "action_prediction.png", "Diffusion Policy action prediction", lambda _: "Joint velocity [rad/s]", JOINT_LABELS, secondary=predicted)
    save_six_panel(sample_time, error, plot_root / "action_prediction_error.png", "Diffusion Policy action error", lambda _: "Error [rad/s]", JOINT_LABELS, primary_label="Predicted - target")
    save_six_panel(sample_time, uncertainty, plot_root / "ensemble_uncertainty.png", "Diffusion Policy ensemble uncertainty", lambda _: "Std. dev. [rad/s]", JOINT_LABELS, primary_label="Ensemble standard deviation")

    reconstruction_reports = []
    raw_root = Path(dataset_cfg.get("raw_root", ""))
    ranges = dataset_cfg.get("episode_ranges")
    if raw_root.is_dir() and ranges:
        ids = np.asarray(episode_ids)
        for name, internal_id in zip(episode_names(ranges), sorted(set(episode_ids)), strict=True):
            times, q = read_raw_positions(raw_root, name)
            velocity = predicted[ids == internal_id]
            length = min(len(times), len(velocity))
            times, q, velocity = times[:length], q[:length], velocity[:length]
            reconstructed = integrate_velocity(q[0], velocity, times)
            save_six_panel(times, q, plot_root / f"{name}_joint_reconstruction.png", f"Joint-angle reconstruction: {name}", lambda _: "Joint angle [rad]", JOINT_LABELS, secondary=reconstructed, secondary_label="Reconstructed")
            save_six_panel(times, reconstructed - q, plot_root / f"{name}_joint_reconstruction_error.png", f"Joint-angle reconstruction error: {name}", lambda _: "Error [rad]", JOINT_LABELS, primary_label="Reconstructed - ground truth")
            reconstruction_reports.append({"episode": name, "joint_angle_rmse": np.sqrt(np.mean((reconstructed-q)**2, axis=0)).tolist()})

    checkpoint = resolve_pretrained_model(checkpoints[0])
    force_report = None
    force_head_path = checkpoint.parent / "force_dream_head.pt"
    force_fields = ("prepared_root", "training_stats_root", "episode_ranges", "fps")
    if force_head_path.is_file():
        missing_force_fields = [key for key in force_fields if key not in dataset_cfg]
        if missing_force_fields:
            raise ValueError(
                "A force-dreaming checkpoint was detected, but the evaluation dataset "
                f"configuration is missing: {missing_force_fields}"
            )
        force_report = evaluate_force_head(
            checkpoint, dataset_cfg, evaluation_cfg, plot_root
        )
    result = {
        "dataset": {"repo_id": dataset_cfg["repo_id"], "root": str(root), "state_dim": adapter.expected_state_dim, "frames": len(predicted), "episodes": int(info.get("total_episodes", 0))},
        "checkpoints": [str(Path(value).expanduser()) for value in checkpoints],
        "ensemble_size": len(adapter.items),
        "per_joint_mae": np.mean(np.abs(error), axis=0).tolist(),
        "per_joint_rmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "maximum_abs_predicted_velocity": np.max(np.abs(predicted), axis=0).tolist(),
        "per_joint_ensemble_std_mean": np.mean(uncertainty, axis=0).tolist(),
        "mean_inference_latency_ms": float(np.mean(latencies) * 1000),
        "action_reconstruction": reconstruction_reports,
        "force_prediction": force_report,
        "figures": [str(path) for path in sorted(plot_root.glob("*.png"))],
    }
    write_json(evaluation_cfg["output"], result)
    print(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_runner evaluate")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    evaluate(args.config)


if __name__ == "__main__":
    main()
