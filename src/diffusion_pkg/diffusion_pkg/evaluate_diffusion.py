from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import load_yaml, write_json
from .evaluation_policy_adapter import OfflineDiffusionPolicyAdapter, resolve_pretrained_model

DOF = 6
JOINT_LABELS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
FT_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
FT_UNITS = ("N", "N", "N", "N m", "N m", "N m")


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def parse_episode_names(ranges: Any) -> list[str]:
    if not isinstance(ranges, list) or not ranges:
        return []
    names: list[str] = []
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Episode range must be [first,last], got {value!r}")
        first, last = map(int, value)
        if first < 0 or last < first:
            raise ValueError(f"Invalid episode range: {value!r}")
        names.extend(f"episode_{index:06d}" for index in range(first, last + 1))
    return names


def verify_dataset(root: Path, expected_state_dim: int) -> dict[str, Any]:
    path = root / "meta" / "info.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    info = json.loads(path.read_text(encoding="utf-8"))
    shape = info.get("features", {}).get("observation.state", {}).get("shape")
    if shape != [expected_state_dim]:
        raise ValueError(
            f"Dataset {root} has observation.state shape {shape}; "
            f"checkpoint expects [{expected_state_dim}]"
        )
    action_shape = info.get("features", {}).get("action", {}).get("shape")
    if action_shape != [DOF]:
        raise ValueError(f"Dataset action shape must be [{DOF}], got {action_shape}")
    return info


def style_axis(axis: plt.Axes, ylabel: str, xlabel: str | None = None) -> None:
    axis.set_ylabel(ylabel, fontsize=16, fontweight="bold")
    if xlabel:
        axis.set_xlabel(xlabel, fontsize=16, fontweight="bold")
    axis.tick_params(axis="both", labelsize=13, width=1.5, length=6)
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
    ylabel_factory: Callable[[int], str],
    labels: tuple[str, ...],
    *,
    secondary: np.ndarray | None = None,
    primary_label: str = "Ground truth",
    secondary_label: str = "Prediction",
) -> None:
    if primary.ndim != 2 or primary.shape[1] != DOF:
        raise ValueError(f"primary must have shape [N,{DOF}], got {primary.shape}")
    if secondary is not None and secondary.shape != primary.shape:
        raise ValueError(f"secondary shape {secondary.shape} != {primary.shape}")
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


def read_raw_positions(raw_root: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    path = raw_root / name / "data.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError(f"Raw episode has fewer than two rows: {path}")
    time_key = "time" if "time" in rows[0] else "elapsed_time"
    times = np.asarray([float(row[time_key]) for row in rows], dtype=np.float64)
    candidates = (
        tuple(f"q_robot_{index}" for index in range(DOF)),
        tuple(f"q{index}" for index in range(DOF)),
    )
    columns = next((value for value in candidates if all(key in rows[0] for key in value)), None)
    if columns is None:
        raise ValueError(f"No recognized six-joint columns in {path}")
    positions = np.asarray([[float(row[key]) for key in columns] for row in rows])
    if not np.isfinite(times).all() or not np.isfinite(positions).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"Invalid raw trajectory in {path}")
    return times, positions


def integrate_velocity(initial: np.ndarray, velocity: np.ndarray, times: np.ndarray) -> np.ndarray:
    result = np.empty_like(velocity, dtype=np.float64)
    result[0] = initial
    result[1:] = initial + np.cumsum(
        0.5 * (velocity[:-1] + velocity[1:]) * np.diff(times)[:, None], axis=0
    )
    return result


def assemble_diffusion_images(batch: dict[str, Any], image_features: list[str]) -> None:
    if not image_features:
        return
    images = []
    for key in image_features:
        value = batch[key]
        if value.ndim == 4:
            value = value.unsqueeze(1)
        if value.ndim != 5:
            raise ValueError(f"{key} must be [B,C,H,W] or [B,S,C,H,W], got {tuple(value.shape)}")
        images.append(value)
    batch["observation.images"] = torch.stack(images, dim=2)


def evaluate_force_head(
    checkpoint: Path,
    dataset_cfg: dict[str, Any],
    evaluation_cfg: dict[str, Any],
    plot_root: Path,
) -> dict[str, Any] | None:
    head_path = checkpoint.parent / "force_dream_head.pt"
    if not head_path.is_file():
        return None

    required = ("prepared_root", "training_stats_root", "episode_ranges", "fps")
    missing = [key for key in required if key not in dataset_cfg]
    if missing:
        raise ValueError(f"Force-dream evaluation requires dataset fields: {missing}")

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
    delta |= {
        key: [index / fps for index in policy.config.observation_delta_indices]
        for key in policy.config.image_features
    }
    base = LeRobotDataset(
        str(dataset_cfg["repo_id"]),
        root=Path(dataset_cfg["root"]),
        delta_timestamps=delta,
    )
    horizon = int(policy.config.horizon)
    dataset = ForceDreamingDataset(
        base,
        dataset_cfg["prepared_root"],
        horizon,
        parse_episode_names(dataset_cfg["episode_ranges"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(evaluation_cfg.get("batch_size", 1)),
        shuffle=False,
        num_workers=int(evaluation_cfg.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
    )
    model = ForceDreamingDiffusion(policy, horizon).to(device).eval()

    stats_path = Path(dataset_cfg["training_stats_root"]) / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    mean = torch.as_tensor(stats["observation.state"]["mean"][-DOF:], device=device).float()
    std = torch.as_tensor(stats["observation.state"]["std"][-DOF:], device=device).float().clamp_min(1e-6)

    predicted_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    valid_rows: list[np.ndarray] = []
    head_loaded = False
    state = torch.load(head_path, map_location=device, weights_only=True)
    with torch.inference_mode():
        for raw in loader:
            target = raw.pop("future_ft").to(device).float()
            pad = raw.pop("future_ft_is_pad").to(device).bool()
            #normalize input states.
            batch = preprocessor(raw)
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            assemble_diffusion_images(batch, list(policy.config.image_features))
            conditioning = model.policy.diffusion._prepare_global_conditioning(batch)
            if not head_loaded:
                model.force_head(conditioning)
                model.force_head.load_state_dict(state, strict=True)
                head_loaded = True
            prediction = model.force_head(conditioning).reshape(conditioning.shape[0], horizon, DOF)
            # denormalize.
            prediction = prediction * std + mean
            predicted_rows.append(prediction.cpu().numpy())
            target_rows.append(target.cpu().numpy())
            valid_rows.append((~pad).cpu().numpy())

    predicted = np.concatenate(predicted_rows)
    target = np.concatenate(target_rows)
    valid = np.concatenate(valid_rows)
    error = predicted - target
    mask = valid[..., None]
    count = mask.sum(axis=(0, 1)).clip(min=1)
    mae = (np.abs(error) * mask).sum(axis=(0, 1)) / count
    rmse = np.sqrt(((error**2) * mask).sum(axis=(0, 1)) / count)
    horizon_mae = np.asarray([
        np.abs(error[:, step][valid[:, step]]).mean(axis=0)
        if valid[:, step].any() else np.full(DOF, np.nan)
        for step in range(horizon)
    ])
    horizon_rmse = np.asarray([
        np.sqrt((error[:, step][valid[:, step]] ** 2).mean(axis=0))
        if valid[:, step].any() else np.full(DOF, np.nan)
        for step in range(horizon)
    ])
    seconds = (np.arange(horizon) + 1) / fps
    save_six_panel(seconds, horizon_mae, plot_root / "force_prediction_mae_by_horizon.png", "Future F/T prediction MAE by horizon", lambda i: f"MAE [{FT_UNITS[i]}]", FT_LABELS, primary_label="MAE")
    save_six_panel(seconds, horizon_rmse, plot_root / "force_prediction_rmse_by_horizon.png", "Future F/T prediction RMSE by horizon", lambda i: f"RMSE [{FT_UNITS[i]}]", FT_LABELS, primary_label="RMSE")
    trajectory_time = np.arange(len(predicted)) / fps
    save_six_panel(trajectory_time, target[:, 0], plot_root / "force_prediction_t_plus_1.png", "Future F/T prediction at t+1", lambda i: f"{FT_LABELS[i]} [{FT_UNITS[i]}]", FT_LABELS, secondary=predicted[:, 0], secondary_label="Predicted")
    save_six_panel(trajectory_time, error[:, 0], plot_root / "force_prediction_error_t_plus_1.png", "Future F/T prediction error at t+1", lambda i: f"Error [{FT_UNITS[i]}]", FT_LABELS, primary_label="Predicted - target")
    return {
        "per_axis_mae": mae.tolist(),
        "per_axis_rmse": rmse.tolist(),
        "figures": [str(path) for path in sorted(plot_root.glob("force_*.png"))],
    }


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

    adapter = OfflineDiffusionPolicyAdapter(
        checkpoints,
        str(evaluation_cfg.get("device", "cuda")),
    )
    info = verify_dataset(root, adapter.expected_state_dim)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(str(dataset_cfg["repo_id"]), root=root)
    loader = DataLoader(
        dataset,
        batch_size=int(evaluation_cfg.get("batch_size", 1)),
        shuffle=False,
        num_workers=int(evaluation_cfg.get("num_workers", 4)),
        pin_memory=adapter.device.type == "cuda",
    )

    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    uncertainties: list[np.ndarray] = []
    episode_ids: list[int] = []
    latencies: list[float] = []
    max_samples = evaluation_cfg.get("max_samples")
    processed = 0
    for raw in loader:
        target = torch.as_tensor(raw["action"]).cpu().numpy()
        if target.ndim == 3:
            target = target[:, 0, :]
        observations = {key: value for key, value in raw.items() if key.startswith("observation.")}
        if adapter.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        prediction, uncertainty = adapter.predict_batch(observations)
        if adapter.device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - started)
        predictions.append(prediction)
        targets.append(target)
        uncertainties.append(uncertainty)
        episode_ids.extend(int(value) for value in torch.as_tensor(raw["episode_index"]).reshape(-1).tolist())
        processed += len(target)
        if max_samples is not None and processed >= int(max_samples):
            break

    predicted = np.concatenate(predictions)[:processed]
    target = np.concatenate(targets)[:processed]
    uncertainty = np.concatenate(uncertainties)[:processed]
    ids = np.asarray(episode_ids[:processed])
    if predicted.shape != target.shape:
        raise ValueError(f"Prediction/target shape mismatch: {predicted.shape} vs {target.shape}")
    error = predicted - target
    fps = float(dataset_cfg.get("fps", info.get("fps", 60)))
    sample_time = np.arange(len(predicted)) / fps
    save_six_panel(sample_time, target, plot_root / "action_prediction.png", "Diffusion Policy action prediction", lambda _: "Joint velocity [rad/s]", JOINT_LABELS, secondary=predicted)
    save_six_panel(sample_time, error, plot_root / "action_prediction_error.png", "Diffusion Policy action error", lambda _: "Error [rad/s]", JOINT_LABELS, primary_label="Predicted - target")
    save_six_panel(sample_time, uncertainty, plot_root / "ensemble_uncertainty.png", "Diffusion Policy ensemble uncertainty", lambda _: "Std. dev. [rad/s]", JOINT_LABELS, primary_label="Ensemble standard deviation")

    reconstruction_reports: list[dict[str, Any]] = []
    raw_root = Path(dataset_cfg.get("raw_root", ""))
    names = parse_episode_names(dataset_cfg.get("episode_ranges"))
    unique_ids = sorted(set(ids.tolist()))
    if raw_root.is_dir() and names:
        if len(names) != len(unique_ids):
            raise ValueError(f"episode_ranges yields {len(names)} episodes but dataset contains {len(unique_ids)}")
        for name, internal_id in zip(names, unique_ids, strict=True):
            times, positions = read_raw_positions(raw_root, name)
            velocity = predicted[ids == internal_id]
            length = min(len(times), len(velocity))
            times, positions, velocity = times[:length], positions[:length], velocity[:length]
            reconstructed = integrate_velocity(positions[0], velocity, times)
            save_six_panel(times, positions, plot_root / f"{name}_joint_reconstruction.png", f"Joint-angle reconstruction: {name}", lambda _: "Joint angle [rad]", JOINT_LABELS, secondary=reconstructed, secondary_label="Reconstructed")
            save_six_panel(times, reconstructed - positions, plot_root / f"{name}_joint_reconstruction_error.png", f"Joint-angle reconstruction error: {name}", lambda _: "Error [rad]", JOINT_LABELS, primary_label="Reconstructed - ground truth")
            reconstruction_reports.append({
                "episode": name,
                "joint_angle_rmse": np.sqrt(np.mean((reconstructed - positions) ** 2, axis=0)).tolist(),
            })

    checkpoint = resolve_pretrained_model(checkpoints[0])
    force_report = evaluate_force_head(checkpoint, dataset_cfg, evaluation_cfg, plot_root)
    latency_array = np.asarray(latencies, dtype=np.float64) * 1000.0
    result = {
        "dataset": {
            "repo_id": dataset_cfg["repo_id"],
            "root": str(root),
            "state_dim": adapter.expected_state_dim,
            "frames": len(predicted),
            "episodes": int(info.get("total_episodes", 0)),
        },
        "checkpoints": [str(resolve_pretrained_model(value)) for value in checkpoints],
        "ensemble_size": adapter.ensemble_size,
        "num_inference_steps": adapter.num_inference_steps,
        "per_joint_mae": np.mean(np.abs(error), axis=0).tolist(),
        "per_joint_rmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "maximum_abs_predicted_velocity": np.max(np.abs(predicted), axis=0).tolist(),
        "per_joint_ensemble_std_mean": np.mean(uncertainty, axis=0).tolist(),
        "inference_latency_ms": {
            "mean": float(latency_array.mean()),
            "p50": float(np.percentile(latency_array, 50)),
            "p95": float(np.percentile(latency_array, 95)),
            "p99": float(np.percentile(latency_array, 99)),
            "maximum": float(latency_array.max()),
        },
        "action_reconstruction": reconstruction_reports,
        "force_prediction": force_report,
        "figures": [str(path) for path in sorted(plot_root.glob("*.png"))],
    }
    write_json(output_path, result)
    print(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_runner evaluate")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    evaluate(args.config)


if __name__ == "__main__":
    main()
