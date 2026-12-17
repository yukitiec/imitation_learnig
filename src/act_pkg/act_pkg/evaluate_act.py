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

from .common import finite_difference, load_yaml, lowpass_zero_phase, write_json
from .splits import select_episode_directories, validate_disjoint_splits

DOF = 6
JOINT_LABELS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)
MODEL_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise KeyError(f"Missing required setting: {section}.{key}")
    return mapping[key]


def six_vector(value: Any, name: str, *, positive: bool = True) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (DOF,) or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must contain six finite values")
    if positive and np.any(vector <= 0.0):
        raise ValueError(f"{name} must contain six positive values")
    return vector


def resolve_validation_dataset(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Use dataset.yaml validation split; fall back to evaluate_act.yaml."""
    evaluation_dataset = dict(require(config, "dataset", "root"))
    dataset_path = config_path.with_name("dataset.yaml")
    if not dataset_path.is_file():
        root = Path(require(evaluation_dataset, "root", "dataset")).expanduser().resolve()
        return {
            "repo_id": str(require(evaluation_dataset, "repo_id", "dataset")),
            "root": root,
            "raw_root": Path(require(evaluation_dataset, "raw_root", "dataset")),
            "fps": float(require(evaluation_dataset, "fps", "dataset")),
            "raw_episodes": [],
            "source": str(config_path),
        }

    dataset_document = load_yaml(dataset_path)
    dataset_config = require(dataset_document, "dataset", str(dataset_path))
    splits = require(dataset_config, "splits", "dataset")
    validate_disjoint_splits(splits)
    validation = require(splits, "validation", "dataset.splits")
    raw_root = Path(require(dataset_config, "raw_root", "dataset")).expanduser().resolve()
    raw_episodes = select_episode_directories(
        raw_root,
        str(dataset_config.get("episode_glob", "episode_*")),
        require(validation, "ranges", "dataset.splits.validation"),
    )
    return {
        "repo_id": str(require(validation, "repo_id", "dataset.splits.validation")),
        "root": Path(
            require(validation, "output_root", "dataset.splits.validation")
        ).expanduser().resolve(),
        "raw_root": raw_root,
        "fps": float(require(dataset_config, "fps", "dataset")),
        "raw_episodes": raw_episodes,
        "ranges": validation["ranges"],
        "source": str(dataset_path),
    }


def validate_lerobot_dataset_root(root: Path) -> None:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(
            f"Validation LeRobot dataset is missing {info_path}. "
            "Convert the validation split first with: "
            "act_runner convert --config /workspace/src/act_pkg/config/dataset.yaml "
            "--split validation"
        )


def read_raw_episode(episode_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    csv_path = episode_dir / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 3:
        raise ValueError(f"Episode needs at least three rows: {episode_dir}")
    times = np.asarray([float(row["time"]) for row in rows], dtype=np.float64)
    positions = np.asarray(
        [[float(row[f"q_robot_{joint}"]) for joint in range(DOF)] for row in rows],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(times)) or np.any(~np.isfinite(positions)):
        raise ValueError(f"Non-finite data in {episode_dir}")
    if abs(times[0]) > 1e-6 or np.any(np.diff(times) <= 0.0):
        raise ValueError(f"Invalid elapsed times in {episode_dir}")
    return times, positions


def style_axis(axis: plt.Axes, ylabel: str, *, xlabel: str | None = None) -> None:
    axis.set_ylabel(ylabel, fontsize=16, fontweight="bold")
    if xlabel is not None:
        axis.set_xlabel(xlabel, fontsize=16, fontweight="bold")
    axis.tick_params(axis="both", which="major", labelsize=13, width=1.5, length=6)
    axis.tick_params(axis="both", which="minor", labelsize=11, width=1.2, length=3)
    for tick_label in (*axis.get_xticklabels(), *axis.get_yticklabels()):
        tick_label.set_fontweight("bold")
    for spine in axis.spines.values():
        spine.set_linewidth(1.5)
    axis.grid(True, alpha=0.3, linewidth=1.0)


def save_joint_figure(
    times: np.ndarray,
    primary: np.ndarray,
    output_path: Path,
    title: str,
    ylabel: str,
    *,
    secondary: np.ndarray | None = None,
    primary_label: str = "Ground truth",
    secondary_label: str = "Reconstructed",
) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True)
    axes_flat = axes.ravel()
    for joint, axis in enumerate(axes_flat):
        axis.plot(
            times,
            primary[:, joint],
            linewidth=2.2,
            label=primary_label,
        )
        if secondary is not None:
            axis.plot(
                times,
                secondary[:, joint],
                linewidth=2.0,
                linestyle="--",
                label=secondary_label,
            )
        axis.set_title(JOINT_LABELS[joint], fontsize=16, fontweight="bold")
        style_axis(
            axis,
            ylabel,
            xlabel="Elapsed time [s]" if joint >= 4 else None,
        )
        if joint == 0:
            legend = axis.legend(fontsize=13, frameon=True)
            for text in legend.get_texts():
                text.set_fontweight("bold")
    figure.suptitle(title, fontsize=20, fontweight="bold")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def integrate_velocity(
    initial_position: np.ndarray,
    velocity: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    if velocity.shape != (len(times), DOF):
        raise ValueError(
            f"Velocity shape {velocity.shape} does not match ({len(times)}, {DOF})"
        )
    reconstructed = np.empty_like(velocity, dtype=np.float64)
    reconstructed[0] = initial_position
    delta_time = np.diff(times)
    # Trapezoidal integration reduces the phase error relative to forward Euler.
    increments = 0.5 * (velocity[:-1] + velocity[1:]) * delta_time[:, None]
    reconstructed[1:] = initial_position + np.cumsum(increments, axis=0)
    return reconstructed


def plot_episode_reconstruction(
    episode_dir: Path,
    output_dir: Path,
    predicted_velocity: np.ndarray,
    lowpass_hz: float,
    limits: np.ndarray,
) -> dict[str, Any]:
    times, ground_truth_position = read_raw_episode(episode_dir)
    if len(predicted_velocity) != len(times):
        raise ValueError(
            f"Prediction/frame mismatch for {episode_dir.name}: "
            f"{len(predicted_velocity)} predictions versus {len(times)} raw frames"
        )

    measured_hz = float(1.0 / np.median(np.diff(times)))
    raw_ground_truth_velocity = finite_difference(ground_truth_position, times)
    ground_truth_velocity = lowpass_zero_phase(
        raw_ground_truth_velocity, lowpass_hz, measured_hz
    )
    clipped_predicted_velocity = np.clip(predicted_velocity, -limits, limits)
    reconstructed_position = integrate_velocity(
        ground_truth_position[0], clipped_predicted_velocity, times
    )
    reconstruction_error = reconstructed_position - ground_truth_position

    ground_truth_acceleration = finite_difference(ground_truth_velocity, times)
    predicted_acceleration = finite_difference(clipped_predicted_velocity, times)

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / episode_dir.name
    paths = {
        "joint_angles": prefix.with_name(f"{episode_dir.name}_01_joint_angles.png"),
        "joint_angle_error": prefix.with_name(
            f"{episode_dir.name}_02_joint_angle_error.png"
        ),
        "joint_velocity": prefix.with_name(f"{episode_dir.name}_03_joint_velocity.png"),
        "joint_acceleration": prefix.with_name(
            f"{episode_dir.name}_04_joint_acceleration.png"
        ),
    }

    save_joint_figure(
        times,
        ground_truth_position,
        paths["joint_angles"],
        f"Joint-angle reconstruction: {episode_dir.name}",
        "Joint angle [rad]",
        secondary=reconstructed_position,
    )
    save_joint_figure(
        times,
        reconstruction_error,
        paths["joint_angle_error"],
        f"Joint-angle reconstruction error: {episode_dir.name}",
        "Error [rad]",
        primary_label="Reconstructed - ground truth",
    )
    save_joint_figure(
        times,
        ground_truth_velocity,
        paths["joint_velocity"],
        f"Joint velocity: {episode_dir.name}",
        "Joint velocity [rad/s]",
        secondary=clipped_predicted_velocity,
        secondary_label="ACT prediction",
    )
    save_joint_figure(
        times,
        ground_truth_acceleration,
        paths["joint_acceleration"],
        f"Joint acceleration: {episode_dir.name}",
        "Joint acceleration [rad/s²]",
        secondary=predicted_acceleration,
        secondary_label="ACT-derived",
    )

    return {
        "episode": episode_dir.name,
        "frames": int(len(times)),
        "measured_fps": measured_hz,
        "maximum_gap_sec": float(np.max(np.diff(times))),
        "figures": {name: str(path) for name, path in paths.items()},
        "joint_angle_rmse": np.sqrt(
            np.mean(reconstruction_error ** 2, axis=0)
        ).tolist(),
        "joint_angle_max_abs_error": np.max(
            np.abs(reconstruction_error), axis=0
        ).tolist(),
        "velocity_rmse": np.sqrt(
            np.mean(
                (clipped_predicted_velocity - ground_truth_velocity) ** 2,
                axis=0,
            )
        ).tolist(),
        "acceleration_rmse": np.sqrt(
            np.mean(
                (predicted_acceleration - ground_truth_acceleration) ** 2,
                axis=0,
            )
        ).tolist(),
        "predicted_velocity_clipped_fraction": np.mean(
            np.abs(predicted_velocity) > limits, axis=0
        ).tolist(),
    }


def checkpoint_has_weights(path: Path) -> bool:
    return path.is_dir() and any((path / name).is_file() for name in MODEL_FILENAMES)


def resolve_checkpoint(path: Path) -> Path:
    candidate = path.expanduser().resolve()
    if checkpoint_has_weights(candidate):
        return candidate

    # Accept a checkpoint directory containing pretrained_model.
    nested = candidate / "pretrained_model"
    if checkpoint_has_weights(nested):
        return nested

    raise FileNotFoundError(
        f"No loadable policy weights found under {candidate}. Expected one of "
        f"{MODEL_FILENAMES}, possibly inside pretrained_model/."
    )


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def episode_index_array(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value).reshape(-1).astype(np.int64)


@torch.inference_mode()
def evaluate(config_path: str) -> None:
    path = Path(config_path).expanduser().resolve()
    config = load_yaml(path)
    eval_config = require(config, "evaluation", "root")
    dataset_config = resolve_validation_dataset(path, config)
    validate_lerobot_dataset_root(dataset_config["root"])

    device = torch.device(str(eval_config.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested, but CUDA is unavailable")

    velocity_limits = six_vector(
        require(eval_config, "maximum_joint_velocity", "evaluation"),
        "evaluation.maximum_joint_velocity",
    )
    acceleration_limits = six_vector(
        require(eval_config, "maximum_joint_acceleration", "evaluation"),
        "evaluation.maximum_joint_acceleration",
    )
    uncertainty_limits = six_vector(
        require(eval_config, "uncertainty_stop_threshold", "evaluation"),
        "evaluation.uncertainty_stop_threshold",
    )

    reconstruction_config = require(eval_config, "reconstruction", "evaluation")
    reconstruction_limits = six_vector(
        require(reconstruction_config, "action_abs_limits", "evaluation.reconstruction"),
        "evaluation.reconstruction.action_abs_limits",
    )
    plot_directory = Path(
        require(reconstruction_config, "plot_directory", "evaluation.reconstruction")
    ).expanduser().resolve()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy

    # The converted validation dataset contains validation episodes only.
    # Evaluate every frame; do not re-filter by raw episode number or by a
    # train-dataset episode_index.
    dataset = LeRobotDataset(
        dataset_config["repo_id"],
        root=dataset_config["root"],
    )
    if len(dataset) == 0:
        raise ValueError("Validation dataset contains no frames")

    loader = DataLoader(
        dataset,
        batch_size=int(eval_config.get("batch_size", 1)),
        shuffle=False,
        num_workers=int(eval_config.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
    )

    checkpoint_paths = [
        resolve_checkpoint(Path(value))
        for value in require(eval_config, "checkpoints", "evaluation")
    ]
    if not checkpoint_paths:
        raise ValueError("evaluation.checkpoints must not be empty")

    from .optflow import resolve_image_processing
    image_method, _ = resolve_image_processing(load_yaml(dataset_config["source"])["dataset"])
    expected = {"observation.images.left", "observation.images.right"}
    if image_method == "dis":
        expected |= {"observation.images.left_flow", "observation.images.right_flow"}
    policies = []
    for checkpoint in checkpoint_paths:
        policy = ACTPolicy.from_pretrained(checkpoint)
        if set(policy.config.image_features) != expected:
            raise ValueError("Checkpoint image features do not match evaluation dataset mode")
        policy.eval().to(device)
        policies.append(policy)

    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    uncertainties: list[np.ndarray] = []
    latency_by_model: list[list[float]] = [[] for _ in policies]
    episode_ids: list[int] = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        target = batch["action"]
        model_predictions = []

        for model_index, policy in enumerate(policies):
            policy.reset()
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            prediction = policy.select_action(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_by_model[model_index].append(
                (time.perf_counter() - started) * 1000.0
            )
            model_predictions.append(prediction)

        stacked = torch.stack(model_predictions)
        mean_prediction = stacked.mean(dim=0)
        std_prediction = (
            stacked.std(dim=0, unbiased=True)
            if len(policies) > 1
            else torch.zeros_like(mean_prediction)
        )
        predictions.append(mean_prediction.cpu().numpy())
        uncertainties.append(std_prediction.cpu().numpy())
        targets.append(target.cpu().numpy())
        episode_ids.extend(episode_index_array(batch["episode_index"]).tolist())

    predicted = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    uncertainty = np.concatenate(uncertainties, axis=0)
    error = predicted - target

    acceleration_rows = []
    episode_ids_array = np.asarray(episode_ids)
    for episode_index in sorted(set(episode_ids)):
        episode_prediction = predicted[episode_ids_array == episode_index]
        if len(episode_prediction) > 1:
            acceleration_rows.append(
                np.diff(episode_prediction, axis=0) * dataset_config["fps"]
            )
    acceleration = (
        np.concatenate(acceleration_rows, axis=0)
        if acceleration_rows
        else np.empty((0, DOF), dtype=np.float64)
    )

    # Match each validation LeRobot episode index to the raw validation episode
    # selected from dataset.yaml. Conversion preserves this sorted order.
    raw_episodes = dataset_config["raw_episodes"]
    internal_episode_indices = sorted(set(episode_ids))
    if len(raw_episodes) != len(internal_episode_indices):
        raise ValueError(
            "Validation episode mapping mismatch: "
            f"{len(raw_episodes)} raw episodes versus "
            f"{len(internal_episode_indices)} LeRobot episodes"
        )

    reconstruction_reports = []
    for raw_episode, episode_index in zip(
        raw_episodes, internal_episode_indices, strict=True
    ):
        mask = episode_ids_array == episode_index
        reconstruction_reports.append(
            plot_episode_reconstruction(
                raw_episode,
                plot_directory,
                predicted[mask],
                float(reconstruction_config.get("lowpass_hz", 8.0)),
                reconstruction_limits,
            )
        )

    per_episode_metrics: dict[str, Any] = {}
    for episode_index in sorted(set(episode_ids)):
        mask = episode_ids_array == episode_index
        episode_error = error[mask]
        per_episode_metrics[str(episode_index)] = {
            "frames": int(np.sum(mask)),
            "per_joint_mae": np.mean(np.abs(episode_error), axis=0).tolist(),
            "per_joint_rmse": np.sqrt(
                np.mean(episode_error ** 2, axis=0)
            ).tolist(),
        }

    metrics = {
        "validation_dataset": {
            "repo_id": dataset_config["repo_id"],
            "root": str(dataset_config["root"]),
            "ranges": dataset_config.get("ranges"),
            "configuration_source": dataset_config["source"],
            "frames": int(len(predicted)),
            "episodes": int(len(set(episode_ids))),
        },
        "checkpoints": [str(path) for path in checkpoint_paths],
        "ensemble_size": len(policies),
        "per_joint_mae": np.mean(np.abs(error), axis=0).tolist(),
        "per_joint_rmse": np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
        "maximum_abs_predicted_velocity": np.max(
            np.abs(predicted), axis=0
        ).tolist(),
        "velocity_limit_violation_fraction": np.mean(
            np.abs(predicted) > velocity_limits, axis=0
        ).tolist(),
        "acceleration_limit_violation_fraction": (
            np.mean(np.abs(acceleration) > acceleration_limits, axis=0).tolist()
            if len(acceleration)
            else [0.0] * DOF
        ),
        "mean_inference_latency_ms_per_model": [
            float(np.mean(values)) for values in latency_by_model
        ],
        "mean_ensemble_inference_latency_ms": float(
            sum(np.mean(values) for values in latency_by_model)
        ),
        "per_joint_ensemble_std_mean": np.mean(
            uncertainty, axis=0
        ).tolist(),
        "uncertainty_threshold_exceedance_fraction": np.mean(
            uncertainty > uncertainty_limits, axis=0
        ).tolist(),
        "per_episode": per_episode_metrics,
        "action_reconstruction": reconstruction_reports,
    }

    output_path = Path(require(eval_config, "output", "evaluation")).expanduser().resolve()
    write_json(output_path, metrics)
    print(json.dumps(metrics, indent=2))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate ACT on the converted validation-only LeRobot split."
    )
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args(argv)
    evaluate(arguments.config)


if __name__ == "__main__":
    main()
