from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import shutil
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, UnidentifiedImageError

from .common import (
    JOINT_NAMES,
    finite_difference,
    load_yaml,
    lowpass_zero_phase,
    write_json,
)
from .optflow import (
    DISConfig,
    DISProcessor,
    resolve_image_processing,
    flow_feature_names,
)
from .splits import select_episode_directories, validate_disjoint_splits

DOF = 6
DEFAULT_IMAGE_SIZE = (512, 512)
DEFAULT_TASK = "bat the ball"

BASE_REQUIRED_COLUMNS = {
    "time",
    "frame_index",
    "stamp_ns",
    "camera_source",
    "image1_path",
    "image2_path",
    *{f"q_robot_{joint}" for joint in range(DOF)},
}

OPTIONAL_COLUMN_GROUPS: dict[str, tuple[str, ...]] = {
    "use_ee_pose": ("ee_x", "ee_y", "ee_z", "ee_qx", "ee_qy", "ee_qz", "ee_qw"),
    "use_ee_twist": ("ee_vx", "ee_vy", "ee_vz", "ee_wx", "ee_wy", "ee_wz"),
    "use_ft": ("fx", "fy", "fz", "tx", "ty", "tz"),
}


@dataclass(frozen=True)
class PreparedEpisode:
    path: Path
    rows: list[dict[str, str]]
    times: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    report: dict[str, Any]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def required_columns(dataset_config: dict[str, Any]) -> set[str]:
    columns = set(BASE_REQUIRED_COLUMNS)
    source = dataset_config.get("action_source", "q_gello_velocity")
    if source not in ("q_gello_velocity", "q_robot_velocity"):
        raise ValueError("dataset.action_source must be q_gello_velocity or q_robot_velocity")
    if source == "q_gello_velocity":
        columns.update(f"q_gello_{joint}" for joint in range(DOF))
    for flag, group in OPTIONAL_COLUMN_GROUPS.items():
        if bool(dataset_config.get(flag, False)):
            columns.update(group)
    return columns


def finite_float(
    row: dict[str, str], key: str, episode: Path, row_index: int
) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid numeric value for '{key}' in {episode.name}, row {row_index}"
        ) from error
    if not np.isfinite(value):
        raise ValueError(
            f"Non-finite value for '{key}' in {episode.name}, row {row_index}"
        )
    return value


def read_episode(
    episode: Path, dataset_config: dict[str, Any]
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    csv_path = episode / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    with csv_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fieldnames = set(reader.fieldnames or [])

    if len(rows) < 3:
        raise ValueError(f"Episode needs at least three frames: {episode}")

    missing = sorted(required_columns(dataset_config) - fieldnames)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")

    times = np.asarray(
        [finite_float(row, "time", episode, index) for index, row in enumerate(rows)],
        dtype=np.float64,
    )
    if abs(times[0]) > 1e-6:
        raise ValueError(f"First elapsed time must be zero in {episode}")
    intervals = np.diff(times)
    if np.any(intervals <= 0.0):
        raise ValueError(f"Elapsed time must be strictly increasing in {episode}")

    states = np.empty((len(rows), DOF), dtype=np.float64)
    previous_stamp_ns: int | None = None

    for row_index, row in enumerate(rows):
        try:
            frame_index = int(row["frame_index"])
            stamp_ns = int(row["stamp_ns"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid frame_index or stamp_ns in {episode.name}, row {row_index}"
            ) from error

        if frame_index != row_index:
            raise ValueError(
                f"Non-contiguous frame_index in {episode}: row {row_index}, "
                f"value {frame_index}"
            )
        if previous_stamp_ns is not None and stamp_ns <= previous_stamp_ns:
            raise ValueError(f"stamp_ns must be strictly increasing in {episode}")
        previous_stamp_ns = stamp_ns

        for key in ("image1_path", "image2_path"):
            relative_path = Path(row[key])
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(
                    f"Unsafe relative image path in {episode.name}, row {row_index}: "
                    f"{relative_path}"
                )
            image_path = episode / relative_path
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

        for joint in range(DOF):
            states[row_index, joint] = finite_float(
                row, f"q_robot_{joint}", episode, row_index
            )

    return rows, times, states


def build_features(
    height: int,
    width: int,
    use_pose: bool,
    use_twist: bool,
    use_ft: bool,
    use_dis: bool = False,
) -> dict[str, Any]:
    features: dict[str, Any] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (DOF,),
            "names": {"axes": JOINT_NAMES},
        },
        "observation.images.left": {
            "dtype": "image",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.right": {
            "dtype": "image",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
        "action": {
            "dtype": "float32",
            "shape": (DOF,),
            "names": {"axes": [f"{name}_velocity" for name in JOINT_NAMES]},
        },
    }

    if use_pose:
        features["observation.ee_pose"] = {
            "dtype": "float32",
            "shape": (7,),
            "names": {"axes": list(OPTIONAL_COLUMN_GROUPS["use_ee_pose"])},
        }
    if use_twist:
        features["observation.ee_twist"] = {
            "dtype": "float32",
            "shape": (DOF,),
            "names": {"axes": ["vx", "vy", "vz", "wx", "wy", "wz"]},
        }
    if use_ft:
        features["observation.ft"] = {
            "dtype": "float32",
            "shape": (DOF,),
            "names": {"axes": ["fx", "fy", "fz", "tx", "ty", "tz"]},
        }

    if use_dis:
        for name in flow_feature_names():
            features[name] = {"dtype": "image", "shape": (height, width, 3),
                              "names": ["height", "width", "channels"]}
    return features


def create_lerobot_dataset(
    repo_id: str,
    root: Path,
    fps: int,
    features: dict[str, Any],
    use_videos: bool,
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    candidates = {
        "repo_id": repo_id,
        "root": root,
        "fps": fps,
        "robot_type": "ur5e",
        "features": features,
        "use_videos": use_videos,
    }
    signature = inspect.signature(LeRobotDataset.create)
    supported = {
        key: value for key, value in candidates.items() if key in signature.parameters
    }
    missing_required = {"repo_id", "fps", "features"} - supported.keys()
    if missing_required:
        raise RuntimeError(
            "Unsupported LeRobotDataset.create() API; missing parameters: "
            f"{sorted(missing_required)}. Signature: {signature}"
        )
    return LeRobotDataset.create(**supported)


def save_episode_compatibly(dataset) -> None:
    """Save the buffered episode using only arguments supported by LeRobot."""
    signature = inspect.signature(dataset.save_episode)
    kwargs: dict[str, Any] = {}
    if "parallel_encoding" in signature.parameters:
        kwargs["parallel_encoding"] = True
    # task is intentionally not passed here. It is included in every frame.
    dataset.save_episode(**kwargs)


def clear_episode_buffer_compatibly(dataset) -> None:
    clear_method = getattr(dataset, "clear_episode_buffer", None)
    if clear_method is None:
        return
    signature = inspect.signature(clear_method)
    kwargs = {"delete_images": True} if "delete_images" in signature.parameters else {}
    clear_method(**kwargs)


def finalize_dataset_compatibly(dataset) -> None:
    finalize_method = getattr(dataset, "finalize", None)
    if callable(finalize_method):
        finalize_method()


def prepare_episode(
    episode: Path, dataset_config: dict[str, Any], limits: np.ndarray
) -> PreparedEpisode:
    rows, times, states = read_episode(episode, dataset_config)
    intervals = np.diff(times)
    measured_fps = float(1.0 / np.median(intervals))
    action_source = dataset_config.get("action_source", "q_gello_velocity")
    if action_source == "q_gello_velocity":
        # The state remains measured q_robot. Only the supervision trajectory
        # changes to the synchronized leader joint-position derivatives.
        leader = np.asarray([
            [finite_float(row, f"q_gello_{j}", episode, i) for j in range(DOF)]
            for i, row in enumerate(rows)
        ], dtype=np.float64)
        action_positions = leader
    elif action_source == "q_robot_velocity":
        action_positions = states
    else:
        raise ValueError(f"Unsupported action_source: {action_source}")
    # Existing common.finite_difference may handle wrapping. Preserve its
    # semantics and the same filtering for either label source.
    raw_actions = finite_difference(action_positions, times)
    filtered_actions = lowpass_zero_phase(
        raw_actions,
        float(dataset_config["action_lowpass_hz"]),
        measured_fps,
    )
    clipped_actions = np.clip(filtered_actions, -limits, limits)

    report = {
        "name": episode.name,
        "observation_source": "q_robot",
        "action_source": action_source,
        "action_units": "rad/s",
        "action_label_semantics": "derivative of synchronized leader/robot positions, not a position target",
        "frames": len(rows),
        "measured_fps": measured_fps,
        "maximum_gap_sec": float(np.max(intervals)),
        "mean_period_sec": float(np.mean(intervals)),
        "csv_sha256": file_sha256(episode / "data.csv"),
        "clipped_fraction": float(np.mean(np.abs(filtered_actions) > limits)),
        "clipped_fraction_per_joint": np.mean(
            np.abs(filtered_actions) > limits, axis=0
        ).tolist(),
        "raw_action_abs_max": np.max(np.abs(raw_actions), axis=0).tolist(),
        "filtered_action_abs_max": np.max(
            np.abs(filtered_actions), axis=0
        ).tolist(),
    }
    return PreparedEpisode(
        episode, rows, times, states, clipped_actions, report
    )


def load_resized_rgb(path: Path, width: int, height: int) -> np.ndarray:
    try:
        with Image.open(path) as image:
            image.load()
            resized = image.convert("RGB").resize(
                (width, height), Image.Resampling.LANCZOS
            )
            return np.asarray(resized, dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"Could not decode image: {path}") from error


def vector(row: dict[str, str], keys: Iterable[str]) -> np.ndarray:
    values = np.asarray([float(row[key]) for key in keys], dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite optional observation values for keys: {list(keys)}")
    return values


def add_episode(
    dataset,
    prepared: PreparedEpisode,
    dataset_config: dict[str, Any],
    width: int,
    height: int,
) -> None:
    task = str(dataset_config.get("task", DEFAULT_TASK))

    method, dis_config = resolve_image_processing(dataset_config)
    processors = [DISProcessor(dis_config), DISProcessor(dis_config)] if method == 'dis' else []
    # Load the actual frame at t-3, not the last inference event. Never cross episodes.
    history = [deque(maxlen=dis_config.baseline_frames + 1) for _ in range(2)]
    try:
        for row, state, action in zip(
            prepared.rows,
            prepared.states,
            prepared.actions,
            strict=True,
        ):
            frame: dict[str, Any] = {
                "observation.state": state.astype(np.float32),
                "observation.images.left": load_resized_rgb(
                    prepared.path / row["image1_path"], width, height
                ),
                "observation.images.right": load_resized_rgb(
                    prepared.path / row["image2_path"], width, height
                ),
                "action": action.astype(np.float32),
                "task": task,
            }

            if method == "dis":
                for camera, (key, flow_key) in enumerate(zip(
                    ("observation.images.left", "observation.images.right"),
                    flow_feature_names(), strict=True)):
                    rgb = frame[key]
                    history[camera].append(rgb)
                    baseline_index = max(0, len(history[camera]) - 1 - dis_config.baseline_frames)
                    frame[flow_key] = processors[camera].process(history[camera][baseline_index], rgb)
            if dataset_config.get("use_ee_pose", False):
                frame["observation.ee_pose"] = vector(
                    row, OPTIONAL_COLUMN_GROUPS["use_ee_pose"]
                )
            if dataset_config.get("use_ee_twist", False):
                frame["observation.ee_twist"] = vector(
                    row, OPTIONAL_COLUMN_GROUPS["use_ee_twist"]
                )
            if dataset_config.get("use_ft", False):
                frame["observation.ft"] = vector(
                    row, OPTIONAL_COLUMN_GROUPS["use_ft"]
                )

            dataset.add_frame(frame)

        save_episode_compatibly(dataset)
    except Exception:
        clear_episode_buffer_compatibly(dataset)
        raise


def convert_split(
    split_name: str,
    split_config: dict[str, Any],
    dataset_config: dict[str, Any],
) -> dict[str, Any]:
    raw_root = Path(dataset_config["raw_root"])
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset root does not exist: {raw_root}")

    episodes = select_episode_directories(
        raw_root,
        dataset_config.get("episode_glob", "episode_*"),
        split_config["ranges"],
    )
    output_root = Path(split_config["output_root"])
    overwrite = bool(dataset_config.get("overwrite", False))

    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Converted {split_name} dataset already exists: {output_root}. "
                "Set dataset.overwrite=true to replace it."
            )
        shutil.rmtree(output_root)

    image_size = dataset_config.get("image_size", list(DEFAULT_IMAGE_SIZE))
    if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
        raise ValueError("dataset.image_size must be [height, width]")
    height, width = map(int, image_size)
    if height <= 0 or width <= 0:
        raise ValueError("dataset.image_size entries must be positive")

    nominal_fps = int(dataset_config["fps"])
    if nominal_fps <= 0:
        raise ValueError("dataset.fps must be positive")

    limits = np.asarray(dataset_config["action_abs_limits"], dtype=np.float64)
    if limits.shape != (DOF,) or np.any(~np.isfinite(limits)) or np.any(limits <= 0):
        raise ValueError(
            "dataset.action_abs_limits must contain six finite positive values"
        )

    method, _ = resolve_image_processing(dataset_config)
    prepared = [
        prepare_episode(episode, dataset_config, limits) for episode in episodes
    ]
    dataset = create_lerobot_dataset(
        split_config["repo_id"],
        output_root,
        nominal_fps,
        build_features(
            height,
            width,
            bool(dataset_config.get("use_ee_pose", False)),
            bool(dataset_config.get("use_ee_twist", False)),
            bool(dataset_config.get("use_ft", False)),
            use_dis=(method == "dis"),
        ),
        bool(dataset_config.get("use_videos", True)),
    )

    try:
        for episode in prepared:
            print(
                f"[{split_name}] adding {episode.path.name} "
                f"({len(episode.rows)} frames)",
                flush=True,
            )
            add_episode(dataset, episode, dataset_config, width, height)
    finally:
        finalize_dataset_compatibly(dataset)

    report = {
        "split": split_name,
        "repo_id": split_config["repo_id"],
        "output_root": str(output_root),
        "episode_ranges": split_config["ranges"],
        "source_action": dataset_config.get("action_source", "q_gello_velocity"),
        "observation_source": "q_robot",
        "action_units": "rad/s",
        "action_lowpass_hz": float(dataset_config["action_lowpass_hz"]),
        "action_abs_limits": limits.tolist(),
        "image_size": [height, width],
        "use_videos": bool(dataset_config.get("use_videos", True)),
        "image_processing": dataset_config.get("image_processing", {"method": "none"}),
        "episodes": [episode.report for episode in prepared],
    }
    write_json(output_root / "conversion_report.json", report)
    return report


def convert(config_path: str, requested_split: str = "all") -> None:
    configuration = load_yaml(config_path)
    if "dataset" not in configuration:
        raise KeyError("Configuration must contain a 'dataset' mapping")

    dataset_config = configuration["dataset"]
    splits = dataset_config.get("splits")
    if not isinstance(splits, dict) or not splits:
        raise ValueError("dataset.splits must define train and validation splits")
    validate_disjoint_splits(splits)

    selected_names = list(splits) if requested_split == "all" else [requested_split]
    unknown = [name for name in selected_names if name not in splits]
    if unknown:
        raise KeyError(
            f"Unknown split(s): {unknown}; available splits: {sorted(splits)}"
        )

    reports: dict[str, Any] = {}
    for split_name in selected_names:
        reports[split_name] = convert_split(
            split_name, splits[split_name], dataset_config
        )

    summary_path = Path(dataset_config["output_root"]).parent / "conversion_summary.json"
    write_json(summary_path, reports)
    print(f"Converted split(s): {', '.join(selected_names)}")
    print(f"Summary: {summary_path}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate raw UR5e demonstrations and convert episode-level "
            "train/validation splits to LeRobot."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--split",
        default="all",
        help="Split name to convert, or 'all' (default).",
    )
    arguments = parser.parse_args(argv)
    convert(arguments.config, arguments.split)


if __name__ == "__main__":
    main()
