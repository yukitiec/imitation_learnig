"""UR5e ACT dataset converter with train-only augmentation and optional DIS flow.

Converts synchronized raw UR5e episodes (``data.csv`` + dual Ximea RGB frames)
into LeRobot datasets with:
  * Proprioception: measured robot joint angles ``q_robot`` (rad).
  * Actions: joint velocities (rad/s) computed via angle-wrapped finite
    differences, zero-phase 4th-order Butterworth low-pass filtering, and
    per-joint velocity clipping.
  * Images: 2 RGB streams (``left``, ``right``) or 4 streams (2 RGB + 2 DIS
    optical-flow streams computed per episode with zero cross-episode leakage).
  * Splits: strictly disjoint train/validation splits with train-only offline
    augmentation appended in memory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import shutil
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from .augmentation import materialize_training_augmentations
from .common import (
    JOINT_NAMES,
    finite_difference,
    load_yaml,
    lowpass_zero_phase,
    write_json,
)
from .optflow import DISProcessor, flow_feature_names, resolve_image_processing
from .splits import select_episode_directories, validate_disjoint_splits

DOF = 6
DEFAULT_IMAGE_SIZE: tuple[int, int] = (512, 512)
DEFAULT_TASK = "bat the ball"
SUPPORTED_ACTION_SOURCES: tuple[str, str] = ("q_gello_velocity", "q_robot_velocity")

BASE_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "time",
        "frame_index",
        "stamp_ns",
        "camera_source",
        "image1_path",
        "image2_path",
        *(f"q_robot_{joint}" for joint in range(DOF)),
    }
)

OPTIONAL_COLUMN_GROUPS: dict[str, tuple[str, ...]] = {
    "use_ee_pose": ("ee_x", "ee_y", "ee_z", "ee_qx", "ee_qy", "ee_qz", "ee_qw"),
    "use_ee_twist": ("ee_vx", "ee_vy", "ee_vz", "ee_wx", "ee_wy", "ee_wz"),
    "use_ft": ("fx", "fy", "fz", "tx", "ty", "tz"),
}

OPTIONAL_FEATURE_KEYS: tuple[tuple[str, str], ...] = (
    ("use_ee_pose", "observation.ee_pose"),
    ("use_ee_twist", "observation.ee_twist"),
    ("use_ft", "observation.ft"),
)

RGB_FEATURE_NAMES: tuple[str, str] = (
    "observation.images.left",
    "observation.images.right",
)


@dataclass(frozen=True)
class PreparedEpisode:
    """Validated episode data and preprocessed proprioception/action arrays."""

    path: Path
    rows: list[dict[str, str]]
    times: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    report: dict[str, Any]


@dataclass(frozen=True)
class _ConversionParams:
    """Validated scalar/vector conversion settings for a split."""

    raw_root: Path
    output_root: Path
    overwrite: bool
    height: int
    width: int
    fps: int
    lowpass_hz: float
    action_limits: np.ndarray
    image_mode: str


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def required_columns(dataset_config: dict[str, Any]) -> set[str]:
    """Return all CSV columns required by the active dataset configuration."""
    columns = set(BASE_REQUIRED_COLUMNS)
    action_source = dataset_config.get("action_source", "q_gello_velocity")
    if action_source not in SUPPORTED_ACTION_SOURCES:
        raise ValueError(
            f"dataset.action_source must be one of {SUPPORTED_ACTION_SOURCES}, "
            f"got {action_source!r}"
        )
    if action_source == "q_gello_velocity":
        columns.update(f"q_gello_{joint}" for joint in range(DOF))

    for flag, group in OPTIONAL_COLUMN_GROUPS.items():
        if bool(dataset_config.get(flag, False)):
            columns.update(group)
    return columns


def finite_float(
    row: dict[str, str],
    key: str,
    episode: Path,
    row_index: int,
) -> float:
    """Parse ``row[key]`` as a finite float or raise a contextual ValueError."""
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid {key} in {episode.name}, row {row_index}") from error
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {key} in {episode.name}, row {row_index}")
    return value


def _validate_image_paths(row: dict[str, str], episode: Path) -> None:
    """Verify dual camera image paths are safe relative paths and exist on disk."""
    for key in ("image1_path", "image2_path"):
        relative = Path(row[key])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe image path in {episode.name}: {relative}")
        full_path = episode / relative
        if not full_path.is_file():
            raise FileNotFoundError(full_path)


def read_episode(
    episode: Path,
    dataset_config: dict[str, Any],
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    """Read and validate an episode's CSV timestamps, images, and ``q_robot`` states."""
    csv_path = episode / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    with csv_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = set(reader.fieldnames or [])

    if len(rows) < 3:
        raise ValueError(f"Episode needs at least 3 frames: {episode}")

    missing = sorted(required_columns(dataset_config) - fields)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")

    times = np.asarray(
        [finite_float(row, "time", episode, i) for i, row in enumerate(rows)],
        dtype=np.float64,
    )
    if abs(times[0]) > 1e-6 or np.any(np.diff(times) <= 0):
        raise ValueError(f"Invalid elapsed times (must start at 0 and increase): {episode}")

    enabled_optional_groups = [
        group
        for flag, group in OPTIONAL_COLUMN_GROUPS.items()
        if bool(dataset_config.get(flag, False))
    ]

    states = np.empty((len(rows), DOF), dtype=np.float64)
    previous_stamp: int | None = None

    for row_index, row in enumerate(rows):
        try:
            frame_index = int(row["frame_index"])
            stamp_ns = int(row["stamp_ns"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid frame_index or stamp_ns in {episode.name}, row {row_index}"
            ) from error

        if frame_index != row_index or (
            previous_stamp is not None and stamp_ns <= previous_stamp
        ):
            raise ValueError(
                f"Noncontiguous frame_index or non-increasing stamp_ns in "
                f"{episode.name}, row {row_index}"
            )
        previous_stamp = stamp_ns

        _validate_image_paths(row, episode)

        for joint in range(DOF):
            states[row_index, joint] = finite_float(
                row, f"q_robot_{joint}", episode, row_index
            )

        # Validate optional sensor values upfront so corrupted rows fail before
        # any existing output dataset is overwritten.
        for group in enabled_optional_groups:
            for col in group:
                finite_float(row, col, episode, row_index)

    return rows, times, states


def build_features(
    height: int,
    width: int,
    use_pose: bool,
    use_twist: bool,
    use_ft: bool,
    use_dis: bool = False,
) -> dict[str, Any]:
    """Build the LeRobot feature schema for proprioception, actions, and images."""
    image_spec = {
        "dtype": "image",
        "shape": (height, width, 3),
        "names": ["height", "width", "channels"],
    }
    features: dict[str, Any] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (DOF,),
            "names": {"axes": list(JOINT_NAMES)},
        },
        "observation.images.left": dict(image_spec),
        "observation.images.right": dict(image_spec),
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
        for flow_key in flow_feature_names():
            features[flow_key] = dict(image_spec)

    return features


def create_lerobot_dataset(
    repo_id: str,
    root: Path,
    fps: int,
    features: dict[str, Any],
    use_videos: bool,
):
    """Instantiate a LeRobotDataset while tolerating minor API differences across versions."""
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
    missing = {"repo_id", "fps", "features"} - supported.keys()
    if missing:
        raise RuntimeError(f"Unsupported LeRobotDataset.create API: {sorted(missing)}")
    return LeRobotDataset.create(**supported)


def save_episode_compatibly(dataset) -> None:
    """Call ``dataset.save_episode`` enabling parallel video encoding when supported."""
    signature = inspect.signature(dataset.save_episode)
    kwargs = (
        {"parallel_encoding": True}
        if "parallel_encoding" in signature.parameters
        else {}
    )
    dataset.save_episode(**kwargs)


def clear_episode_buffer_compatibly(dataset) -> None:
    """Clear an uncommitted episode buffer on error across LeRobot versions."""
    method = getattr(dataset, "clear_episode_buffer", None)
    if method is None:
        return
    kwargs = (
        {"delete_images": True}
        if "delete_images" in inspect.signature(method).parameters
        else {}
    )
    method(**kwargs)


def finalize_dataset_compatibly(dataset) -> None:
    """Finalize dataset metadata/parquet footers if the LeRobot version exposes it."""
    method = getattr(dataset, "finalize", None)
    if callable(method):
        method()


def prepare_episode(
    episode: Path,
    dataset_config: dict[str, Any],
    limits: np.ndarray,
) -> PreparedEpisode:
    """Load an episode and derive filtered, clipped joint-velocity action targets."""
    observation_source = dataset_config.get("observation_source", "q_robot")
    if observation_source != "q_robot":
        raise ValueError(
            f"Unsupported dataset.observation_source: {observation_source!r} "
            "(expected 'q_robot')"
        )

    rows, times, states = read_episode(episode, dataset_config)
    intervals = np.diff(times)
    measured_fps = float(1.0 / np.median(intervals))

    action_source = dataset_config.get("action_source", "q_gello_velocity")
    if action_source == "q_gello_velocity":
        positions = np.asarray(
            [
                [finite_float(row, f"q_gello_{j}", episode, i) for j in range(DOF)]
                for i, row in enumerate(rows)
            ],
            dtype=np.float64,
        )
    elif action_source == "q_robot_velocity":
        positions = states
    else:
        raise ValueError(f"Unsupported dataset.action_source: {action_source!r}")

    # Preprocess action targets:
    #   1. Angle-wrapped finite difference -> joint velocities (rad/s)
    #   2. Zero-phase 4th-order Butterworth low-pass filter (no phase lag)
    #   3. Symmetric per-joint velocity clipping to operational limits
    raw_actions = finite_difference(positions, times)
    lowpass_hz = float(dataset_config["action_lowpass_hz"])
    filtered_actions = lowpass_zero_phase(raw_actions, lowpass_hz, measured_fps)
    clipped_actions = np.clip(filtered_actions, -limits, limits)

    clipped_mask = np.abs(filtered_actions) > limits
    report = {
        "name": episode.name,
        "observation_source": observation_source,
        "action_source": action_source,
        "action_units": "rad/s",
        "action_label_semantics": "derivative of synchronized leader/robot positions",
        "frames": len(rows),
        "measured_fps": measured_fps,
        "maximum_gap_sec": float(np.max(intervals)),
        "mean_period_sec": float(np.mean(intervals)),
        "csv_sha256": file_sha256(episode / "data.csv"),
        "clipped_fraction": float(np.mean(clipped_mask)),
        "clipped_fraction_per_joint": np.mean(clipped_mask, axis=0).tolist(),
        "raw_action_abs_max": np.max(np.abs(raw_actions), axis=0).tolist(),
        "filtered_action_abs_max": np.max(np.abs(filtered_actions), axis=0).tolist(),
    }
    return PreparedEpisode(episode, rows, times, states, clipped_actions, report)


def load_resized_rgb(path: Path, width: int, height: int) -> np.ndarray:
    """Decode an image file as RGB ``uint8`` resized to ``(height, width, 3)``."""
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
    """Extract a finite ``float32`` vector from ``row`` for the given column names."""
    ordered_keys = tuple(keys)
    values = np.asarray([float(row[key]) for key in ordered_keys], dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Nonfinite optional observations for keys: {ordered_keys}")
    return values


def add_episode(
    dataset,
    prepared: PreparedEpisode,
    dataset_config: dict[str, Any],
    width: int,
    height: int,
) -> None:
    """Stream all frames of one prepared episode into ``dataset`` and commit it."""
    task = str(dataset_config.get("task", DEFAULT_TASK))
    method, dis_config = resolve_image_processing(dataset_config)

    # Fresh per-episode optical flow processors and ring buffers guarantee no
    # motion leakage across episode boundaries.
    if method == "dis":
        processors = [DISProcessor(dis_config), DISProcessor(dis_config)]
        histories = [deque(maxlen=dis_config.baseline_frames + 1) for _ in range(2)]
        flow_keys = flow_feature_names()
    else:
        processors = []
        histories = []
        flow_keys = ()

    try:
        for row, state, action in zip(
            prepared.rows, prepared.states, prepared.actions, strict=True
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
                for cam_idx, (rgb_key, flow_key) in enumerate(
                    zip(RGB_FEATURE_NAMES, flow_keys, strict=True)
                ):
                    current_rgb = frame[rgb_key]
                    history = histories[cam_idx]
                    history.append(current_rgb)
                    # Uses frame t - baseline_frames once warmed up, or frame 0
                    # during the first baseline_frames steps of the episode.
                    baseline_index = max(
                        0, len(history) - 1 - dis_config.baseline_frames
                    )
                    frame[flow_key] = processors[cam_idx].process(
                        history[baseline_index], current_rgb
                    )

            for flag, feature_key in OPTIONAL_FEATURE_KEYS:
                if dataset_config.get(flag, False):
                    frame[feature_key] = vector(row, OPTIONAL_COLUMN_GROUPS[flag])

            dataset.add_frame(frame)

        save_episode_compatibly(dataset)
    except Exception:
        clear_episode_buffer_compatibly(dataset)
        raise


def _validate_split_params(
    split_config: dict[str, Any],
    dataset_config: dict[str, Any],
) -> _ConversionParams:
    """Validate filesystem paths, image dimensions, FPS, and velocity limits."""
    raw_root = Path(dataset_config["raw_root"]).expanduser().resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_root}")

    output_root = Path(split_config["output_root"]).expanduser().resolve()
    overwrite = bool(dataset_config.get("overwrite", False))

    image_size = dataset_config.get("image_size", list(DEFAULT_IMAGE_SIZE))
    if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
        raise ValueError(f"dataset.image_size must be [height, width], got {image_size!r}")
    height, width = int(image_size[0]), int(image_size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(height, width)}")

    fps = int(dataset_config["fps"])
    if fps < 1:
        raise ValueError(f"dataset.fps must be positive, got {fps}")

    lowpass_hz = float(dataset_config["action_lowpass_hz"])
    limits = np.asarray(dataset_config["action_abs_limits"], dtype=np.float64)
    if limits.shape != (DOF,) or np.any(~np.isfinite(limits)) or np.any(limits <= 0):
        raise ValueError(
            f"dataset.action_abs_limits must contain {DOF} finite positive values"
        )

    image_mode, _ = resolve_image_processing(dataset_config)
    return _ConversionParams(
        raw_root=raw_root,
        output_root=output_root,
        overwrite=overwrite,
        height=height,
        width=width,
        fps=fps,
        lowpass_hz=lowpass_hz,
        action_limits=limits,
        image_mode=image_mode,
    )


def _prepare_output_root(output_root: Path, overwrite: bool) -> None:
    """Remove an existing split output directory when ``overwrite=True``."""
    if not output_root.exists():
        return
    if not overwrite:
        raise FileExistsError(
            f"{output_root} already exists; set dataset.overwrite=true to replace"
        )
    if output_root.is_symlink():
        raise ValueError(f"Refusing to remove symlinked output path: {output_root}")
    shutil.rmtree(output_root)


def convert_split(
    split_name: str,
    split_config: dict[str, Any],
    dataset_config: dict[str, Any],
) -> dict[str, Any]:
    """Convert one dataset split (e.g. ``train`` or ``validation``) into LeRobot format."""
    params = _validate_split_params(split_config, dataset_config)
    episodes = select_episode_directories(
        params.raw_root,
        dataset_config.get("episode_glob", "episode_*"),
        split_config["ranges"],
    )

    # Validate and preprocess every episode before touching disk so an invalid
    # CSV cannot wipe out a previously converted dataset.
    prepared_episodes = [
        prepare_episode(episode, dataset_config, params.action_limits)
        for episode in episodes
    ]

    _prepare_output_root(params.output_root, params.overwrite)

    features = build_features(
        height=params.height,
        width=params.width,
        use_pose=bool(dataset_config.get("use_ee_pose", False)),
        use_twist=bool(dataset_config.get("use_ee_twist", False)),
        use_ft=bool(dataset_config.get("use_ft", False)),
        use_dis=(params.image_mode == "dis"),
    )
    use_videos = bool(dataset_config.get("use_videos", True))
    dataset = create_lerobot_dataset(
        repo_id=split_config["repo_id"],
        root=params.output_root,
        fps=params.fps,
        features=features,
        use_videos=use_videos,
    )

    try:
        for prepared in prepared_episodes:
            print(
                f"[{split_name}] adding {prepared.path.name} ({len(prepared.rows)} frames)",
                flush=True,
            )
            add_episode(dataset, prepared, dataset_config, params.width, params.height)
    finally:
        finalize_dataset_compatibly(dataset)

    report = {
        "split": split_name,
        "repo_id": split_config["repo_id"],
        "output_root": str(params.output_root),
        "episode_ranges": split_config["ranges"],
        "source_action": dataset_config.get("action_source", "q_gello_velocity"),
        "observation_source": dataset_config.get("observation_source", "q_robot"),
        "action_units": "rad/s",
        "action_lowpass_hz": params.lowpass_hz,
        "action_abs_limits": params.action_limits.tolist(),
        "image_size": [params.height, params.width],
        "use_videos": use_videos,
        "image_processing": dataset_config.get("image_processing", {"method": "none"}),
        "episodes": [episode.report for episode in prepared_episodes],
    }
    write_json(params.output_root / "conversion_report.json", report)
    return report


def _indices_to_ranges(indices: Sequence[int]) -> list[list[int]]:
    """Compress arbitrary episode indices into sorted inclusive ``[start, end]`` ranges."""
    unique_sorted = sorted(set(int(index) for index in indices))
    if not unique_sorted:
        return []

    ranges: list[list[int]] = []
    start = previous = unique_sorted[0]
    for index in unique_sorted[1:]:
        if index != previous + 1:
            ranges.append([start, previous])
            start = index
        previous = index
    ranges.append([start, previous])
    return ranges


def convert(config_path: str, requested_split: str = "all") -> None:
    """Convert selected split(s) from ``dataset.yaml``, applying train-only augmentation."""
    configuration = load_yaml(config_path)
    dataset_config = configuration.get("dataset")
    if not isinstance(dataset_config, dict):
        raise ValueError("Configuration must contain a 'dataset' mapping")

    splits = dataset_config.get("splits")
    if not isinstance(splits, dict) or not splits:
        raise ValueError("dataset.splits must define train and validation splits")
    validate_disjoint_splits(splits)

    selected = list(splits) if requested_split == "all" else [requested_split]
    unknown = [name for name in selected if name not in splits]
    if unknown:
        raise KeyError(f"Unknown split(s): {unknown}; available: {sorted(splits)}")

    # Materialize train-only augmentations and append their episode ranges to
    # the in-memory train split without modifying dataset.yaml on disk.
    if "train" in selected:
        augmented_indices = materialize_training_augmentations(dataset_config)
        if augmented_indices:
            augmented_ranges = _indices_to_ranges(augmented_indices)
            splits["train"]["ranges"].extend(augmented_ranges)
            validate_disjoint_splits(splits)
            print(
                f"[augmentation] Added {len(set(augmented_indices))} train-only episodes",
                flush=True,
            )

    reports = {
        name: convert_split(name, splits[name], dataset_config) for name in selected
    }
    summary_path = (
        Path(dataset_config["output_root"]).expanduser().resolve().parent
        / "conversion_summary.json"
    )
    write_json(summary_path, reports)
    print(f"Converted split(s): {', '.join(selected)}")
    print(f"Summary: {summary_path}")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for UR5e ACT dataset conversion."""
    parser = argparse.ArgumentParser(
        description="Convert augmented UR5e train/validation episodes to LeRobot"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to dataset.yaml configuration file",
    )
    parser.add_argument(
        "--split",
        default="all",
        help="Split name to convert ('all', 'train', or 'validation')",
    )
    args = parser.parse_args(argv)
    convert(args.config, args.split)


if __name__ == "__main__":
    main()