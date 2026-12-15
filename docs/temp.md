- I guess I need to update the data augmentation method to adopt variant B. I worry about that stale image usage will lead to invalid observation conditioning.
- B. Synchronized observation dropping

Simulates rejected camera observations.
Better matches your current freshness-validation behavior.
Requires careful temporal indexing.

- So please fully refactor the current implementations fully

## act_pkg/act_pkg/augmentation.py
```python
"""Training-only raw episode augmentation, preserving synchronized CSV rows.

Camera-frame skipping is simulated as a hold-last-frame observation dropout;
robot state, action, timestamps and row count are never shifted or removed.
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, UnidentifiedImageError

from .splits import expand_ranges, select_episode_directories

EPISODE = re.compile(r'^episode_(\d+)$')


def _check(cfg: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        raise ValueError('dataset.augment must be a mapping')
    copies = int(cfg.get('copies_per_episode', 1))
    if not 1 <= copies <= 10:
        raise ValueError('augment.copies_per_episode must be in [1,10]')
    brightness = cfg.get('brightness', {})
    rotation = cfg.get('rotation', {})
    skip = cfg.get('temporal_skip', {})
    for section in (brightness, rotation, skip):
        if not isinstance(section, dict):
            raise ValueError('augmentation sections must be mappings')
    low, high = float(brightness.get('min_factor', .8)), float(brightness.get('max_factor', 1.2))
    if not 0 < low <= high <= 3:
        raise ValueError('Brightness factors must satisfy 0 < min <= max <= 3')
    angle = float(rotation.get('max_degrees', 5))
    if not math.isfinite(angle) or not 0 <= angle <= 15:
        raise ValueError('Rotation limit must be in [0,15] degrees')
    maximum = int(skip.get('max_consecutive_frames', 3))
    probability = float(skip.get('start_probability', .05))
    if not 0 <= maximum <= 10 or not 0 <= probability <= 1:
        raise ValueError('Invalid temporal skip parameters')
    index_start = int(cfg.get('index_start', 100000))
    if index_start < 1:
        raise ValueError('augment.index_start must be positive')
    return {'copies': copies, 'brightness': brightness, 'rotation': rotation,
            'skip': skip, 'low': low, 'high': high, 'angle': angle,
            'maximum': maximum, 'probability': probability,
            'index_start': index_start, 'seed': int(cfg.get('seed', 42))}


def _csv(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or not rows:
        raise ValueError(f'Empty or invalid CSV: {path}')
    for key in ('image1_path', 'image2_path', 'frame_index', 'time', 'stamp_ns'):
        if key not in fields:
            raise ValueError(f'Missing {key} in {path}')
    return fields, rows


def _safe_image(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Unsafe image path: {relative}')
    absolute = (root / path).resolve()
    if not absolute.is_relative_to(root.resolve()) or not absolute.is_file():
        raise FileNotFoundError(absolute)
    return absolute


def _copy_episode(source: Path, target: Path, cfg: dict[str, Any], seed: int,
                  *, overwrite: bool, source_number: int, copy_number: int):
    if target.exists():
        if not overwrite:
            raise FileExistsError(f'{target} exists; set augment.overwrite: true')
        if target.is_symlink():
            raise ValueError(f'Refusing to replace symlink: {target}')
        shutil.rmtree(target)
    fields, rows = _csv(source / 'data.csv')
    rng = random.Random(seed)
    brightness_cfg, rotation_cfg, skip_cfg = cfg['brightness'], cfg['rotation'], cfg['skip']
    brightness = rng.uniform(cfg['low'], cfg['high']) if brightness_cfg.get('enabled', True) else 1.0
    angle = rng.uniform(-cfg['angle'], cfg['angle']) if rotation_cfg.get('enabled', False) else 0.0
    # Both cameras receive identical brightness and rotation across the episode.
    # This simulates global lighting/camera rig displacement, not independent cameras.
    source_indices = list(range(len(rows)))
    if skip_cfg.get('enabled', True):
        i = 1
        while i < len(rows):
            if rng.random() < cfg['probability']:
                length = rng.randint(1, cfg['maximum']) if cfg['maximum'] else 0
                for j in range(i, min(i + length, len(rows))):
                    source_indices[j] = source_indices[i-1]
                i += max(length, 1)
            else:
                i += 1
    target.mkdir(parents=True)
    try:
        # Preserve auxiliary files such as q_robot.npy, ft.npy, action.npy and
        # source_row_indices.npy so touch preparation remains compatible.
        for entry in source.iterdir():
            if entry.name in ('images', 'data.csv', 'dashboard.mp4', 'metadata.json'):
                continue
            if entry.is_file():
                shutil.copy2(entry, target / entry.name)
        (target / 'images').mkdir(exist_ok=True)
        for column in ('image1_path', 'image2_path'):
            cache = {}
            for index, row in enumerate(rows):
                original_index = source_indices[index]
                original = _safe_image(source, rows[original_index][column])
                rel = Path(row[column])
                dest = target / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Transform once per unique source image; duplicate held frames
                # still receive distinct destination paths for CSV compatibility.
                if original_index not in cache:
                    try:
                        with Image.open(original) as img:
                            transformed = ImageEnhance.Brightness(img.convert('RGB')).enhance(brightness)
                            if angle:
                                transformed = transformed.rotate(angle, resample=Image.Resampling.BICUBIC,
                                                                 expand=False, fillcolor=(0, 0, 0))
                            cache[original_index] = transformed.copy()
                    except (OSError, UnidentifiedImageError) as exc:
                        raise ValueError(f'Invalid image: {original}') from exc
                cache[original_index].save(dest)
        with (target / 'data.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        meta = {'augmentation_schema': 1, 'source_episode': source.name,
                'source_number': source_number, 'copy_number': copy_number,
                'brightness_factor': brightness, 'rotation_degrees': angle,
                'camera_source_indices': source_indices,
                'held_frame_count': sum(a != b for a, b in enumerate(source_indices)),
                'seed': seed, 'time_state_action_alignment': 'unchanged'}
        (target / 'augmentation.json').write_text(json.dumps(meta, indent=2))
        # Original metadata is preserved separately and not represented as new capture.
        if (source / 'metadata.json').is_file():
            shutil.copy2(source / 'metadata.json', target / 'metadata.json')
        return meta
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


def materialize_training_augmentations(dataset_cfg: dict[str, Any]) -> list[int]:
    """Create deterministic raw training copies and return their episode indices.

    Does not modify the user's original split ranges or validation episodes.
    """
    augment = dataset_cfg.get('augment', {})
    if not augment.get('enabled', False):
        return []
    cfg = _check(augment)
    raw_root = Path(dataset_cfg['raw_root']).expanduser().resolve()
    splits = dataset_cfg['splits']
    if 'train' not in splits or 'validation' not in splits:
        raise ValueError('Training augmentation requires train and validation splits')
    original_train = select_episode_directories(raw_root, dataset_cfg.get('episode_glob', 'episode_*'),
                                                splits['train']['ranges'])
    validation = expand_ranges(splits['validation']['ranges'])
    original_numbers = [int(EPISODE.fullmatch(p.name).group(1)) for p in original_train]
    if validation.intersection(original_numbers):
        raise ValueError('Training/validation leakage')
    all_numbers = {int(match.group(1)) for p in raw_root.glob('episode_*')
                   if p.is_dir() and (match := EPISODE.fullmatch(p.name))}
    start = cfg['index_start']
    expected = len(original_train) * cfg['copies']
    indices = list(range(start, start + expected))
    conflicts = set(indices).intersection(all_numbers)
    if conflicts and not augment.get('overwrite', False):
        raise FileExistsError(f'Augmented indices already exist: {sorted(conflicts)}')
    # Never overwrite an original episode, even when overwrite=true.
    for number in conflicts:
        target = raw_root / f'episode_{number:06d}'
        if not (target / 'augmentation.json').is_file():
            raise ValueError(f'Refusing to overwrite non-augmented episode: {target}')
    report = []
    cursor = 0
    for source, number in zip(original_train, original_numbers, strict=True):
        for copy_number in range(1, cfg['copies'] + 1):
            new_number = indices[cursor]
            cursor += 1
            target = raw_root / f'episode_{new_number:06d}'
            seed = cfg['seed'] + number * 10007 + copy_number * 101
            meta = _copy_episode(source, target, cfg, seed,
                                 overwrite=bool(augment.get('overwrite', False)),
                                 source_number=number, copy_number=copy_number)
            report.append({'augmented_episode': target.name, **{k: v for k,v in meta.items()
                           if k != 'camera_source_indices'}})
    (raw_root / 'augmentation_manifest.json').write_text(json.dumps({
        'training_source_episodes': [p.name for p in original_train],
        'augmented_episode_indices': indices,
        'validation_episode_indices': sorted(validation),
        'episodes': report,
    }, indent=2))
    return indices

```

## act_pkg/act_pkg/dataset_converter.py
```python
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import shutil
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
from .splits import select_episode_directories, validate_disjoint_splits
from .augmentation import materialize_training_augmentations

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
    raw_actions = finite_difference(states, times)
    filtered_actions = lowpass_zero_phase(
        raw_actions,
        float(dataset_config["action_lowpass_hz"]),
        measured_fps,
    )
    clipped_actions = np.clip(filtered_actions, -limits, limits)

    report = {
        "name": episode.name,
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
        "source_action": (
            "wrapped finite difference of q_robot using actual elapsed times"
        ),
        "action_lowpass_hz": float(dataset_config["action_lowpass_hz"]),
        "action_abs_limits": limits.tolist(),
        "image_size": [height, width],
        "use_videos": bool(dataset_config.get("use_videos", True)),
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

    # Generate training-only raw copies before LeRobot conversion. The YAML's
    # original ranges remain unchanged; derived ranges are appended in memory.
    if requested_split in ("all", "train"):
        new_indices = materialize_training_augmentations(dataset_config)
        if new_indices:
            # Augmented indices are contiguous and reserved by augmentation.py.
            splits["train"]["ranges"].append([new_indices[0], new_indices[-1]])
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

```

## act_pkg/config/dataset.yaml
```yaml
dataset:
  raw_root: /workspace/datasets/raw
  episode_glob: "episode_*"
  output_root: /workspace/datasets/lerobot/ur5e_batting_ximea
  repo_id: local/ur5e_batting_ximea
  task: "bat the ball"
  fps: 60  # camera fps
  image_size: [512, 512]  # input image size. Original XIMEA images are 1024 x 1024.
  use_videos: true  # use videos?
  overwrite: true  # overwrite the existing converted dataset.
  use_ee_pose: false  # use EE pose
  use_ee_twist: false  # use EE twist = (linear vel., angular vel.)
  use_ft: false  # use force

  # Action is derived from q_robot and actual timestamps, not q_gello.
  action_lowpass_hz: 20.0  # cutoff frequency for the reconstructed action
  action_abs_limits: [3.14,3.14,3.14,3.14,3.14,3.14]  # maximum qdot for each joint

  # Inclusive raw episode-number ranges. For example, [1, 5] includes
  # episode_000001 through episode_000005. Ranges may be disjoint.
  splits:
    train:
      ranges: 
        - [2, 8] # [idx_first, idx_end]episodes 1~5
        #- [10,15] # if another train set exists. 
      output_root: /workspace/datasets/lerobot/ur5e_batting_ximea_train
      repo_id: local/ur5e_batting_ximea_train
    validation:
      ranges: 
        - [9, 9] # eisodes 6~7
        #- [10,15] # if another validation set exists. 
      output_root: /workspace/datasets/lerobot/ur5e_batting_ximea_validation
      repo_id: local/ur5e_batting_ximea_validation
  
  ## Data Augmentation
  augment:
    enabled: true
    copies_per_episode: 1  # original + one synthetic = 2x training episodes
    seed: 42
    index_start: 100000  # reserved augmented episode IDs
    overwrite: true

    brightness:
      enabled: true
      min_factor: 0.8
      max_factor: 1.2

    temporal_skip:
      enabled: true
      
      # Remove up to three consecutive observation frames.
      max_consecutive_frames: 3

      # Probability of beginning a missing-frame interval.
      start_probability: 0.05

      # Drop the complete synchronized observation.
      mode: drop_synchronized_observation

      # Preserve original timestamps and action targets.
      preserve_original_timestamps: true
      preserve_original_actions: true

    rotation:
      enabled: true
      max_degrees: 2.0 # rotation of images. \pm [degree]

```

## touch_pkg/touch_pkg/dataset_converter.py
```python
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .step7_config import load_yaml
from .split_resolver import resolve

REQUIRED_KEYS = (
    "observation_state",
    "observation_q_robot",
    "observation_ft",
    "action",
)


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise KeyError(f"Missing required setting: {section}.{key}")
    return mapping[key]


def validate_split_ranges(ranges: Any) -> list[tuple[int, int]]:
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("split.ranges must be a non-empty list")
    parsed: list[tuple[int, int]] = []
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Each episode range must be [first, last]; got {value!r}")
        first, last = int(value[0]), int(value[1])
        if first < 0 or last < first:
            raise ValueError(f"Invalid episode range: {value!r}")
        parsed.append((first, last))
    return parsed


def episode_number(path: Path) -> int:
    try:
        return int(path.name.removeprefix("episode_"))
    except ValueError as error:
        raise ValueError(f"Invalid episode directory name: {path.name}") from error


def select_episodes(raw_root: Path, ranges: list[tuple[int, int]]) -> list[Path]:
    selected = []
    for path in sorted(raw_root.glob("episode_*")):
        if not path.is_dir():
            continue
        number = episode_number(path)
        if any(first <= number <= last for first, last in ranges):
            selected.append(path)
    if not selected:
        raise ValueError(f"No raw episodes selected from {raw_root} for ranges {ranges}")
    return selected


def read_csv_rows(episode_dir: Path) -> list[dict[str, str]]:
    csv_path = episode_dir / "data.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{csv_path}: no rows")
    return rows


def image_from_row(episode_dir: Path, row: dict[str, str], key: str) -> Image.Image:
    relative = row.get(key)
    if not relative:
        raise ValueError(f"{episode_dir / 'data.csv'}: missing {key}")
    path = episode_dir / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def load_prepared(prepared_root: Path, episode_name: str) -> dict[str, np.ndarray]:
    path = prepared_root / f"{episode_name}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Prepared force episode is missing: {path}. Run touch_runner prepare first."
        )
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in REQUIRED_KEYS if key not in archive]
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}")
        result = {key: np.asarray(archive[key]) for key in archive.files}
    state = result["observation_state"]
    q_robot = result["observation_q_robot"]
    ft = result["observation_ft"]
    action = result["action"]
    if state.ndim != 2 or state.shape[1] != 12:
        raise ValueError(f"{path}: observation_state must be [T,12], got {state.shape}")
    if q_robot.shape != (len(state), 6) or ft.shape != (len(state), 6):
        raise ValueError(f"{path}: q_robot and ft must be [T,6]")
    if action.shape != (len(state), 6):
        raise ValueError(f"{path}: action must be [T,6], got {action.shape}")
    if not all(np.isfinite(value).all() for value in (state, q_robot, ft, action)):
        raise ValueError(f"{path}: arrays contain non-finite values")
    return result


def create_dataset(repo_id: str, root: Path, fps: int):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.images.left": {
            "dtype": "image",
            "shape": (3, 512, 512),
            "names": ["channels", "height", "width"],
        },
        "observation.images.right": {
            "dtype": "image",
            "shape": (3, 512, 512),
            "names": ["channels", "height", "width"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (12,),
            "names": {
                "motors": [
                    "q_robot_0", "q_robot_1", "q_robot_2", "q_robot_3", "q_robot_4", "q_robot_5",
                    "fx", "fy", "fz", "tx", "ty", "tz",
                ]
            },
        },
        "observation.q_robot": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"motors": [f"q_robot_{index}" for index in range(6)]},
        },
        "observation.ft": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"axes": ["fx", "fy", "fz", "tx", "ty", "tz"]},
        },
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"motors": [f"qdot_{index}" for index in range(6)]},
        },
    }
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=root,
        robot_type="ur5e_force_act",
        features=features,
        use_videos=False,
    )


def convert_split(config: dict[str, Any], split_name: str, overwrite: bool) -> dict[str, Any]:
    dataset_config = require(config, "dataset", "root")
    splits = require(dataset_config, "splits", "dataset")
    split = require(splits, split_name, "dataset.splits")
    raw_root = Path(require(dataset_config, "raw_root", "dataset")).expanduser().resolve()
    prepared_root = Path(require(dataset_config, "prepared_root", "dataset")).expanduser().resolve()
    output_root = Path(require(split, "output_root", f"dataset.splits.{split_name}")).expanduser().resolve()
    repo_id = str(require(split, "repo_id", f"dataset.splits.{split_name}"))
    fps = int(require(dataset_config, "fps", "dataset"))
    image_size = tuple(dataset_config.get("image_size", [512, 512]))
    if image_size != (512, 512):
        raise ValueError("This converter currently requires image_size: [512, 512]")

    episodes = [raw_root / name for name in resolve(config, split=split_name, require_prepared=True)]
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists: {output_root}; pass --overwrite")
        shutil.rmtree(output_root)

    dataset = create_dataset(repo_id, output_root, fps)
    converted = []
    for episode_dir in episodes:
        rows = read_csv_rows(episode_dir)
        prepared = load_prepared(prepared_root, episode_dir.name)
        row_indices = prepared.get("source_row_indices")
        if row_indices is None:
            if len(rows) != len(prepared["observation_state"]):
                raise ValueError(
                    f"{episode_dir}: CSV has {len(rows)} rows but prepared archive has "
                    f"{len(prepared['observation_state'])}; regenerate prepared data with source_row_indices"
                )
            row_indices = np.arange(len(rows), dtype=np.int64)
        row_indices = np.asarray(row_indices, dtype=np.int64)
        if len(row_indices) != len(prepared["observation_state"]):
            raise ValueError(f"{episode_dir}: source_row_indices length mismatch")

        for prepared_index, csv_index in enumerate(row_indices):
            row = rows[int(csv_index)]
            left = image_from_row(episode_dir, row, "image1_path").resize(image_size)
            right = image_from_row(episode_dir, row, "image2_path").resize(image_size)
            dataset.add_frame(
                {
                    "observation.images.left": left,
                    "observation.images.right": right,
                    "observation.state": prepared["observation_state"][prepared_index].astype(np.float32),
                    "observation.q_robot": prepared["observation_q_robot"][prepared_index].astype(np.float32),
                    "observation.ft": prepared["observation_ft"][prepared_index].astype(np.float32),
                    "action": prepared["action"][prepared_index].astype(np.float32),
                },
                task="ur5e batting with force conditioning",
            )
        dataset.save_episode()
        converted.append({"episode": episode_dir.name, "frames": len(row_indices)})
        print(f"[{split_name}] adding {episode_dir.name} ({len(row_indices)} frames)", flush=True)

    report = {"split": split_name, "repo_id": repo_id, "root": str(output_root), "episodes": converted}
    (output_root / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert prepared force-conditioned episodes to LeRobotDataset")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("train", "validation", "all"), default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    selected = ("train", "validation") if args.split == "all" else (args.split,)
    reports = [convert_split(config, name, args.overwrite) for name in selected]
    summary_path = Path(config["dataset"].get("summary", "/workspace/datasets/lerobot/force_conversion_summary.json"))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"splits": reports}, indent=2) + "\n", encoding="utf-8")
    print(f"Converted split(s): {', '.join(selected)}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()

```

## touch_pkg/touch_pkg/dataset_validator.py
```python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .step7_config import load_yaml, validate_step7_config
from .force import ForceTorqueSpec, concatenate_state, process_ft

DOF = 6
Q_ROBOT_COLUMNS = tuple(f"q_robot_{index}" for index in range(DOF))
FT_COLUMNS = ("fx", "fy", "fz", "tx", "ty", "tz")
ACTION_COLUMN_CANDIDATES = (
    tuple(f"robot_qdot_cmd_{index}" for index in range(DOF)),
    tuple(f"learned_qdot_raw_{index}" for index in range(DOF)),
    tuple(f"q_gello_{index}" for index in range(DOF)),
)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV header is missing: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV contains no rows: {path}")
    return rows


def _matrix(
    rows: Sequence[dict[str, str]], columns: Sequence[str], path: Path
) -> np.ndarray:
    missing = [column for column in columns if column not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    output = np.empty((len(rows), len(columns)), dtype=np.float32)
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(columns):
            value = row.get(column, "")
            try:
                output[row_index, column_index] = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}: invalid value at CSV row {row_index + 2}, "
                    f"column {column}: {value!r}"
                ) from error
    return output


def _select_action(
    rows: Sequence[dict[str, str]], path: Path
) -> tuple[np.ndarray, tuple[str, ...]]:
    available = set(rows[0])
    rejected = []
    for columns in ACTION_COLUMN_CANDIDATES:
        if not all(column in available for column in columns):
            rejected.append(f"{columns[0]}*: missing")
            continue
        candidate = _matrix(rows, columns, path)
        if np.isfinite(candidate).any():
            return candidate, columns
        rejected.append(f"{columns[0]}*: all non-finite")
    raise ValueError(f"{path}: no usable action columns; {rejected}")


def episode_arrays(
    episode_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return aligned arrays plus original zero-based CSV row indices."""

    q_path, ft_path, action_path = (
        episode_dir / "q_robot.npy",
        episode_dir / "ft.npy",
        episode_dir / "action.npy",
    )
    npy_paths = (q_path, ft_path, action_path)
    if any(path.is_file() for path in npy_paths):
        if not all(path.is_file() for path in npy_paths):
            missing = [str(path) for path in npy_paths if not path.is_file()]
            raise FileNotFoundError(f"{episode_dir}: partial NPY episode; missing {missing}")
        q_robot = np.asarray(np.load(q_path, allow_pickle=False), dtype=np.float32)
        ft = np.asarray(np.load(ft_path, allow_pickle=False), dtype=np.float32)
        action = np.asarray(np.load(action_path, allow_pickle=False), dtype=np.float32)
        indices_path = episode_dir / "source_row_indices.npy"
        indices = (
            np.asarray(np.load(indices_path, allow_pickle=False), dtype=np.int64)
            if indices_path.is_file()
            else np.arange(len(q_robot), dtype=np.int64)
        )
        return q_robot, ft, action, indices, {
            "source": "npy",
            "rows": int(len(q_robot)),
            "retained_rows": int(len(q_robot)),
            "dropped_nonfinite_rows": 0,
            "action_columns": ["action.npy"],
        }

    csv_path = episode_dir / "data.csv"
    rows = _read_csv_rows(csv_path)
    q_robot = _matrix(rows, Q_ROBOT_COLUMNS, csv_path)
    ft = _matrix(rows, FT_COLUMNS, csv_path)
    action, action_columns = _select_action(rows, csv_path)

    retained_mask = (
        np.isfinite(q_robot).all(axis=1)
        & np.isfinite(ft).all(axis=1)
        & np.isfinite(action).all(axis=1)
    )
    retained_indices = np.flatnonzero(retained_mask).astype(np.int64)
    if len(retained_indices) == 0:
        raise ValueError(f"{csv_path}: no jointly finite q_robot/F-T/action rows")

    return (
        q_robot[retained_mask],
        ft[retained_mask],
        action[retained_mask],
        retained_indices,
        {
            "source": "data.csv",
            "rows": len(rows),
            "retained_rows": int(len(retained_indices)),
            "dropped_nonfinite_rows": int((~retained_mask).sum()),
            "action_columns": list(action_columns),
        },
    )


def validate_dataset(config_path: str, raw_root: str) -> dict[str, Any]:
    spec: ForceTorqueSpec = validate_step7_config(load_yaml(config_path))
    root = Path(raw_root).expanduser().resolve()
    episodes = sorted(path for path in root.glob("episode_*") if path.is_dir())
    if len(episodes) < 2:
        raise ValueError(f"At least two episodes are required; found {len(episodes)}")

    reports = []
    dimensions = None
    for episode_dir in episodes:
        q_robot, raw_ft, action, source_indices, metadata = episode_arrays(episode_dir)
        calibrated_ft, bias = process_ft(raw_ft, spec)
        state = concatenate_state(q_robot, calibrated_ft)
        current = (state.shape[1], action.shape[1])
        dimensions = current if dimensions is None else dimensions
        if current != dimensions or not (len(state) == len(action) == len(source_indices)):
            raise ValueError(f"{episode_dir}: inconsistent aligned dimensions")
        reports.append(
            {
                "episode": episode_dir.name,
                "frames": len(state),
                "state_dim": current[0],
                "action_dim": current[1],
                "first_source_row_index": int(source_indices[0]),
                "last_source_row_index": int(source_indices[-1]),
                "ft_bias": bias.tolist(),
                "ft_calibrated_mean": calibrated_ft.mean(axis=0).tolist(),
                "ft_calibrated_std": calibrated_ft.std(axis=0).tolist(),
                **metadata,
            }
        )

    assert dimensions is not None
    return {
        "raw_root": str(root),
        "episodes": len(reports),
        "state_dim": dimensions[0],
        "action_dim": dimensions[1],
        "normalization": {
            "offline_standardization_applied": False,
            "owner": "LeRobot ACT",
            "mode": "MEAN_STD",
        },
        "items": reports,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    report = validate_dataset(args.config, args.raw_root)
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        path = Path(args.report).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

```

## touch_pkg/touch_pkg/force_dreaming_dataset.py
```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class ForceDreamingDataset(Dataset):
    """Attach future calibrated F/T chunks to a LeRobot ACT dataset."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        prepared_root: str | Path,
        horizon: int,
        fps: float,
        episode_names: list[str],
    ) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.horizon = int(horizon)
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        delta = {"action": [index / float(fps) for index in range(self.horizon)]}
        self.base = LeRobotDataset(repo_id, root=Path(root), delta_timestamps=delta)
        from .split_resolver import verify_lerobot_order
        verify_lerobot_order(episode_names, root)
        self.force_sequences: list[torch.Tensor] = []
        prepared = Path(prepared_root)
        for name in episode_names:
            path = prepared / f"{name}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as archive:
                ft = np.asarray(archive["observation_ft"], dtype=np.float32)
            if ft.ndim != 2 or ft.shape[1] != 6 or not np.isfinite(ft).all():
                raise ValueError(f"{path}: observation_ft must be finite [T,6]")
            self.force_sequences.append(torch.from_numpy(ft))

        info = json.loads((Path(root) / "meta" / "info.json").read_text())
        if int(info["total_episodes"]) != len(self.force_sequences):
            raise ValueError(
                "Prepared/LeRobot episode count mismatch: "
                f"{len(self.force_sequences)} vs {info['total_episodes']}"
            )

    def __len__(self) -> int:
        return len(self.base)

    @staticmethod
    def _scalar(value: Any) -> int:
        if torch.is_tensor(value):
            return int(value.reshape(-1)[0].item())
        return int(np.asarray(value).reshape(-1)[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        episode_index = self._scalar(item["episode_index"])
        frame_index = self._scalar(item["frame_index"])
        if not 0 <= episode_index < len(self.force_sequences):
            raise IndexError(f"Invalid LeRobot episode_index {episode_index}")
        sequence = self.force_sequences[episode_index]
        if not 0 <= frame_index < len(sequence):
            raise IndexError(f"Invalid frame_index {frame_index} in episode {episode_index}")
        target = torch.zeros((self.horizon, 6), dtype=torch.float32)
        pad = torch.ones(self.horizon, dtype=torch.bool)
        # The paper predicts t+1 ... t+H, not the current wrench at t.
        available = max(0, min(self.horizon, len(sequence) - frame_index - 1))
        if available:
            target[:available] = sequence[frame_index + 1 : frame_index + 1 + available]
            pad[:available] = False
        item["future_ft"] = target
        item["future_ft_is_pad"] = pad
        return item

```

## touch_pkg/touch_pkg/prepare_force.py
```python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .step7_config import load_yaml, validate_step7_config
from .dataset_validator import episode_arrays
from .force import concatenate_state, process_ft


def prepare(
    config_path: str, raw_root: str, output_root: str, overwrite: bool = False
) -> None:
    spec = validate_step7_config(load_yaml(config_path))
    root = Path(raw_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    episodes = sorted(path for path in root.glob("episode_*") if path.is_dir())
    if len(episodes) < 2:
        raise ValueError("At least two episodes are required")

    items = []
    for episode_dir in episodes:
        q_robot, raw_ft, action, source_row_indices, metadata = episode_arrays(episode_dir)
        calibrated_ft, bias = process_ft(raw_ft, spec)
        state = concatenate_state(q_robot, calibrated_ft)
        if not (len(state) == len(action) == len(source_row_indices)):
            raise ValueError(f"{episode_dir}: aligned array lengths differ")

        target = output / f"{episode_dir.name}.npz"
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} exists; pass --overwrite")
        np.savez_compressed(
            target,
            observation_state=state.astype(np.float32),
            observation_q_robot=q_robot.astype(np.float32),
            observation_ft=calibrated_ft.astype(np.float32),
            action=action.astype(np.float32),
            ft_bias=bias.astype(np.float32),
            source_row_indices=source_row_indices.astype(np.int64),
        )
        items.append(
            {
                "episode": episode_dir.name,
                "frames": len(state),
                "source_row_indices_first": int(source_row_indices[0]),
                "source_row_indices_last": int(source_row_indices[-1]),
                "ft_bias": bias.tolist(),
                **metadata,
            }
        )

    manifest = {
        "schema_version": 4,
        "phase": 4,
        "step": 7,
        "normalization": {
            "offline_standardization_applied": False,
            "owner": "LeRobot ACT",
            "mode": "MEAN_STD",
        },
        "alignment": {
            "index_name": "source_row_indices",
            "index_base": 0,
            "meaning": "Original zero-based data.csv data-row index before filtering",
        },
        "episodes": items,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    prepare(args.config, args.raw_root, args.output_root, args.overwrite)


if __name__ == "__main__":
    main()

```

## touch_pkg/touch_pkg/split_resolver.py
```python
"""Single source of truth for ACT-generated augmentation in Touch steps 7/8."""
from __future__ import annotations
import json
import re
from pathlib import Path

PATTERN = re.compile(r'^episode_(\d+)$')


def expand(ranges):
    result = set()
    for pair in ranges:
        if len(pair) != 2:
            raise ValueError(f'Invalid episode range {pair}')
        lo, hi = map(int, pair)
        if lo < 0 or hi < lo:
            raise ValueError(f'Invalid episode range {pair}')
        result.update(range(lo, hi + 1))
    return result


def resolve(config, *, split='train', require_prepared=True):
    """Return sorted raw episode names, including validated augmented training copies.

    Accepts step7 converter config (dataset.splits) or step8 config
    (dataset.episode_ranges plus optional dataset.split_config).
    """
    data = config['dataset']
    splits = data.get('splits')
    if splits is None:
        # Step 8 may refer to the Step 7 split YAML for validation provenance.
        split_path = data.get('split_config')
        if not split_path:
            raise ValueError('Step 8 requires dataset.split_config pointing to dataset_force_act.yaml')
        import yaml
        with Path(split_path).open(encoding='utf-8') as stream:
            split_config = yaml.safe_load(stream)['dataset']
        splits = split_config['splits']
        data = {**split_config, **data}
        if 'include_augmented_training' not in data:
            data = {**data, 'include_augmented_training': split_config.get('include_augmented_training', False)}
    train = expand(splits['train']['ranges'])
    validation = expand(splits['validation']['ranges'])
    if train & validation:
        raise ValueError('Train/validation episode overlap')
    chosen = set(train if split == 'train' else validation)
    if split == 'train' and data.get('include_augmented_training', False):
        root = Path(data['raw_root']).expanduser()
        manifest_path = root / 'augmentation_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        sources = set()
        for name in manifest['training_source_episodes']:
            match = PATTERN.fullmatch(name)
            if match is None:
                raise ValueError(f'Invalid augmentation source {name}')
            sources.add(int(match.group(1)))
        if not sources or not sources <= train or sources & validation:
            raise ValueError('Augmentation sources do not match training split')
        augmented = [int(i) for i in manifest['augmented_episode_indices']]
        if len(set(augmented)) != len(augmented):
            raise ValueError('Duplicate augmented indices')
        if set(augmented) & (train | validation):
            raise ValueError('Augmented IDs overlap original splits')
        for index in augmented:
            name = f'episode_{index:06d}'
            info = json.loads((root / name / 'augmentation.json').read_text(encoding='utf-8'))
            if info.get('source_episode') not in manifest['training_source_episodes']:
                raise ValueError(f'Invalid lineage for {name}')
            chosen.add(index)
    root = Path(data['raw_root']).expanduser()
    prepared = Path(data['prepared_root']).expanduser()
    names = [f'episode_{i:06d}' for i in sorted(chosen)]
    for name in names:
        if not (root / name / 'data.csv').is_file():
            raise FileNotFoundError(root / name / 'data.csv')
        if require_prepared and not (prepared / f'{name}.npz').is_file():
            raise FileNotFoundError(prepared / f'{name}.npz')
    return names


def verify_lerobot_order(names, converted_root):
    """Require explicit source order from conversion report to avoid F/T misalignment."""
    path = Path(converted_root) / 'conversion_report.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing conversion report for episode order: {path}')
    report = json.loads(path.read_text(encoding='utf-8'))
    entries = report.get('episodes', [])
    ordered = [entry.get('episode', entry.get('name')) for entry in entries]
    if ordered != names:
        raise ValueError(f'LeRobot episode order mismatch. Converted: {ordered}; resolved: {names}')
    info = json.loads((Path(converted_root) / 'meta' / 'info.json').read_text(encoding='utf-8'))
    if int(info['total_episodes']) != len(names):
        raise ValueError('LeRobot episode count mismatch')
    return names

```


## touch_pkg/touch_pkg/train_force_dreaming.py
```python
"""Step 8 ACT force dreaming with manifest-resolved augmented training episodes."""
from __future__ import annotations
import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Literal
import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingACT
from .split_resolver import resolve, verify_lerobot_order

_ALLOWED_LAMBDAS = (0.001, 0.01, 0.05, 0.1)
Precision = Literal['fp32', 'bf16', 'fp16']


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    with resolved.open(encoding='utf-8') as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f'Configuration must be a mapping: {resolved}')
    return document


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f'{key} must be a mapping')
    return value


def positive_int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = int(mapping.get(key, 0))
    if value < 1:
        raise ValueError(f'{section}.{key} must be positive')
    return value


def positive_float(mapping: dict[str, Any], key: str, section: str) -> float:
    value = float(mapping.get(key, 0.0))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{section}.{key} must be finite and positive')
    return value


def parse_episode_names(ranges: Any) -> list[str]:
    """Retained for backwards compatibility with non-augmented experiments."""
    if not isinstance(ranges, list) or not ranges:
        raise ValueError('dataset.episode_ranges must be a non-empty list')
    names: list[str] = []
    used: set[int] = set()
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f'Episode range must be [first, last]: {value!r}')
        first, last = map(int, value)
        if first < 0 or last < first:
            raise ValueError(f'Invalid episode range: {value!r}')
        for index in range(first, last + 1):
            if index in used:
                raise ValueError(f'Episode {index} occurs in multiple ranges')
            used.add(index)
            names.append(f'episode_{index:06d}')
    return names


def stats_vector(stats: dict[str, Any], feature: str, field: str) -> Tensor:
    try:
        value = stats[feature][field]
    except (KeyError, TypeError) as exc:
        raise KeyError(f'Missing statistics: {feature}.{field}') from exc
    tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    if not torch.isfinite(tensor).all():
        raise ValueError(f'Non-finite statistics: {feature}.{field}')
    return tensor


def load_stats(root: Path) -> dict[str, Any]:
    path = root / 'meta' / 'stats.json'
    if not path.is_file():
        raise FileNotFoundError(path)
    stats = json.loads(path.read_text(encoding='utf-8'))
    if stats_vector(stats, 'observation.state', 'mean').numel() != 12:
        raise ValueError('Force dreaming requires 12D observation.state statistics')
    if stats_vector(stats, 'action', 'mean').numel() != 6:
        raise ValueError('Force dreaming requires 6D action statistics')
    return stats


def move_and_normalize_batch(batch: dict[str, Any], stats: dict[str, Any],
                             device: torch.device) -> tuple[dict[str, Any], Tensor, Tensor]:
    result = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
              for key, value in batch.items()}
    required = {'observation.state', 'action', 'action_is_pad', 'future_ft', 'future_ft_is_pad'}
    missing = sorted(required.difference(result))
    if missing:
        raise KeyError(f'Training batch missing keys: {missing}')
    state_mean = stats_vector(stats, 'observation.state', 'mean').to(device)
    state_std = stats_vector(stats, 'observation.state', 'std').clamp_min(1e-6).to(device)
    action_mean = stats_vector(stats, 'action', 'mean').to(device)
    action_std = stats_vector(stats, 'action', 'std').clamp_min(1e-6).to(device)
    result['observation.state'] = (result['observation.state'].float()-state_mean)/state_std
    result['action'] = (result['action'].float()-action_mean)/action_std
    future_ft = (result.pop('future_ft').float()-state_mean[-6:])/state_std[-6:]
    future_pad = result.pop('future_ft_is_pad').bool()
    for name, value in [('observation.state', result['observation.state']),
                        ('action', result['action']), ('future_ft', future_ft)]:
        if not torch.isfinite(value).all():
            raise FloatingPointError(f'Non-finite normalized tensor: {name}')
    return result, future_ft, future_pad


def seed_everything(seed: int) -> None:
    if seed < 0:
        raise ValueError('seed must be non-negative')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_lambda(config_value: Any, override: float | None) -> float:
    value = float(config_value if override is None else override)
    if value not in _ALLOWED_LAMBDAS:
        raise ValueError(f'lambda_force must be one of {_ALLOWED_LAMBDAS}; got {value}')
    return value


def resolve_precision(training: dict[str, Any], override: str | None,
                      device: torch.device) -> Precision:
    requested = str(override or training.get('precision', 'bf16')).lower()
    if requested not in ('fp32', 'bf16', 'fp16'):
        raise ValueError('precision must be fp32, bf16, or fp16')
    if device.type != 'cuda':
        return 'fp32'
    if requested == 'bf16' and not torch.cuda.is_bf16_supported():
        print('[touch_pkg] BF16 unsupported; falling back to FP32', flush=True)
        return 'fp32'
    return requested  # type: ignore[return-value]


def autocast_settings(precision: Precision, device: torch.device) -> tuple[bool, torch.dtype]:
    if device.type != 'cuda' or precision == 'fp32':
        return False, torch.float32
    return True, torch.bfloat16 if precision == 'bf16' else torch.float16


def nonfinite_gradient_names(model: nn.Module) -> list[str]:
    return [name for name, parameter in model.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]


def resolve_output(output_root: Any, lambda_force: float, seed: int) -> Path:
    root = Path(output_root).expanduser().resolve()
    output = root / f'lambda_{lambda_force:g}' / f'seed_{seed}'
    if root not in output.parents or not output.name.startswith('seed_'):
        raise ValueError(f'Unsafe output path: {output}')
    return output


def prepare_output(output: Path, overwrite: bool, dry_run: bool) -> None:
    if not output.exists():
        if not dry_run:
            output.mkdir(parents=True, exist_ok=False)
        return
    if dry_run:
        print(f'[touch_pkg] Dry run: preserving {output}')
        return
    if not overwrite:
        raise FileExistsError(f'Output exists: {output}; pass --overwrite')
    if output.is_symlink():
        raise ValueError(f'Refusing to remove symlinked output: {output}')
    shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)


def save_checkpoint(output: Path, model: ForceDreamingACT,
                    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                    step: int, metadata: dict[str, Any]) -> None:
    checkpoint = output / 'checkpoints' / f'{step:06d}'
    checkpoint.mkdir(parents=True, exist_ok=False)
    model.act_policy.save_pretrained(checkpoint / 'pretrained_model')
    torch.save(model.force_head.state_dict(), checkpoint / 'force_dream_head.pt')
    torch.save(optimizer.state_dict(), checkpoint / 'optimizer.pt')
    torch.save(scaler.state_dict(), checkpoint / 'grad_scaler.pt')
    (checkpoint / 'force_dreaming.json').write_text(
        json.dumps({'step': step, **metadata}, indent=2)+'\n', encoding='utf-8')
    latest = output / 'checkpoints' / 'last'
    if latest.is_symlink() or latest.is_file():
        latest.unlink()
    elif latest.is_dir():
        shutil.rmtree(latest)
    latest.symlink_to(checkpoint.name, target_is_directory=True)


def resolve_training_episodes(config: dict[str, Any], converted_root: Path) -> list[str]:
    """Validate augmented lineage, prepared NPZs and exact LeRobot episode order."""
    names = resolve(config, split='train', require_prepared=True)
    return verify_lerobot_order(names, converted_root)


def train(config_path: str, seed: int, max_steps: int | None,
          lambda_force_override: float | None, precision_override: str | None,
          overwrite: bool, dry_run: bool) -> None:
    config = load_yaml(config_path)
    dataset_cfg = require_mapping(config, 'dataset')
    model_cfg = require_mapping(config, 'model')
    training_cfg = require_mapping(config, 'training')
    steps = int(max_steps if max_steps is not None else positive_int(training_cfg, 'steps', 'training'))
    if steps < 1:
        raise ValueError('steps must be positive')
    lambda_force = resolve_lambda(model_cfg.get('lambda_force'), lambda_force_override)
    horizon = positive_int(model_cfg, 'horizon', 'model')
    if int(model_cfg.get('force_dim', 6)) != 6:
        raise ValueError('model.force_dim must be 6')
    if bool(model_cfg.get('tactile_enabled', False)) or float(model_cfg.get('lambda_tactile', 0)) != 0:
        raise ValueError('Force-only Step 8 requires tactile_enabled=false and lambda_tactile=0')
    root = Path(dataset_cfg['root']).expanduser().resolve()
    prepared_root = Path(dataset_cfg['prepared_root']).expanduser().resolve()
    initial_policy = Path(model_cfg['initial_policy']).expanduser().resolve()
    for required in (root/'meta'/'info.json', root/'meta'/'stats.json', initial_policy):
        if not required.exists():
            raise FileNotFoundError(required)
    # Resolve BEFORE output deletion, even for --dry-run.
    episode_names = resolve_training_episodes(config, root)
    device = torch.device(str(training_cfg.get('device', 'cuda')))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    precision = resolve_precision(training_cfg, precision_override, device)
    amp_enabled, amp_dtype = autocast_settings(precision, device)
    output = resolve_output(training_cfg['output_root'], lambda_force, seed)
    resolved = {'config': str(Path(config_path).expanduser().resolve()),
                'dataset_root': str(root), 'prepared_root': str(prepared_root),
                'initial_policy': str(initial_policy), 'lambda_force': lambda_force,
                'horizon': horizon, 'steps': steps, 'seed': seed,
                'output': str(output), 'device': str(device), 'precision': precision,
                'episode_names': episode_names, 'episode_count': len(episode_names)}
    print(json.dumps(resolved, indent=2), flush=True)
    prepare_output(output, overwrite, dry_run)
    if dry_run:
        return
    seed_everything(seed)
    dataset = ForceDreamingDataset(str(dataset_cfg['repo_id']), root, prepared_root,
                                   horizon, float(dataset_cfg['fps']), episode_names)
    batch_size = positive_int(training_cfg, 'batch_size', 'training')
    workers = int(training_cfg.get('num_workers', 4))
    if workers < 0 or len(dataset) < batch_size:
        raise ValueError('Invalid workers or batch size exceeds dataset length')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == 'cuda', drop_last=True,
                        persistent_workers=workers > 0)
    stats = load_stats(root)
    from lerobot.policies.act.modeling_act import ACTPolicy
    policy = ACTPolicy.from_pretrained(initial_policy)
    model = ForceDreamingACT(policy, force_dim=6).to(device)
    model.train()
    if not model.act_policy.training or not model.act_policy.model.training:
        raise RuntimeError('ACT policy did not enter training mode')
    optimizer = torch.optim.AdamW(model.parameters(),
        lr=positive_float(training_cfg, 'learning_rate', 'training'),
        weight_decay=float(training_cfg.get('weight_decay', 1e-4)))
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16' and device.type == 'cuda')
    max_grad_norm = positive_float(training_cfg, 'max_grad_norm', 'training')
    log_every = positive_int(training_cfg, 'log_every_steps', 'training')
    checkpoint_every = positive_int(training_cfg, 'checkpoint_every_steps', 'training')
    iterator = iter(loader)
    try:
        for step in range(1, steps+1):
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw_batch = next(iterator)
            batch, future_ft, future_pad = move_and_normalize_batch(raw_batch, stats, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                losses, _ = model(batch, future_ft, future_pad, lambda_force)
            if not all(bool(torch.isfinite(value).all()) for value in
                       (losses.total, losses.act, losses.force)):
                raise FloatingPointError(f'Non-finite loss at step {step}')
            scaler.scale(losses.total).backward()
            scaler.unscale_(optimizer)
            bad = nonfinite_gradient_names(model)
            if bad:
                raise FloatingPointError(f'Non-finite gradients at step {step}: {bad[:20]}')
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if not bool(torch.isfinite(gradient_norm)):
                raise FloatingPointError(f'Non-finite gradient norm at step {step}')
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % log_every == 0:
                print(f'step={step} total={losses.total.item():.6f} '
                      f'act={losses.act.item():.6f} force={losses.force.item():.6f} '
                      f'lambda_force={lambda_force:g} precision={precision} '
                      f'grad_norm={float(gradient_norm):.6f} '
                      f'valid_force_elements={losses.valid_force_elements}', flush=True)
            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(output, model, optimizer, scaler, step, resolved)
    finally:
        model.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner dream-train')
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--lambda-force', type=float, choices=_ALLOWED_LAMBDAS)
    parser.add_argument('--precision', choices=('fp32', 'bf16', 'fp16'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    train(args.config, args.seed, args.max_steps, args.lambda_force,
          args.precision, args.overwrite, args.dry_run)

if __name__ == '__main__':
    main()

```



