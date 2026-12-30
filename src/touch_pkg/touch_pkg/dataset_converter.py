"""Convert prepared 12-D force-conditioned UR5e episodes into LeRobotDataset format.

Supports both image regimes via the shared ``act_pkg.optflow`` module:
  * 2 raw RGB streams (``image_processing.enabled: false`` or ``method: none``)
  * 2 raw RGB + 2 DIS optical-flow streams (``enabled: true``, ``method: dis``)

Optical flow is computed in a single streaming pass over the full raw timeline
with an O(baseline_frames) ring buffer, preserving exact ``t - baseline_frames``
references even when ``prepare_force`` filters rows, while decoding each image once.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import shutil
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from act_pkg.optflow import (
    DISConfig,
    DISProcessor,
    flow_feature_names,
    resolve_image_processing,
)

from .split_resolver import resolve
from .step7_config import load_yaml

REQUIRED_KEYS: tuple[str, ...] = (
    "observation_state",
    "observation_q_robot",
    "observation_ft",
    "action",
)
DEFAULT_TASK = "ur5e batting with force conditioning"
EXPECTED_IMAGE_SIZE: tuple[int, int] = (512, 512)


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    """Retrieve a required key from ``mapping`` or raise a clear KeyError."""
    if key not in mapping:
        raise KeyError(f"Missing required setting: {section}.{key}")
    return mapping[key]


def validate_split_ranges(ranges: Any) -> list[tuple[int, int]]:
    """Validate inclusive ``[first, last]`` episode ranges (retained for utility callers)."""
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
    """Extract numeric index from an ``episode_<N>`` directory path."""
    if not path.name.startswith("episode_"):
        raise ValueError(f"Invalid episode directory name: {path.name}")
    try:
        return int(path.name.removeprefix("episode_"))
    except ValueError as error:
        raise ValueError(f"Invalid episode directory name: {path.name}") from error


def select_episodes(raw_root: Path, ranges: list[tuple[int, int]]) -> list[Path]:
    """Select sorted episode directories under ``raw_root`` matching ``ranges``."""
    selected: list[Path] = []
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
    """Read all rows from an episode's ``data.csv``."""
    csv_path = episode_dir / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{csv_path}: no rows")
    return rows


def image_from_row(episode_dir: Path, row: dict[str, str], key: str) -> Image.Image:
    """Safely load and decode one RGB PIL image referenced by ``row[key]``."""
    relative = row.get(key)
    if not relative:
        raise ValueError(f"{episode_dir / 'data.csv'}: missing {key}")

    rel_path = Path(relative)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"{episode_dir.name}: unsafe image path {relative!r}")

    image_path = episode_dir / rel_path
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    try:
        with Image.open(image_path) as image:
            image.load()
            return image.convert("RGB").copy()
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"Could not decode image: {image_path}") from error


def _load_resized_pil(
    episode_dir: Path,
    row: dict[str, str],
    key: str,
    width: int,
    height: int,
) -> Image.Image:
    """Decode and resize an episode camera image to ``(width, height)`` RGB."""
    image = image_from_row(episode_dir, row, key)
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image


def load_prepared(prepared_root: Path, episode_name: str) -> dict[str, np.ndarray]:
    """Load and strictly validate a prepared ``.npz`` force-conditioned episode."""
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
        raise ValueError(f"{path}: observation_state must be [T, 12], got {state.shape}")
    if q_robot.shape != (len(state), 6) or ft.shape != (len(state), 6):
        raise ValueError(f"{path}: q_robot and ft must be [T, 6]")
    if action.shape != (len(state), 6):
        raise ValueError(f"{path}: action must be [T, 6], got {action.shape}")
    if not all(np.isfinite(arr).all() for arr in (state, q_robot, ft, action)):
        raise ValueError(f"{path}: arrays contain non-finite values")
    return result


def _validated_row_indices(
    episode_dir: Path,
    rows: list[dict[str, str]],
    prepared: dict[str, np.ndarray],
) -> np.ndarray:
    """Resolve and validate monotonically increasing CSV row indices for prepared frames."""
    expected_len = len(prepared["observation_state"])
    raw_indices = prepared.get("source_row_indices")
    if raw_indices is None:
        if len(rows) != expected_len:
            raise ValueError(
                f"{episode_dir.name}: CSV has {len(rows)} rows but prepared archive has "
                f"{expected_len}; regenerate prepared data with source_row_indices"
            )
        return np.arange(len(rows), dtype=np.int64)

    indices = np.asarray(raw_indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) != expected_len:
        raise ValueError(f"{episode_dir.name}: source_row_indices length mismatch")
    if len(indices) == 0:
        raise ValueError(f"{episode_dir.name}: source_row_indices is empty")
    if int(indices[0]) < 0 or int(indices[-1]) >= len(rows):
        raise ValueError(f"{episode_dir.name}: source_row_indices out of CSV bounds")
    if np.any(np.diff(indices) <= 0):
        raise ValueError(f"{episode_dir.name}: source_row_indices must be strictly increasing")
    return indices


def create_dataset(
    repo_id: str,
    root: Path,
    fps: int,
    use_dis: bool = False,
):
    """Create a LeRobotDataset preserving the Step 7/8 CHW image and 12-D state schema."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    height, width = EXPECTED_IMAGE_SIZE
    image_feature = {
        "dtype": "image",
        "shape": (3, height, width),
        "names": ["channels", "height", "width"],
    }
    features: dict[str, Any] = {
        "observation.images.left": dict(image_feature),
        "observation.images.right": dict(image_feature),
        "observation.state": {
            "dtype": "float32",
            "shape": (12,),
            "names": {
                "motors": [
                    "q_robot_0", "q_robot_1", "q_robot_2",
                    "q_robot_3", "q_robot_4", "q_robot_5",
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
    if use_dis:
        for flow_key in flow_feature_names():
            features[flow_key] = dict(image_feature)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=root,
        robot_type="ur5e_force_act",
        features=features,
        use_videos=False,
    )


def _clear_episode_buffer_compatibly(dataset) -> None:
    method = getattr(dataset, "clear_episode_buffer", None)
    if method is None:
        return
    kwargs = (
        {"delete_images": True}
        if "delete_images" in inspect.signature(method).parameters
        else {}
    )
    method(**kwargs)


def _finalize_dataset_compatibly(dataset) -> None:
    method = getattr(dataset, "finalize", None)
    if callable(method):
        method()


def _emit_episode_frames(
    dataset,
    episode_dir: Path,
    rows: list[dict[str, str]],
    prepared: dict[str, np.ndarray],
    row_indices: np.ndarray,
    *,
    width: int,
    height: int,
    mode: str,
    dis_config: DISConfig,
) -> None:
    """Stream one episode into ``dataset`` with single-pass RGB decoding and DIS flow."""
    left_flow_key, right_flow_key = flow_feature_names()

    try:
        if mode == "none":
            for prepared_idx, csv_idx in enumerate(row_indices):
                row = rows[int(csv_idx)]
                left_img = _load_resized_pil(episode_dir, row, "image1_path", width, height)
                right_img = _load_resized_pil(episode_dir, row, "image2_path", width, height)
                dataset.add_frame(
                    {
                        "observation.images.left": left_img,
                        "observation.images.right": right_img,
                        "observation.state": prepared["observation_state"][prepared_idx].astype(np.float32),
                        "observation.q_robot": prepared["observation_q_robot"][prepared_idx].astype(np.float32),
                        "observation.ft": prepared["observation_ft"][prepared_idx].astype(np.float32),
                        "action": prepared["action"][prepared_idx].astype(np.float32),
                        "task": DEFAULT_TASK,
                    }
                )
        else:
            # Stream across the full raw timeline [0 .. last_selected_row] with a
            # bounded ring buffer so t - baseline_frames references remain exact
            # even when prepare_force filtered rows, while keeping memory O(lag).
            lag = dis_config.baseline_frames
            left_engine = DISProcessor(dis_config)
            right_engine = DISProcessor(dis_config)
            left_history: deque[np.ndarray] = deque(maxlen=lag + 1)
            right_history: deque[np.ndarray] = deque(maxlen=lag + 1)

            next_ptr = 0
            last_needed_row = int(row_indices[-1])
            for csv_idx in range(last_needed_row + 1):
                row = rows[csv_idx]
                left_img = _load_resized_pil(episode_dir, row, "image1_path", width, height)
                right_img = _load_resized_pil(episode_dir, row, "image2_path", width, height)

                left_rgb = np.asarray(left_img, dtype=np.uint8)
                right_rgb = np.asarray(right_img, dtype=np.uint8)
                left_history.append(left_rgb)
                right_history.append(right_rgb)

                if next_ptr < len(row_indices) and csv_idx == int(row_indices[next_ptr]):
                    baseline_idx = max(0, len(left_history) - 1 - lag)
                    left_flow = left_engine.process(left_history[baseline_idx], left_rgb)
                    right_flow = right_engine.process(right_history[baseline_idx], right_rgb)

                    dataset.add_frame(
                        {
                            "observation.images.left": left_img,
                            "observation.images.right": right_img,
                            left_flow_key: Image.fromarray(left_flow),
                            right_flow_key: Image.fromarray(right_flow),
                            "observation.state": prepared["observation_state"][next_ptr].astype(np.float32),
                            "observation.q_robot": prepared["observation_q_robot"][next_ptr].astype(np.float32),
                            "observation.ft": prepared["observation_ft"][next_ptr].astype(np.float32),
                            "action": prepared["action"][next_ptr].astype(np.float32),
                            "task": DEFAULT_TASK,
                        }
                    )
                    next_ptr += 1

            if next_ptr != len(row_indices):
                raise RuntimeError(
                    f"{episode_dir.name}: emitted {next_ptr} frames, expected {len(row_indices)}"
                )

        dataset.save_episode()
    except Exception:
        _clear_episode_buffer_compatibly(dataset)
        raise


def convert_split(
    config: dict[str, Any],
    split_name: str,
    overwrite: bool,
) -> dict[str, Any]:
    """Convert one force-conditioned split (``train`` or ``validation``) to LeRobotDataset."""
    dataset_config = require(config, "dataset", "root")
    splits = require(dataset_config, "splits", "dataset")
    split = require(splits, split_name, "dataset.splits")

    raw_root = Path(require(dataset_config, "raw_root", "dataset")).expanduser().resolve()
    prepared_root = Path(require(dataset_config, "prepared_root", "dataset")).expanduser().resolve()
    output_root = Path(
        require(split, "output_root", f"dataset.splits.{split_name}")
    ).expanduser().resolve()
    repo_id = str(require(split, "repo_id", f"dataset.splits.{split_name}"))
    fps = int(require(dataset_config, "fps", "dataset"))
    if fps < 1:
        raise ValueError(f"dataset.fps must be positive, got {fps}")

    image_size = tuple(int(dim) for dim in dataset_config.get("image_size", list(EXPECTED_IMAGE_SIZE)))
    if image_size != EXPECTED_IMAGE_SIZE:
        raise ValueError(
            f"This converter requires image_size: {list(EXPECTED_IMAGE_SIZE)}, got {list(image_size)}"
        )
    height, width = image_size

    mode, dis_config = resolve_image_processing(dataset_config)
    episode_names = resolve(config, split=split_name, require_prepared=True)
    episodes = [raw_root / name for name in episode_names]

    # Pre-validate all CSVs, prepared archives, and row alignments before
    # deleting any previously converted output directory.
    staged: list[tuple[Path, list[dict[str, str]], dict[str, np.ndarray], np.ndarray]] = []
    for episode_dir in episodes:
        rows = read_csv_rows(episode_dir)
        prepared = load_prepared(prepared_root, episode_dir.name)
        row_indices = _validated_row_indices(episode_dir, rows, prepared)
        staged.append((episode_dir, rows, prepared, row_indices))

    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists: {output_root}; pass --overwrite")
        if output_root.is_symlink():
            raise ValueError(f"Refusing to remove symlinked output path: {output_root}")
        shutil.rmtree(output_root)

    dataset = create_dataset(repo_id, output_root, fps, use_dis=(mode == "dis"))
    converted: list[dict[str, Any]] = []
    try:
        for episode_dir, rows, prepared, row_indices in staged:
            _emit_episode_frames(
                dataset,
                episode_dir,
                rows,
                prepared,
                row_indices,
                width=width,
                height=height,
                mode=mode,
                dis_config=dis_config,
            )
            converted.append({"episode": episode_dir.name, "frames": len(row_indices)})
            print(
                f"[{split_name}] added {episode_dir.name} ({len(row_indices)} frames)",
                flush=True,
            )
    finally:
        _finalize_dataset_compatibly(dataset)

    report = {
        "split": split_name,
        "repo_id": repo_id,
        "root": str(output_root),
        "episodes": converted,
        "image_processing": dataset_config.get("image_processing", {"method": "none"}),
    }
    (output_root / "conversion_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for force-conditioned LeRobot dataset conversion."""
    parser = argparse.ArgumentParser(
        prog="touch_runner convert",
        description="Convert prepared force-conditioned episodes to LeRobotDataset",
    )
    parser.add_argument("--config", required=True, help="Path to dataset_force_act.yaml")
    parser.add_argument("--split", choices=("train", "validation", "all"), default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = load_yaml(args.config)
    selected = ("train", "validation") if args.split == "all" else (args.split,)
    reports = [convert_split(config, name, args.overwrite) for name in selected]

    summary_path = Path(
        config["dataset"].get(
            "summary", "/workspace/datasets/lerobot/force_conversion_summary.json"
        )
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({"splits": reports}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Converted split(s): {', '.join(selected)}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()