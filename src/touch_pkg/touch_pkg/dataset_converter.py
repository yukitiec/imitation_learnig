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
from act_pkg.optflow import DISProcessor, DISConfig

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


def create_dataset(repo_id: str, root: Path, fps: int, use_dis: bool = False):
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
    if use_dis:
        for name in ('observation.images.left_flow', 'observation.images.right_flow'):
            features[name] = {'dtype': 'image', 'shape': (3, 512, 512),
                              'names': ['channels', 'height', 'width']}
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

    image_cfg = dataset_config.get('image_processing', {})
    mode = image_cfg.get('method', 'none') if image_cfg.get('enabled', False) else 'none'
    if mode not in ('none', 'dis'):
        raise ValueError('Touch image_processing.method must be none or dis')
    dis_cfg = DISConfig.from_mapping(image_cfg.get('dis', {})) if mode == 'dis' else None
    episodes = [raw_root / name for name in resolve(config, split=split_name, require_prepared=True)]
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists: {output_root}; pass --overwrite")
        shutil.rmtree(output_root)

    dataset = create_dataset(repo_id, output_root, fps, use_dis=mode == "dis")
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

        # Compute optical flow on the full raw timeline before selecting prepared rows.
        # This preserves t-3 reference frames even when force preparation filters rows.
        flow_left = flow_right = None
        if mode == 'dis':
            engines = (DISProcessor(dis_cfg), DISProcessor(dis_cfg))
            raw_left = [np.asarray(image_from_row(episode_dir, row, 'image1_path').resize(image_size), dtype=np.uint8) for row in rows]
            raw_right = [np.asarray(image_from_row(episode_dir, row, 'image2_path').resize(image_size), dtype=np.uint8) for row in rows]
            lag = dis_cfg.baseline_frames
            flow_left = [engines[0].process(raw_left[max(0, i-lag)], raw_left[i]) for i in range(len(rows))]
            flow_right = [engines[1].process(raw_right[max(0, i-lag)], raw_right[i]) for i in range(len(rows))]
        for prepared_index, csv_index in enumerate(row_indices):
            row = rows[int(csv_index)]
            left = image_from_row(episode_dir, row, "image1_path").resize(image_size)
            right = image_from_row(episode_dir, row, "image2_path").resize(image_size)
            frame = {
                    "observation.images.left": left,
                    "observation.images.right": right,
                    "observation.state": prepared["observation_state"][prepared_index].astype(np.float32),
                    "observation.q_robot": prepared["observation_q_robot"][prepared_index].astype(np.float32),
                    "observation.ft": prepared["observation_ft"][prepared_index].astype(np.float32),
                    "action": prepared["action"][prepared_index].astype(np.float32),
					"task" : "ur5e batting with force conditioning",
                }
            if mode == 'dis':
                frame['observation.images.left_flow'] = Image.fromarray(flow_left[int(csv_index)])
                frame['observation.images.right_flow'] = Image.fromarray(flow_right[int(csv_index)])
            dataset.add_frame(frame)
        dataset.save_episode()
        converted.append({"episode": episode_dir.name, "frames": len(row_indices)})
        print(f"[{split_name}] adding {episode_dir.name} ({len(row_indices)} frames)", flush=True)

    report = {"split": split_name, "repo_id": repo_id, "root": str(output_root), "episodes": converted, "image_processing": image_cfg}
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
