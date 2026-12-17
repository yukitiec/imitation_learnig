# Incorporate Optical FLow Image to the input information

- Please incorporate the Optical Flow Images to the input of DL models using `act_pkg/act_pkg/optflow.py`
- I will start with ACT model first, followed by extention to other models, `touch_pkg`, `diffusion_pkg` and `flow_pkg`.
- Please fully implement the necessary files with comments.
- If `none` is selected in yaml file, original 2 images are used.
- If `dis` is selected in yaml file, 2 original images and 2 optical flow images are used.
- I am wondering whether I should use same image encoder for the pair of original and optical flow image.
	- What do you think about this? and please implement in your recommended way.

## Overview
- In batting, the robot target is considered to move dynamically.
- To explicitly show which is the target object for deep learning model, dynamic object extraction and motion estimation would be beneficial.
- To achieve both, optical flow method is adopted.
- Rather than sparse optical flow, fast dense optical flow sounds better.
	- not depend on feature extractor.
- Dense Inverse Search (DIS)-based optical flow
- Considering the dynamics of batting, optical flow between the current frame and one from 0.05-sec (3 frame) ago would be better.
	- The optical flow image show the forward/backward motion, thereby two balls appearing.
	- This will enable the system to understand the ball trajectory, which will implicitly help the robot to predict the future hitting position.

## TEST RUN
### DIS optical flow
- directory structure
```text
<root_dir>/
|- image1/
|----- *.png
|- image2/
|----- *.png
```
```bash
# LAUNCH DOCKER IMAGE ##
#training
cd ~/imitation_ws && python3 scripts/launch.py \
  training \
  --name imitation_training_touch \
  --keep

# runtime
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep

#########################

# RUN TEST SCRIPT WITH OFFLINE VIDEO
python3 -m act_pkg.test_img_process \
  --root /workspace/datasets/raw/episode_000001/images \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --method dis \
  --output /workspace/outputs/dis_comparison.mp4
```

## FILE to Revise
#### `act_pkg/act_pkg/optflow.py`
```python
"""DIS dense optical flow. Stateless pair API for offline and online pipelines.

Inputs/outputs are RGB uint8 HWC. Output is a 3-channel RGB flow visualization;
raw displacement vectors are available via compute_vectors().
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass(frozen=True)
class DISConfig:
    enabled: bool = False
    baseline_frames: int = 6
    preset: str = 'MEDIUM'
    max_visual_motion_px: float = 20.0

    @classmethod
    def from_mapping(cls, data):
        cfg = cls(**data)
        if cfg.baseline_frames < 1 or cfg.preset.upper() not in ('ULTRAFAST','FAST','MEDIUM') or cfg.max_visual_motion_px <= 0:
            raise ValueError('Invalid DIS optical flow settings')
        return cfg

class DISProcessor:
    def __init__(self, config: DISConfig):
        self.config = config
        preset = getattr(cv2, 'DISOPTICAL_FLOW_PRESET_' + config.preset.upper())
        self.engine = cv2.DISOpticalFlow_create(preset)

    def compute_vectors(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        if baseline_rgb.shape != current_rgb.shape or baseline_rgb.ndim != 3 or baseline_rgb.shape[2] != 3:
            raise ValueError('RGB images must share [H,W,3] shape')
        if baseline_rgb.dtype != np.uint8 or current_rgb.dtype != np.uint8:
            raise ValueError('RGB images must be uint8')
        a = cv2.cvtColor(baseline_rgb, cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
        return self.engine.calc(a, b, None)

    def process(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        flow = self.compute_vectors(baseline_rgb, current_rgb)
        magnitude, angle = cv2.cartToPolar(flow[...,0], flow[...,1], angleInDegrees=True)
        hsv = np.empty((*magnitude.shape,3), dtype=np.uint8)
        hsv[...,0] = np.mod(angle / 2, 180).astype(np.uint8)
        hsv[...,1] = 255
        hsv[...,2] = np.clip(magnitude / self.config.max_visual_motion_px * 255, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

```

#### `act_pkg/act_pkg/test_image_processing.py`
```python
"""Compare raw cameras and DIS/BGS in a 2x2 video dashboard."""
from __future__ import annotations
import argparse
from collections import deque
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import yaml
from .optflow import DISConfig, DISProcessor
from .bgs import BGSConfig, BGSProcessor


def read_config(path):
    with Path(path).open(encoding='utf-8') as f:
        dataset = yaml.safe_load(f)['dataset']
    cfg = dataset.get('image_processing', {})
    method = str(cfg.get('method', 'dis')).lower()
    if method not in ('none', 'dis', 'bgs'):
        raise ValueError('image_processing.method must be none, dis, or bgs')
    return dataset, cfg, method


def frames_in(folder):
    paths = sorted(folder.glob('*.png'))
    if not paths:
        raise FileNotFoundError(f'No PNG images: {folder}')
    return paths


def read_rgb(path, size):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unable to read {path}')
    return cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def panel(rgb, title):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0,0), (min(bgr.shape[1]-1,430),32), (18,18,18), -1)
    cv2.putText(bgr,title,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    return bgr


def run(root, config_path, output, method_override=None, show=False, max_frames=None):
    dataset, settings, method = read_config(config_path)
    if method_override:
        method = method_override
    size_hw = dataset.get('image_size',[512,512])
    height,width = map(int,size_hw)
    size=(width,height)
    left,right = frames_in(Path(root)/'image1'),frames_in(Path(root)/'image2')
    if len(left) != len(right):
        raise ValueError(f'Camera frame count mismatch: {len(left)} vs {len(right)}')
    if [p.name for p in left] != [p.name for p in right]:
        raise ValueError('Camera PNG basenames must match for synchronized comparison')
    fps = float(dataset.get('fps',60))
    dis_cfg = DISConfig.from_mapping(settings.get('dis',{}))
    bgs_cfg = BGSConfig.from_mapping(settings.get('bgs',{}))
    lag = dis_cfg.baseline_frames if method=='dis' else bgs_cfg.baseline_frames if method=='bgs' else 0
    processors = ([DISProcessor(dis_cfg),DISProcessor(dis_cfg)] if method=='dis'
                  else [BGSProcessor(bgs_cfg),BGSProcessor(bgs_cfg)] if method=='bgs' else [])
    histories = [deque(maxlen=lag+1),deque(maxlen=lag+1)]
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),20,(width*2,height*2))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot create {output}')
    count=min(len(left),len(right),max_frames if max_frames is not None else len(left))
    processed=0
    started=perf_counter()
    try:
        for i in range(count):
            loop_start=perf_counter()
            current=[read_rgb(left[i],size),read_rgb(right[i],size)]
            results=[]
            for camera in range(2):
                histories[camera].append(current[camera])
                if method=='none':
                    result=current[camera]
                elif len(histories[camera])<lag+1:
                    result=np.zeros_like(current[camera])
                elif method=='dis':
                    result=processors[camera].process(histories[camera][0],current[camera])
                else:
                    result=processors[camera].process(list(histories[camera]))
                results.append(result)
            processed+=1
            elapsed=perf_counter()-started
            avg_fps=processed/max(elapsed,1e-9)
            dashboard=np.vstack((np.hstack((panel(current[0],f'Original image1 | {avg_fps:.1f} fps'),
                                            panel(current[1],'Original image2'))),
                                 np.hstack((panel(results[0],f'{method.upper()} image1'),
                                            panel(results[1],f'{method.upper()} image2')))))
            writer.write(dashboard)
            if show:
                cv2.imshow('Image processing comparison',dashboard)
                if cv2.waitKey(1)&255==27:
                    break
    finally:
        writer.release()
        if show:
            cv2.destroyAllWindows()
    elapsed=perf_counter()-started
    print(f'method={method} frames={processed} throughput_fps={processed/max(elapsed,1e-9):.2f} output={output}')


def main(argv=None):
    parser=argparse.ArgumentParser(description='DIS / BGS comparison dashboard')
    parser.add_argument('--root',required=True,help='Folder containing image1/ and image2/')
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',default='/workspace/outputs/img_process_test.mp4')
    parser.add_argument('--method',choices=('none','dis','bgs'))
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--max-frames',type=int)
    args=parser.parse_args(argv)
    run(args.root,args.config,args.output,args.method,args.show,args.max_frames)

if __name__=='__main__':
    main()

```

### Training

#### `act_pkg/act_pkg/dataset_converter.py`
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

#### `act_pkg/act_pkg/train_act.py`
```python
from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import torch

from .common import load_yaml, write_json

SUPPORTED_PRECISIONS = {"fp32", "fp16", "bf16"}


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise KeyError(f"Missing required setting: {section}.{key}")
    return mapping[key]


def bool_flag(value: bool) -> str:
    return "true" if value else "false"


def cli_flag(name: str, value: Any) -> str:
    if isinstance(value, bool):
        value = bool_flag(value)
    return f"--{name}={value}"


def resolve_training_dataset(dataset_config: dict[str, Any]) -> tuple[str, Path]:
    """Resolve the train-only LeRobot dataset repository ID and local root."""
    if "splits" in dataset_config:
        splits = require(dataset_config, "splits", "dataset")
        train_split = require(splits, "train", "dataset.splits")
        repo_id = str(require(train_split, "repo_id", "dataset.splits.train"))
        root = Path(require(train_split, "output_root", "dataset.splits.train"))
    else:
        repo_id = str(require(dataset_config, "repo_id", "dataset"))
        root = Path(require(dataset_config, "root", "dataset"))

    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Training dataset does not exist: {root}. Convert the train split first."
        )
    if not (root / "meta").is_dir():
        raise FileNotFoundError(
            f"LeRobot metadata directory is missing: {root / 'meta'}"
        )
    return repo_id, root


def load_resolved_configuration(
    config_path: str,
    seed_override: int | None,
) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    config = load_yaml(path)

    # Keep train_act.yaml unchanged. If its sibling dataset.yaml defines
    # episode-level splits, the train split is authoritative.
    dataset_path = path.with_name("dataset.yaml")
    if dataset_path.is_file():
        dataset_document = load_yaml(dataset_path)
        split_dataset = dataset_document.get("dataset", {})
        if "splits" in split_dataset:
            config["dataset"] = split_dataset

    dataset_config = require(config, "dataset", "root")
    policy_config = require(config, "policy", "root")
    training_config = require(config, "training", "root")
    output_config = require(config, "output", "root")

    if str(policy_config.get("type", "act")) != "act":
        raise ValueError("policy.type must be 'act'")

    repo_id, dataset_root = resolve_training_dataset(dataset_config)
    seed = int(training_config.get("seed", 0) if seed_override is None else seed_override)
    if seed < 0:
        raise ValueError("seed must be non-negative")

    positive_values = {
        "training.batch_size": int(require(training_config, "batch_size", "training")),
        "training.steps": int(require(training_config, "steps", "training")),
        "training.log_every_steps": int(
            require(training_config, "log_every_steps", "training")
        ),
        "training.checkpoint_every_steps": int(
            require(training_config, "checkpoint_every_steps", "training")
        ),
        "policy.chunk_size": int(require(policy_config, "chunk_size", "policy")),
        "policy.execution_horizon": int(
            require(policy_config, "execution_horizon", "policy")
        ),
    }
    for name, value in positive_values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if positive_values["policy.execution_horizon"] > positive_values["policy.chunk_size"]:
        raise ValueError("policy.execution_horizon cannot exceed policy.chunk_size")

    device = str(training_config.get("device", "cuda"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested, but torch.cuda.is_available() is false")

    precision = str(training_config.get("precision", "fp32")).lower()
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"training.precision must be one of {sorted(SUPPORTED_PRECISIONS)}"
        )

    output_root = Path(require(output_config, "directory", "output")).expanduser().resolve()

    # LeRobot ACT defaults policy.push_to_hub=True. Local training must
    # explicitly disable it unless a model repository ID is supplied.
    push_to_hub = bool(output_config.get("push_to_hub", False))
    policy_repo_id = output_config.get("policy_repo_id")
    if push_to_hub and not policy_repo_id:
        raise ValueError(
            "output.push_to_hub is true, but output.policy_repo_id is missing"
        )

    return {
        "config_path": path,
        "repo_id": repo_id,
        "dataset_root": dataset_root,
        "policy": policy_config,
        "training": training_config,
        "output": output_config,
        "output_root": output_root,
        "seed": seed,
        "device": device,
        "precision": precision,
        "push_to_hub": push_to_hub,
        "policy_repo_id": policy_repo_id,
        "validated": positive_values,
    }


def build_command(resolved: dict[str, Any], output_dir: Path) -> list[str]:
    policy = resolved["policy"]
    training = resolved["training"]
    output = resolved["output"]

    command = [
        "lerobot-train",
        cli_flag("dataset.repo_id", resolved["repo_id"]),
        cli_flag("dataset.root", resolved["dataset_root"]),
        cli_flag("policy.type", "act"),
        cli_flag("policy.chunk_size", int(policy["chunk_size"])),
        cli_flag("policy.n_action_steps", int(policy["execution_horizon"])),
        cli_flag("policy.device", resolved["device"]),
        cli_flag("policy.push_to_hub", resolved["push_to_hub"]),
        cli_flag("batch_size", int(training["batch_size"])),
        cli_flag("steps", int(training["steps"])),
        cli_flag("log_freq", int(training["log_every_steps"])),
        cli_flag("save_freq", int(training["checkpoint_every_steps"])),
        cli_flag("output_dir", output_dir),
        cli_flag(
            "job_name",
            f"{output.get('job_name', 'ur5e_act')}_seed_{resolved['seed']}",
        ),
        cli_flag("seed", resolved["seed"]),
        cli_flag("wandb.enable", bool(training.get("wandb", False))),
    ]

    if resolved["push_to_hub"]:
        command.append(cli_flag("policy.repo_id", resolved["policy_repo_id"]))
        if "private" in output:
            command.append(cli_flag("policy.private", bool(output["private"])))

    # ACTConfig in the pinned LeRobot checkout accepts policy.use_amp but not
    # policy.dtype. Map fp16/bf16 requests to AMP and let PyTorch choose the
    # supported AMP dtype internally. Do not forward policy.dtype.
    command.append(cli_flag("policy.use_amp", resolved["precision"] != "fp32"))
    return command


def ensure_safe_seed_path(output_dir: Path, output_root: Path) -> None:
    resolved_output = output_dir.resolve()
    resolved_root = output_root.resolve()
    if resolved_output == resolved_root or resolved_root not in resolved_output.parents:
        raise ValueError(
            f"Unsafe run path {resolved_output}; expected a child of {resolved_root}"
        )
    if not resolved_output.name.startswith("seed_"):
        raise ValueError(f"Run directory must be named seed_N: {resolved_output}")
    suffix = resolved_output.name.removeprefix("seed_")
    if not suffix.isdigit():
        raise ValueError(f"Run directory must end in a numeric seed: {resolved_output}")
    if output_dir.is_symlink():
        raise ValueError(f"Refusing to operate on symlinked run directory: {output_dir}")


def remove_existing_run(output_dir: Path, output_root: Path) -> None:
    ensure_safe_seed_path(output_dir, output_root)
    if not output_dir.exists():
        return
    print(f"Removing existing training output: {output_dir}", flush=True)
    shutil.rmtree(output_dir)


def remove_pending_manifest(manifest: Path, output_root: Path) -> None:
    resolved_manifest = manifest.resolve()
    resolved_root = output_root.resolve()
    if resolved_root not in resolved_manifest.parents:
        raise ValueError(f"Unsafe manifest path: {resolved_manifest}")
    if manifest.is_symlink():
        raise ValueError(f"Refusing to remove symlinked manifest: {manifest}")
    manifest.unlink(missing_ok=True)


def build_manifest(
    resolved: dict[str, Any], output_dir: Path, command: list[str]
) -> dict[str, Any]:
    return {
        "config_path": str(resolved["config_path"]),
        "seed": resolved["seed"],
        "training_dataset_repo_id": resolved["repo_id"],
        "training_dataset_root": str(resolved["dataset_root"]),
        "output_directory": str(output_dir),
        "device": resolved["device"],
        "requested_precision": resolved["precision"],
        "effective_precision": (
            "fp32" if resolved["precision"] == "fp32" else "LeRobot ACT AMP"
        ),
        "push_to_hub": resolved["push_to_hub"],
        "policy_repo_id": resolved["policy_repo_id"],
        "command": command,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def train(
    config_path: str,
    seed_override: int | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> None:
    resolved = load_resolved_configuration(config_path, seed_override)
    output_root: Path = resolved["output_root"]
    output_dir = output_root / f"seed_{resolved['seed']}"
    pending_manifest = output_root / f"seed_{resolved['seed']}_training_manifest.json"

    ensure_safe_seed_path(output_dir, output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if output_dir.exists():
        if overwrite:
            remove_existing_run(output_dir, output_root)
        elif output_dir.is_dir() and not any(output_dir.iterdir()):
            output_dir.rmdir()
        else:
            raise FileExistsError(
                f"Training output already exists: {output_dir}. "
                "Use --overwrite only when you intend to restart this seed."
            )

    # A pending manifest is diagnostic metadata, not a completed run. Replace
    # it automatically so failed attempts do not require manual cleanup.
    remove_pending_manifest(pending_manifest, output_root)

    command = build_command(resolved, output_dir)
    manifest = build_manifest(resolved, output_dir, command)
    write_json(pending_manifest, manifest)

    print("Executing:", shlex.join(command), flush=True)
    if dry_run:
        print(f"Dry run only. Manifest: {pending_manifest}", flush=True)
        return

    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"LeRobot training failed with exit status {completed.returncode}. "
            f"Manifest retained at {pending_manifest}"
        )

    if not output_dir.is_dir():
        raise RuntimeError(
            f"LeRobot exited successfully but did not create: {output_dir}"
        )

    final_manifest = output_dir / "training_manifest.json"
    shutil.move(str(pending_manifest), str(final_manifest))
    print(f"Training completed. Manifest: {final_manifest}", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Train ACT on the train-only LeRobot dataset split."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete only the selected seed_N run before starting.",
    )
    arguments = parser.parse_args(argv)
    train(
        arguments.config,
        arguments.seed,
        arguments.dry_run,
        arguments.overwrite,
    )


if __name__ == "__main__":
    main()

```

#### `act_pkg/act_pkg/evaluate_act.py`
```python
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

    policies = []
    for checkpoint in checkpoint_paths:
        policy = ACTPolicy.from_pretrained(checkpoint)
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

```

#### `act_pkg/config/dataset.yaml`
```yaml
dataset:
  raw_root: /workspace/datasets/raw
  episode_glob: "episode_*"
  output_root: /workspace/datasets/lerobot/ur5e_batting_ximea
  repo_id: local/ur5e_batting_ximea
  task: "bat the ball"
  fps: 60
  image_size: [512, 512]
  use_videos: true
  overwrite: true
  use_ee_pose: false
  use_ee_twist: false
  use_ft: false
  action_lowpass_hz: 20.0
  action_abs_limits: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
  splits:
    train:
      ranges: [[2, 8]]
      output_root: /workspace/datasets/lerobot/ur5e_batting_ximea_train
      repo_id: local/ur5e_batting_ximea_train
    validation:
      ranges: [[9, 9]]
      output_root: /workspace/datasets/lerobot/ur5e_batting_ximea_validation
      repo_id: local/ur5e_batting_ximea_validation
  augment:
    enabled: true
    augmentation_factor: 1.5
    seed: 42
    index_start: 100000
    overwrite: true
    brightness:
      enabled: true
      min_factor: 0.8
      max_factor: 1.2
    rotation:
      enabled: true
      max_degrees: 2.0

  # Image operation experiment. Disabled by default for existing ACT/DP/FM datasets.
  # Test: python3 -m act_pkg.test_img_process --root /workspace/datasets/raw/episode_000002/images --config /workspace/src/act_pkg/config/dataset.yaml --method dis
  image_processing: 
    enabled: false  # Do not change model inputs until training and inference are updated.
    method: dis      # none | dis (first choice) | bgs (second choice : strobo-like image)
    dis:
      enabled: true
      baseline_frames: 3 # 1: too noisy, 3~6 : moderate, 12: large deformation and delay. 
      # forward&backward optical flow -> can estimate the trajectory.. 
      # 0.05 s at 60 fps
      preset: ULTRAFAST    # ULTRAFAST (57 fps) | FAST (50 fps) | MEDIUM (34 fps)
      max_visual_motion_px: 20.0
    bgs: # a bit noisy.
      enabled: false
      baseline_frames: 30  # 0.5 s at 60 fps
      n_overlay: 3       # 3: 50 fps. comparisons at offsets 10, 20, 30
      threshold: 15
      morph_kernel: 3
      dilation_iterations: 2
      min_bbox_size: 15 # length (width, height)
      max_bbox_size: 100 # length (width, height)

```

### RUNTIME

### `act_pkg/act_pkg/observation_buffer.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from cam_pkg.msg import SynchronizedImages

DOF = 6


@dataclass(frozen=True)
class ObservationSnapshot:
    stamp_ns: int
    state: np.ndarray
    left_rgb: np.ndarray
    right_rgb: np.ndarray
    ee_pose: np.ndarray | None
    ee_twist: np.ndarray | None
    force_torque: np.ndarray | None
    image_age_sec: float
    state_age_sec: float


@dataclass(frozen=True)
class _TimedValue:
    stamp_ns: int
    value: np.ndarray


@dataclass(frozen=True)
class _TimedImages:
    stamp_ns: int
    left_rgb: np.ndarray
    right_rgb: np.ndarray


class ObservationBuffer:
    """Thread-safe latest-value ACT buffer with freshness validation."""

    def __init__(
        self,
        node: rclpy.node.Node,
        *,
        image_size: tuple[int, int],
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        use_ee_pose: bool,
        use_ee_twist: bool,
        use_ft: bool,
        callback_group=None,
    ) -> None:
        width, height = map(int, image_size)
        if width <= 0 or height <= 0:
            raise ValueError("image_size must be positive (width, height)")
        for name, value in {
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        self._node = node
        self._bridge = CvBridge()
        self._width = width
        self._height = height
        self._maximum_image_age_sec = float(maximum_image_age_sec)
        self._maximum_state_age_sec = float(maximum_state_age_sec)
        self._use_ee_pose = bool(use_ee_pose)
        self._use_ee_twist = bool(use_ee_twist)
        self._use_ft = bool(use_ft)
        self._lock = RLock()
        self._images: _TimedImages | None = None
        self._state: _TimedValue | None = None
        self._pose: _TimedValue | None = None
        self._twist: _TimedValue | None = None
        self._wrench: _TimedValue | None = None
        self._last_image_error_ns = 0

        sensor_qos = rclpy.qos.qos_profile_sensor_data
        subscriptions = [
            node.create_subscription(
                SynchronizedImages,
                "/camera/synchronized_images",
                self._image_callback,
                sensor_qos,
                callback_group=callback_group,
            ),
            node.create_subscription(
                JointState,
                "/q_robot",
                self._state_callback,
                sensor_qos,
                callback_group=callback_group,
            ),
        ]
        if self._use_ee_pose:
            subscriptions.append(
                node.create_subscription(
                    PoseStamped,
                    "/robot_ee_pose",
                    self._pose_callback,
                    sensor_qos,
                    callback_group=callback_group,
                )
            )
        if self._use_ee_twist:
            subscriptions.append(
                node.create_subscription(
                    TwistStamped,
                    "/robot_ee_twist",
                    self._twist_callback,
                    sensor_qos,
                    callback_group=callback_group,
                )
            )
        if self._use_ft:
            subscriptions.append(
                node.create_subscription(
                    Float64MultiArray,
                    "/ur_ft",
                    self._wrench_callback,
                    sensor_qos,
                    callback_group=callback_group,
                )
            )
        self._subscriptions = tuple(subscriptions)

    @staticmethod
    def _stamp_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    @staticmethod
    def _age_sec(now_ns: int, stamp_ns: int, name: str) -> float:
        age = (now_ns - stamp_ns) * 1.0e-9
        if not np.isfinite(age) or age < 0.0:
            raise RuntimeError(f"{name} has invalid age: {age:.6f} s")
        return age

    def _valid_stamp_or_receive_time(self, stamp: Any, name: str) -> int:
        stamp_ns = self._stamp_ns(stamp)
        if stamp_ns > 0:
            return stamp_ns
        receive_ns = self._node.get_clock().now().nanoseconds
        self._node.get_logger().warning(
            f"{name} has no source timestamp; using callback receipt time"
        )
        return receive_ns

    def _image_callback(self, message: SynchronizedImages) -> None:
        try:
            stamp_ns = self._stamp_ns(message.header.stamp)
            if stamp_ns <= 0:
                raise ValueError("synchronized image stamp is not positive")
            left = self._bridge.imgmsg_to_cv2(message.image1, desired_encoding="rgb8")
            right = self._bridge.imgmsg_to_cv2(message.image2, desired_encoding="rgb8")
            if left.size == 0 or right.size == 0:
                raise ValueError("empty synchronized image")
            if left.shape[:2] != (self._height, self._width):
                left = cv2.resize(left, (self._width, self._height), interpolation=cv2.INTER_AREA)
            if right.shape[:2] != (self._height, self._width):
                right = cv2.resize(right, (self._width, self._height), interpolation=cv2.INTER_AREA)
            expected = (self._height, self._width, 3)
            if left.shape != expected or right.shape != expected:
                raise ValueError(
                    f"invalid RGB image shapes: {left.shape}, {right.shape}; expected {expected}"
                )
            with self._lock:
                self._images = _TimedImages(
                    stamp_ns,
                    np.ascontiguousarray(left).copy(),
                    np.ascontiguousarray(right).copy(),
                )
        except Exception as error:
            now_ns = self._node.get_clock().now().nanoseconds
            if now_ns - self._last_image_error_ns >= 1_000_000_000:
                self._last_image_error_ns = now_ns
                self._node.get_logger().error(f"Image conversion failed: {error}")

    def _state_callback(self, message: JointState) -> None:
        if len(message.position) < DOF:
            return
        value = np.asarray(message.position[:DOF], dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "q_robot")
        with self._lock:
            self._state = _TimedValue(stamp_ns, value.copy())

    def _pose_callback(self, message: PoseStamped) -> None:
        p, q = message.pose.position, message.pose.orientation
        value = np.asarray([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float32)
        if not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "EE pose")
        with self._lock:
            self._pose = _TimedValue(stamp_ns, value.copy())

    def _twist_callback(self, message: TwistStamped) -> None:
        linear, angular = message.twist.linear, message.twist.angular
        value = np.asarray(
            [linear.x, linear.y, linear.z, angular.x, angular.y, angular.z],
            dtype=np.float32,
        )
        if not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "EE twist")
        with self._lock:
            self._twist = _TimedValue(stamp_ns, value.copy())

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) != DOF:
            return
        value = np.asarray(message.data, dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        with self._lock:
            self._wrench = _TimedValue(self._node.get_clock().now().nanoseconds, value.copy())

    def _required_value(
        self,
        sample: _TimedValue | None,
        required: bool,
        now_ns: int,
        name: str,
    ) -> tuple[np.ndarray | None, float | None]:
        if not required:
            return None, None
        if sample is None:
            raise RuntimeError(f"{name} unavailable")
        age = self._age_sec(now_ns, sample.stamp_ns, name)
        if age > self._maximum_state_age_sec:
            raise RuntimeError(f"{name} stale: {age:.4f} s")
        return sample.value.copy(), age

    def snapshot(self) -> ObservationSnapshot:
        now_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            images = self._images
            state = self._state
            pose = self._pose
            twist = self._twist
            wrench = self._wrench
            if images is None:
                image_stamp_ns = 0
                left = right = None
            else:
                image_stamp_ns = images.stamp_ns
                left = images.left_rgb.copy()
                right = images.right_rgb.copy()
            state_copy = None if state is None else state.value.copy()
            state_stamp_ns = 0 if state is None else state.stamp_ns

        if left is None or right is None:
            raise RuntimeError("camera pair unavailable")
        if state_copy is None:
            raise RuntimeError("robot state unavailable")
        image_age = self._age_sec(now_ns, image_stamp_ns, "camera pair")
        state_age = self._age_sec(now_ns, state_stamp_ns, "robot state")
        if image_age > self._maximum_image_age_sec:
            raise RuntimeError(f"camera pair stale: {image_age:.4f} s")
        if state_age > self._maximum_state_age_sec:
            raise RuntimeError(f"robot state stale: {state_age:.4f} s")

        pose_value, pose_age = self._required_value(pose, self._use_ee_pose, now_ns, "EE pose")
        twist_value, twist_age = self._required_value(twist, self._use_ee_twist, now_ns, "EE twist")
        wrench_value, wrench_age = self._required_value(wrench, self._use_ft, now_ns, "wrench")
        ages = [state_age]
        ages.extend(age for age in (pose_age, twist_age, wrench_age) if age is not None)
        return ObservationSnapshot(
            stamp_ns=max(image_stamp_ns, state_stamp_ns),
            state=state_copy,
            left_rgb=left,
            right_rgb=right,
            ee_pose=pose_value,
            ee_twist=twist_value,
            force_torque=wrench_value,
            image_age_sec=image_age,
            state_age_sec=max(ages),
        )

```

### `act_pkg/act_pkg/inference_node.py`
```python
from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String
from rclpy.parameter import Parameter

from .observation_buffer import ObservationBuffer
from .policy_adapter import ACTPolicyAdapter


DOF = 6
DEFAULT_IMAGE_SIZE = (512, 512)


class ACTInferenceNode(Node):
    """Publish validated raw ACT predictions without commanding the robot.

    This node publishes only ``/learned_qdot_raw`` and uncertainty estimates.
    The separate command-filter node remains responsible for arming, watchdogs,
    filtering, acceleration limiting, and publishing ``/robot_qdot_cmd``.
    """

    def __init__(self) -> None:
        super().__init__("act_inference_node")

        self.checkpoint_paths = self._declare_checkpoint_paths()
        self.device = str(self.declare_parameter("device", "cuda").value)
        self.inference_rate_hz = float(
            self.declare_parameter("inference_rate_hz", 20.0).value
        )
        self.image_size = self._declare_image_size()
        self.maximum_inference_age_sec = float(
            self.declare_parameter("maximum_inference_age_sec", 0.10).value
        )
        maximum_image_age_sec = float(
            self.declare_parameter("maximum_image_age_sec", 0.10).value
        )
        maximum_state_age_sec = float(
            self.declare_parameter("maximum_state_age_sec", 0.05).value
        )
        self.physically_disabled = bool(
            self.declare_parameter("physically_disabled", True).value
        )
        use_ee_pose = bool(self.declare_parameter("use_ee_pose", False).value)
        use_ee_twist = bool(self.declare_parameter("use_ee_twist", False).value)
        use_ft = bool(self.declare_parameter("use_ft", False).value)

        self._validate_configuration(
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
        )

        self.adapter = ACTPolicyAdapter(
            [str(path) for path in self.checkpoint_paths], self.device
        )
        self.buffer = ObservationBuffer(
            self,
            image_size=self.image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            use_ee_pose=use_ee_pose,
            use_ee_twist=use_ee_twist,
            use_ft=use_ft,
        )

        self.raw_publisher = self.create_publisher(
            Float64MultiArray, "/learned_qdot_raw", 10
        )
        self.uncertainty_publisher = self.create_publisher(
            Float64MultiArray, "/learning_uncertainty", 10
        )
        self.status_publisher = self.create_publisher(
            String, "/learning_controller/status", 10
        )

        self.last_snapshot_stamp_ns: int | None = None
        self.timer = self.create_timer(
            1.0 / self.inference_rate_hz, self._infer
        )

        initial_state = (
            "READY_PHYSICALLY_DISABLED"
            if self.physically_disabled
            else "READY_RAW_OUTPUT_ONLY"
        )
        self._publish_status(initial_state)
        self.get_logger().warning(
            "ACT inference publishes /learned_qdot_raw only. "
            "It never publishes /robot_qdot_cmd."
        )
        self.get_logger().info(
            f"Loaded {len(self.checkpoint_paths)} checkpoint(s) on "
            f"device '{self.device}' at {self.inference_rate_hz:.2f} Hz."
        )

    def _declare_checkpoint_paths(self) -> tuple[Path, ...]:
        descriptor = ParameterDescriptor(
            type=ParameterType.PARAMETER_STRING_ARRAY,
            description="Ordered list of ACT checkpoint directories.",
        )

        parameter = self.declare_parameter(
            "checkpoints",
            Parameter.Type.STRING_ARRAY,
            descriptor=descriptor,
        )

        raw_checkpoints = list(parameter.value)

        if not raw_checkpoints:
            raise ValueError(
                "Parameter 'checkpoints' must contain at least one "
                "checkpoint directory."
            )

        checkpoint_paths: list[Path] = []
        missing_paths: list[str] = []

        for raw_path in raw_checkpoints:
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError(
                    "Every entry in parameter 'checkpoints' must be "
                    "a non-empty string."
                )

            checkpoint_path = Path(raw_path).expanduser().resolve()
            checkpoint_paths.append(checkpoint_path)

            if not checkpoint_path.is_dir():
                missing_paths.append(str(checkpoint_path))

        if missing_paths:
            raise FileNotFoundError(
                "The following checkpoint directories do not exist: "
                + ", ".join(missing_paths)
            )

        return tuple(checkpoint_paths)

    def _declare_image_size(self) -> tuple[int, int]:
        parameter = self.declare_parameter(
            "image_size",
            [512, 512],
            descriptor=ParameterDescriptor(
                description="Inference image size as [width, height].",
            ),
        )

        values = list(parameter.value)

        if len(values) != 2:
            raise ValueError(
                "Parameter 'image_size' must contain exactly "
                "two integers: [width, height]."
            )

        width, height = int(values[0]), int(values[1])

        if width <= 0 or height <= 0:
            raise ValueError(
                "Both values in parameter 'image_size' must be positive."
            )

        return width, height

    def _validate_configuration(
        self,
        *,
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
    ) -> None:
        finite_positive = {
            "inference_rate_hz": self.inference_rate_hz,
            "maximum_inference_age_sec": self.maximum_inference_age_sec,
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }
        for name, value in finite_positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"Parameter '{name}' must be finite and positive.")

        if not self.device.strip():
            raise ValueError("Parameter 'device' must not be empty.")

    def _publish_status(self, state: str, **fields: Any) -> None:
        message = String()
        message.data = json.dumps(
            {"state": state, **fields}, sort_keys=True, allow_nan=False
        )
        self.status_publisher.publish(message)

    @staticmethod
    def _validated_vector(value: Any, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (DOF,):
            raise RuntimeError(
                f"{name} must have shape ({DOF},), received {vector.shape}"
            )
        if not np.all(np.isfinite(vector)):
            raise RuntimeError(f"{name} contains non-finite values")
        return vector

    def _infer(self) -> None:
        try:
            observation = self.buffer.snapshot()
            if observation.stamp_ns == self.last_snapshot_stamp_ns:
                return

            started = time.perf_counter()
            action, uncertainty = self.adapter.predict(observation)
            latency_sec = time.perf_counter() - started

            if (
                not np.isfinite(latency_sec)
                or latency_sec > self.maximum_inference_age_sec
            ):
                raise RuntimeError(
                    f"inference latency {latency_sec:.4f} s exceeds "
                    f"limit {self.maximum_inference_age_sec:.4f} s"
                )

            action_vector = self._validated_vector(action, "action")
            uncertainty_vector = self._validated_vector(
                uncertainty, "uncertainty"
            )

            raw_message = Float64MultiArray()
            raw_message.data = action_vector.tolist()
            uncertainty_message = Float64MultiArray()
            uncertainty_message.data = uncertainty_vector.tolist()

            self.raw_publisher.publish(raw_message)
            self.uncertainty_publisher.publish(uncertainty_message)
            self.last_snapshot_stamp_ns = observation.stamp_ns

            state = (
                "INFERENCE_OK_DISABLED"
                if self.physically_disabled
                else "INFERENCE_OK_RAW_ONLY"
            )
            self._publish_status(
                state,
                latency_ms=latency_sec * 1000.0,
                image_age_ms=float(observation.image_age_sec) * 1000.0,
                state_age_ms=float(observation.state_age_sec) * 1000.0,
            )
        except Exception as error:  # Keep the timer alive after transient failures.
            reason = str(error)
            self._publish_status("INFERENCE_BLOCKED", reason=reason)
            self.get_logger().warning(f"Inference blocked: {reason}")


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: ACTInferenceNode | None = None
    try:
        node = ACTInferenceNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

```

### `act_pkg/act_pkg/policy_adapter.py`
```python
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .observation_buffer import ObservationSnapshot

DOF = 6


class ACTPolicyAdapter:
    """LeRobot ACT inference adapter for a single policy or seed ensemble."""

    def __init__(self, checkpoints: Iterable[str | Path], device: str = "cuda") -> None:
        from lerobot.policies.act.modeling_act import ACTPolicy

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.policies = []
        for value in checkpoints:
            checkpoint = self._resolve_checkpoint(Path(value))
            policy = ACTPolicy.from_pretrained(checkpoint)
            policy.eval().to(self.device)
            policy.reset()
            self.policies.append(policy)
        if not self.policies:
            raise ValueError("At least one ACT checkpoint is required")

    @staticmethod
    def _resolve_checkpoint(path: Path) -> Path:
        path = path.expanduser().resolve()
        candidates = (path, path / "pretrained_model")
        names = ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")
        for candidate in candidates:
            if candidate.is_dir() and any((candidate / name).is_file() for name in names):
                return candidate
        raise FileNotFoundError(f"No ACT weights under {path}")

    def reset(self) -> None:
        for policy in self.policies:
            policy.reset()

    def _image_tensor(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(
            self.device, dtype=torch.float32
        )
        return tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0)

    def _batch(self, observation: ObservationSnapshot) -> dict[str, torch.Tensor]:
        batch = {
            "observation.state": torch.as_tensor(
                observation.state, dtype=torch.float32, device=self.device
            ).unsqueeze(0),
            "observation.images.left": self._image_tensor(observation.left_rgb),
            "observation.images.right": self._image_tensor(observation.right_rgb),
        }
        if observation.ee_pose is not None:
            batch["observation.ee_pose"] = torch.as_tensor(
                observation.ee_pose, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        if observation.ee_twist is not None:
            batch["observation.ee_twist"] = torch.as_tensor(
                observation.ee_twist, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        if observation.force_torque is not None:
            batch["observation.ft"] = torch.as_tensor(
                observation.force_torque, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        return batch

    @torch.inference_mode()
    def predict(self, observation: ObservationSnapshot) -> tuple[np.ndarray, np.ndarray]:
        batch = self._batch(observation)
        predictions = []
        for policy in self.policies:
            action = policy.select_action(batch)
            action = action.detach().float().cpu().numpy().reshape(-1)
            if action.shape != (DOF,) or not np.all(np.isfinite(action)):
                raise RuntimeError(f"Invalid ACT action: shape={action.shape}")
            predictions.append(action)
        stacked = np.stack(predictions)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros(DOF)
        return mean.astype(np.float64), std.astype(np.float64)

```



## FILE STRUCTURE
```text
~/imitation_ws/
├── src/
│   ├── act_pkg/
│   │   ├── act_pkg/
│   │   │   ├── __init__.py
│   │   │   ├── common.py
│   │   │   ├── splits.py
│   │   │   ├── runner.py
│   │   │   ├── dataset_converter.py
│   │   │   ├── train_act.py
│   │   │   ├── evaluate_act.py
│   │   │   ├── inference_node.py
│   │   │   ├── filter_node.py
│   │   │   ├── observation_buffer.py
│   │   │   └── policy_adapter.py
│   │   │   └── bgs.py
│   │   │   └── optflow.py
│   │   │   └── test_img_process.py
│   │   ├── config/
│   │   │   ├── dataset.yaml
│   │   │   ├── train_act.yaml
│   │   │   └── evaluate_act.yaml
│   │   │   └── deploy_act.yaml
│   │   ├── resource/
│   │   │   └── act_pkg
│   │   ├── package.xml
│   │   ├── setup.cfg
│   │   └── setup.py
│   │   └── pyproject.toml
```