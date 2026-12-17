"""UR5e ACT dataset converter with train-only augmentation and optional DIS flow."""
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

from .augmentation import materialize_training_augmentations
from .common import JOINT_NAMES, finite_difference, load_yaml, lowpass_zero_phase, write_json
from .optflow import DISProcessor, flow_feature_names, resolve_image_processing
from .splits import select_episode_directories, validate_disjoint_splits

DOF = 6
DEFAULT_IMAGE_SIZE = (512, 512)
DEFAULT_TASK = 'bat the ball'
BASE_REQUIRED_COLUMNS = {'time', 'frame_index', 'stamp_ns', 'camera_source',
                         'image1_path', 'image2_path',
                         *(f'q_robot_{joint}' for joint in range(DOF))}
OPTIONAL_COLUMN_GROUPS = {
    'use_ee_pose': ('ee_x', 'ee_y', 'ee_z', 'ee_qx', 'ee_qy', 'ee_qz', 'ee_qw'),
    'use_ee_twist': ('ee_vx', 'ee_vy', 'ee_vz', 'ee_wx', 'ee_wy', 'ee_wz'),
    'use_ft': ('fx', 'fy', 'fz', 'tx', 'ty', 'tz'),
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
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def required_columns(dataset_config: dict[str, Any]) -> set[str]:
    columns = set(BASE_REQUIRED_COLUMNS)
    source = dataset_config.get('action_source', 'q_gello_velocity')
    if source not in ('q_gello_velocity', 'q_robot_velocity'):
        raise ValueError('dataset.action_source must be q_gello_velocity or q_robot_velocity')
    if source == 'q_gello_velocity':
        columns.update(f'q_gello_{joint}' for joint in range(DOF))
    for flag, group in OPTIONAL_COLUMN_GROUPS.items():
        if bool(dataset_config.get(flag, False)):
            columns.update(group)
    return columns


def finite_float(row: dict[str, str], key: str, episode: Path, row_index: int) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'Invalid {key} in {episode.name}, row {row_index}') from error
    if not np.isfinite(value):
        raise ValueError(f'Nonfinite {key} in {episode.name}, row {row_index}')
    return value


def read_episode(episode: Path, dataset_config: dict[str, Any]
                 ) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    csv_path = episode / 'data.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open('r', newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = set(reader.fieldnames or [])
    if len(rows) < 3:
        raise ValueError(f'Episode needs at least 3 frames: {episode}')
    missing = sorted(required_columns(dataset_config) - fields)
    if missing:
        raise ValueError(f'Missing columns in {csv_path}: {missing}')
    times = np.asarray([finite_float(row, 'time', episode, i) for i, row in enumerate(rows)],
                       dtype=np.float64)
    if abs(times[0]) > 1e-6 or np.any(np.diff(times) <= 0):
        raise ValueError(f'Invalid elapsed times: {episode}')
    states = np.empty((len(rows), DOF), dtype=np.float64)
    previous_stamp = None
    for i, row in enumerate(rows):
        try:
            frame_index = int(row['frame_index'])
            stamp = int(row['stamp_ns'])
        except (TypeError, ValueError) as error:
            raise ValueError(f'Invalid frame_index or stamp_ns in {episode}, row {i}') from error
        if frame_index != i or (previous_stamp is not None and stamp <= previous_stamp):
            raise ValueError(f'Noncontiguous frame or timestamp in {episode}, row {i}')
        previous_stamp = stamp
        for key in ('image1_path', 'image2_path'):
            relative = Path(row[key])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Unsafe image path: {relative}')
            if not (episode / relative).is_file():
                raise FileNotFoundError(episode / relative)
        for j in range(DOF):
            states[i, j] = finite_float(row, f'q_robot_{j}', episode, i)
    return rows, times, states


def build_features(height: int, width: int, use_pose: bool, use_twist: bool,
                   use_ft: bool, use_dis: bool = False) -> dict[str, Any]:
    image = {'dtype': 'image', 'shape': (height, width, 3),
             'names': ['height', 'width', 'channels']}
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (DOF,), 'names': {'axes': JOINT_NAMES}},
        'observation.images.left': dict(image),
        'observation.images.right': dict(image),
        'action': {'dtype': 'float32', 'shape': (DOF,),
                   'names': {'axes': [f'{name}_velocity' for name in JOINT_NAMES]}},
    }
    if use_pose:
        features['observation.ee_pose'] = {'dtype': 'float32', 'shape': (7,),
            'names': {'axes': list(OPTIONAL_COLUMN_GROUPS['use_ee_pose'])}}
    if use_twist:
        features['observation.ee_twist'] = {'dtype': 'float32', 'shape': (DOF,),
            'names': {'axes': ['vx', 'vy', 'vz', 'wx', 'wy', 'wz']}}
    if use_ft:
        features['observation.ft'] = {'dtype': 'float32', 'shape': (DOF,),
            'names': {'axes': ['fx', 'fy', 'fz', 'tx', 'ty', 'tz']}}
    if use_dis:
        for name in flow_feature_names():
            features[name] = dict(image)
    return features


def create_lerobot_dataset(repo_id: str, root: Path, fps: int,
                           features: dict[str, Any], use_videos: bool):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    candidates = {'repo_id': repo_id, 'root': root, 'fps': fps,
                  'robot_type': 'ur5e', 'features': features, 'use_videos': use_videos}
    signature = inspect.signature(LeRobotDataset.create)
    supported = {key: value for key, value in candidates.items() if key in signature.parameters}
    missing = {'repo_id', 'fps', 'features'} - supported.keys()
    if missing:
        raise RuntimeError(f'Unsupported LeRobotDataset.create API: {sorted(missing)}')
    return LeRobotDataset.create(**supported)


def save_episode_compatibly(dataset) -> None:
    signature = inspect.signature(dataset.save_episode)
    kwargs = {'parallel_encoding': True} if 'parallel_encoding' in signature.parameters else {}
    dataset.save_episode(**kwargs)


def clear_episode_buffer_compatibly(dataset) -> None:
    method = getattr(dataset, 'clear_episode_buffer', None)
    if method is not None:
        kwargs = {'delete_images': True} if 'delete_images' in inspect.signature(method).parameters else {}
        method(**kwargs)


def finalize_dataset_compatibly(dataset) -> None:
    method = getattr(dataset, 'finalize', None)
    if callable(method):
        method()


def prepare_episode(episode: Path, dataset_config: dict[str, Any],
                    limits: np.ndarray) -> PreparedEpisode:
    rows, times, states = read_episode(episode, dataset_config)
    intervals = np.diff(times)
    measured_fps = float(1.0 / np.median(intervals))
    source = dataset_config.get('action_source', 'q_gello_velocity')
    if source == 'q_gello_velocity':
        positions = np.asarray([[finite_float(row, f'q_gello_{j}', episode, i)
                                 for j in range(DOF)] for i, row in enumerate(rows)], dtype=np.float64)
    elif source == 'q_robot_velocity':
        positions = states
    else:
        raise ValueError(f'Unsupported action source: {source}')
    raw_actions = finite_difference(positions, times)
    filtered = lowpass_zero_phase(raw_actions, float(dataset_config['action_lowpass_hz']), measured_fps)
    actions = np.clip(filtered, -limits, limits)
    report = {'name': episode.name, 'observation_source': 'q_robot',
              'action_source': source, 'action_units': 'rad/s',
              'action_label_semantics': 'derivative of synchronized leader/robot positions',
              'frames': len(rows), 'measured_fps': measured_fps,
              'maximum_gap_sec': float(np.max(intervals)),
              'mean_period_sec': float(np.mean(intervals)),
              'csv_sha256': file_sha256(episode / 'data.csv'),
              'clipped_fraction': float(np.mean(np.abs(filtered) > limits)),
              'clipped_fraction_per_joint': np.mean(np.abs(filtered) > limits, axis=0).tolist(),
              'raw_action_abs_max': np.max(np.abs(raw_actions), axis=0).tolist(),
              'filtered_action_abs_max': np.max(np.abs(filtered), axis=0).tolist()}
    return PreparedEpisode(episode, rows, times, states, actions, report)


def load_resized_rgb(path: Path, width: int, height: int) -> np.ndarray:
    try:
        with Image.open(path) as image:
            image.load()
            resized = image.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
            return np.asarray(resized, dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f'Could not decode image: {path}') from error


def vector(row: dict[str, str], keys: Iterable[str]) -> np.ndarray:
    keys = tuple(keys)
    values = np.asarray([float(row[key]) for key in keys], dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError(f'Nonfinite optional observations: {keys}')
    return values


def add_episode(dataset, prepared: PreparedEpisode, dataset_config: dict[str, Any],
                width: int, height: int) -> None:
    task = str(dataset_config.get('task', DEFAULT_TASK))
    method, dis_config = resolve_image_processing(dataset_config)
    processors = [DISProcessor(dis_config), DISProcessor(dis_config)] if method == 'dis' else []
    histories = [deque(maxlen=dis_config.baseline_frames + 1) for _ in range(2)] if method == 'dis' else []
    try:
        for row, state, action in zip(prepared.rows, prepared.states, prepared.actions, strict=True):
            frame = {'observation.state': state.astype(np.float32),
                     'observation.images.left': load_resized_rgb(prepared.path / row['image1_path'], width, height),
                     'observation.images.right': load_resized_rgb(prepared.path / row['image2_path'], width, height),
                     'action': action.astype(np.float32), 'task': task}
            if method == 'dis':
                for camera, (key, flow_key) in enumerate(zip(
                    ('observation.images.left', 'observation.images.right'), flow_feature_names(), strict=True)):
                    rgb = frame[key]
                    histories[camera].append(rgb)
                    baseline_index = max(0, len(histories[camera]) - 1 - dis_config.baseline_frames)
                    frame[flow_key] = processors[camera].process(histories[camera][baseline_index], rgb)
            for flag, feature in (('use_ee_pose', 'observation.ee_pose'),
                                  ('use_ee_twist', 'observation.ee_twist'),
                                  ('use_ft', 'observation.ft')):
                if dataset_config.get(flag, False):
                    frame[feature] = vector(row, OPTIONAL_COLUMN_GROUPS[flag])
            dataset.add_frame(frame)
        save_episode_compatibly(dataset)
    except Exception:
        clear_episode_buffer_compatibly(dataset)
        raise


def convert_split(split_name: str, split_config: dict[str, Any],
                  dataset_config: dict[str, Any]) -> dict[str, Any]:
    raw_root = Path(dataset_config['raw_root']).expanduser().resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    episodes = select_episode_directories(raw_root, dataset_config.get('episode_glob', 'episode_*'),
                                          split_config['ranges'])
    output_root = Path(split_config['output_root']).expanduser().resolve()
    overwrite = bool(dataset_config.get('overwrite', False))
    image_size = dataset_config.get('image_size', list(DEFAULT_IMAGE_SIZE))
    if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
        raise ValueError('dataset.image_size must be [height, width]')
    height, width = map(int, image_size)
    if height <= 0 or width <= 0:
        raise ValueError('Image dimensions must be positive')
    fps = int(dataset_config['fps'])
    if fps < 1:
        raise ValueError('dataset.fps must be positive')
    limits = np.asarray(dataset_config['action_abs_limits'], dtype=np.float64)
    if limits.shape != (DOF,) or np.any(~np.isfinite(limits)) or np.any(limits <= 0):
        raise ValueError('action_abs_limits must contain six finite positive values')
    method, _ = resolve_image_processing(dataset_config)
    prepared = [prepare_episode(episode, dataset_config, limits) for episode in episodes]
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f'{output_root} exists; set dataset.overwrite=true')
        if output_root.is_symlink():
            raise ValueError(f'Refusing symlinked output: {output_root}')
        shutil.rmtree(output_root)
    dataset = create_lerobot_dataset(split_config['repo_id'], output_root, fps,
        build_features(height, width, bool(dataset_config.get('use_ee_pose', False)),
                       bool(dataset_config.get('use_ee_twist', False)),
                       bool(dataset_config.get('use_ft', False)), use_dis=method == 'dis'),
        bool(dataset_config.get('use_videos', True)))
    try:
        for episode in prepared:
            print(f'[{split_name}] adding {episode.path.name} ({len(episode.rows)} frames)', flush=True)
            add_episode(dataset, episode, dataset_config, width, height)
    finally:
        finalize_dataset_compatibly(dataset)
    report = {'split': split_name, 'repo_id': split_config['repo_id'],
              'output_root': str(output_root), 'episode_ranges': split_config['ranges'],
              'source_action': dataset_config.get('action_source', 'q_gello_velocity'),
              'observation_source': 'q_robot', 'action_units': 'rad/s',
              'action_lowpass_hz': float(dataset_config['action_lowpass_hz']),
              'action_abs_limits': limits.tolist(), 'image_size': [height, width],
              'use_videos': bool(dataset_config.get('use_videos', True)),
              'image_processing': dataset_config.get('image_processing', {'method': 'none'}),
              'episodes': [episode.report for episode in prepared]}
    write_json(output_root / 'conversion_report.json', report)
    return report


def convert(config_path: str, requested_split: str = 'all') -> None:
    configuration = load_yaml(config_path)
    dataset_config = configuration.get('dataset')
    if not isinstance(dataset_config, dict):
        raise ValueError('Configuration must contain dataset mapping')
    splits = dataset_config.get('splits')
    if not isinstance(splits, dict) or not splits:
        raise ValueError('dataset.splits must define train and validation')
    validate_disjoint_splits(splits)
    selected = list(splits) if requested_split == 'all' else [requested_split]
    unknown = [name for name in selected if name not in splits]
    if unknown:
        raise KeyError(f'Unknown split(s): {unknown}; available: {sorted(splits)}')

    # Restore original train-only augmentation behavior. The YAML is unchanged;
    # augmented indices are appended to the in-memory train split only.
    if 'train' in selected:
        new_indices = materialize_training_augmentations(dataset_config)
        if new_indices:
            indices = sorted(set(map(int, new_indices)))
            # Avoid treating non-contiguous indices as a contiguous range.
            start = previous = indices[0]
            ranges = []
            for index in indices[1:]:
                if index != previous + 1:
                    ranges.append([start, previous])
                    start = index
                previous = index
            ranges.append([start, previous])
            splits['train']['ranges'].extend(ranges)
            validate_disjoint_splits(splits)
            print(f'[augmentation] Added {len(indices)} train-only episodes', flush=True)

    reports = {name: convert_split(name, splits[name], dataset_config) for name in selected}
    summary_path = Path(dataset_config['output_root']).expanduser().resolve().parent / 'conversion_summary.json'
    write_json(summary_path, reports)
    print(f"Converted split(s): {', '.join(selected)}")
    print(f'Summary: {summary_path}')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Convert augmented UR5e train/validation episodes to LeRobot')
    parser.add_argument('--config', required=True)
    parser.add_argument('--split', default='all')
    args = parser.parse_args(argv)
    convert(args.config, args.split)


if __name__ == '__main__':
    main()
