"""Training-only photometric/geometric raw augmentation. NO temporal manipulation.

All timestamps, CSV rows, robot states, expert actions, F/T measurements,
and image-to-row associations are preserved exactly. Legacy temporal_skip
configuration is rejected, even when disabled, to prevent accidental reuse.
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
    if 'temporal_skip' in cfg:
        raise ValueError('dataset.augment.temporal_skip is unsupported. Remove the entire section; only brightness and rotation are allowed.')
    if 'copies_per_episode' in cfg or 'episode_fraction' in cfg:
        raise ValueError('Use augmentation_factor (float), not copies_per_episode or episode_fraction')
    factor = float(cfg.get('augmentation_factor', 2.0))
    if not math.isfinite(factor) or not 1.0 <= factor <= 10.0:
        raise ValueError('augmentation_factor must be a finite float in [1.0,10.0]')
    brightness, rotation = cfg.get('brightness', {}), cfg.get('rotation', {})
    if not isinstance(brightness, dict) or not isinstance(rotation, dict):
        raise ValueError('brightness and rotation must be mappings')
    low, high = float(brightness.get('min_factor', 0.8)), float(brightness.get('max_factor', 1.2))
    angle = float(rotation.get('max_degrees', 2.0))
    if not all(map(math.isfinite, (low, high, angle))) or not 0 < low <= high <= 3:
        raise ValueError('Invalid brightness factors')
    if not 0 <= angle <= 15:
        raise ValueError('rotation.max_degrees must be in [0,15]')
    start = int(cfg.get('index_start', 100000))
    if start < 1:
        raise ValueError('index_start must be positive')
    if not brightness.get('enabled', True) and not rotation.get('enabled', False):
        raise ValueError('Enable brightness and/or rotation for augmentation')
    return dict(factor=factor, brightness=brightness, rotation=rotation,
                low=low, high=high, angle=angle, index_start=start,
                seed=int(cfg.get('seed', 42)))


def _csv(path: Path):
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if not fields or len(rows) < 3:
        raise ValueError(f'Invalid CSV: {path}')
    for key in ('image1_path', 'image2_path', 'frame_index', 'time', 'stamp_ns'):
        if key not in fields:
            raise ValueError(f'Missing {key} in {path}')
    return fields, rows


def _safe_image(root: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValueError(f'Unsafe image path: {relative}')
    result = (root / rel).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise FileNotFoundError(result)
    return result


def _copy_episode(source: Path, target: Path, cfg: dict[str, Any], seed: int,
                  *, overwrite: bool, source_number: int, copy_number: int):
    if target.exists():
        if not overwrite:
            raise FileExistsError(target)
        if target.is_symlink() or not (target / 'augmentation.json').is_file():
            raise ValueError(f'Refusing to overwrite non-augmented episode: {target}')
        shutil.rmtree(target)
    fields, rows = _csv(source / 'data.csv')
    rng = random.Random(seed)
    brightness = rng.uniform(cfg['low'], cfg['high']) if cfg['brightness'].get('enabled', True) else 1.0
    angle = rng.uniform(-cfg['angle'], cfg['angle']) if cfg['rotation'].get('enabled', False) else 0.0
    target.mkdir(parents=True)
    try:
        for entry in source.iterdir():
            if entry.name in ('images', 'data.csv', 'dashboard.mp4', 'metadata.json'):
                continue
            if entry.is_file():
                shutil.copy2(entry, target / entry.name)
        for row in rows:
            for column in ('image1_path', 'image2_path'):
                original = _safe_image(source, row[column])
                dest = target / row[column]
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with Image.open(original) as image:
                        result = ImageEnhance.Brightness(image.convert('RGB')).enhance(brightness)
                        if angle:
                            result = result.rotate(angle, resample=Image.Resampling.BICUBIC,
                                                   expand=False, fillcolor=(0, 0, 0))
                        result.save(dest)
                except (OSError, UnidentifiedImageError) as exc:
                    raise ValueError(f'Cannot transform {original}') from exc
        # Preserve CSV bytes, including frame indices, timestamps and action/F-T columns.
        shutil.copy2(source / 'data.csv', target / 'data.csv')
        if (source / 'metadata.json').is_file():
            shutil.copy2(source / 'metadata.json', target / 'metadata.json')
        meta = {'augmentation_schema': 2, 'augmentation_type': 'image_only',
                'source_episode': source.name, 'source_number': source_number,
                'copy_number': copy_number, 'frames': len(rows),
                'brightness_factor': brightness, 'rotation_degrees': angle,
                'seed': seed, 'temporal_modification': False,
                'time_state_action_alignment': 'unchanged'}
        (target / 'augmentation.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        return meta
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


def materialize_training_augmentations(dataset_cfg: dict[str, Any]) -> list[int]:
    augment = dataset_cfg.get('augment', {})
    if not augment.get('enabled', False):
        return []
    cfg = _check(augment)
    raw_root = Path(dataset_cfg['raw_root']).expanduser().resolve()
    splits = dataset_cfg['splits']
    if 'train' not in splits or 'validation' not in splits:
        raise ValueError('Train and validation splits required')
    originals = select_episode_directories(raw_root, dataset_cfg.get('episode_glob', 'episode_*'),
                                           splits['train']['ranges'])
    validation = expand_ranges(splits['validation']['ranges'])
    numbers = [int(EPISODE.fullmatch(p.name).group(1)) for p in originals]
    if set(numbers) & validation:
        raise ValueError('Train/validation leakage')
    # Round half up to the nearest augmented episode, then choose source
    # episodes deterministically. For 7 originals and factor 1.5: 4 copies.
    requested = int(math.floor(len(originals) * (cfg['factor'] - 1.0) + 0.5))
    full, remainder = divmod(requested, len(originals))
    schedule = [(source, number, copy)
                for source, number in zip(originals, numbers, strict=True)
                for copy in range(1, full + 1)]
    if remainder:
        selected = set(random.Random(cfg['seed']).sample(numbers, remainder))
        schedule.extend((source, number, full + 1)
                        for source, number in zip(originals, numbers, strict=True)
                        if number in selected)
    ids = list(range(cfg['index_start'], cfg['index_start'] + len(schedule)))
    if set(ids) & (set(numbers) | validation):
        raise ValueError('Augmentation indices overlap original splits')
    for idx in ids:
        dest = raw_root / f'episode_{idx:06d}'
        if dest.exists() and (dest.is_symlink() or not (dest / 'augmentation.json').is_file()):
            raise ValueError(f'Refusing to overwrite original episode: {dest}')
        if dest.exists() and not augment.get('overwrite', False):
            raise FileExistsError(dest)
    report = []
    for idx, (source, number, copy) in zip(ids, schedule, strict=True):
        meta = _copy_episode(source, raw_root / f'episode_{idx:06d}', cfg,
                             cfg['seed'] + number * 10007 + copy * 101,
                             overwrite=bool(augment.get('overwrite', False)),
                             source_number=number, copy_number=copy)
        report.append({'augmented_episode': f'episode_{idx:06d}', **meta})
    (raw_root / 'augmentation_manifest.json').write_text(json.dumps({
        'augmentation_schema': 2, 'augmentation_type': 'image_only',
        'augmentation_factor_requested': cfg['factor'],
        'augmentation_factor_actual': (len(originals) + len(ids)) / len(originals),
        'original_episode_count': len(originals),
        'augmented_episode_count': len(ids),
        'training_source_episodes': [p.name for p in originals],
        'augmented_episode_indices': ids,
        'validation_episode_indices': sorted(validation),
        'episodes': report}, indent=2), encoding='utf-8')
    return ids
