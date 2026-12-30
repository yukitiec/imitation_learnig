"""Training-only photometric/geometric raw augmentation (no temporal manipulation).

Design invariants:
  * All timestamps, CSV rows, robot states (q_robot), expert actions, F/T
    measurements, and image-to-row associations are preserved byte-for-byte.
  * Brightness and rotation parameters are sampled ONCE per augmented episode
    and applied identically to every frame in that episode so frame-to-frame
    temporal consistency—and therefore DIS optical flow—remains uncorrupted.
  * Legacy ``temporal_skip`` configuration is explicitly rejected, even when
    disabled, to prevent accidental temporal distortion.
"""
from __future__ import annotations

import csv
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, UnidentifiedImageError

from .splits import episode_number, expand_ranges, select_episode_directories

REQUIRED_CSV_COLUMNS: tuple[str, ...] = (
    "image1_path",
    "image2_path",
    "frame_index",
    "time",
    "stamp_ns",
)
IMAGE_COLUMNS: tuple[str, str] = ("image1_path", "image2_path")

# Entries handled explicitly during episode copying:
#   * images        -> regenerated via brightness/rotation transforms
#   * data.csv      -> copied verbatim after image transforms succeed
#   * metadata.json -> copied verbatim after image transforms succeed
#   * dashboard.mp4 -> omitted because the debug video would not match transformed RGBs
_SKIP_DIRECT_COPY_NAMES: frozenset[str] = frozenset(
    {"images", "data.csv", "dashboard.mp4", "metadata.json"}
)


@dataclass(frozen=True)
class _AugmentConfig:
    """Validated training-only image augmentation parameters."""

    factor: float
    brightness_enabled: bool
    brightness_min: float
    brightness_max: float
    rotation_enabled: bool
    rotation_max_degrees: float
    index_start: int
    seed: int
    overwrite: bool


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"dataset.augment.{name} must be an integer, got bool")
    return int(value)


def _validate_augment_config(cfg: dict[str, Any]) -> _AugmentConfig:
    """Validate ``dataset.augment`` settings and reject deprecated options."""
    if not isinstance(cfg, dict):
        raise ValueError("dataset.augment must be a mapping")
    if "temporal_skip" in cfg:
        raise ValueError(
            "dataset.augment.temporal_skip is unsupported. Remove the entire "
            "section; only brightness and rotation are allowed."
        )
    if "copies_per_episode" in cfg or "episode_fraction" in cfg:
        raise ValueError(
            "Use augmentation_factor (float), not copies_per_episode or episode_fraction"
        )

    factor = float(cfg.get("augmentation_factor", 2.0))
    if not math.isfinite(factor) or not 1.0 <= factor <= 10.0:
        raise ValueError(
            f"augmentation_factor must be a finite float in [1.0, 10.0], got {factor}"
        )

    brightness = cfg.get("brightness", {})
    rotation = cfg.get("rotation", {})
    if not isinstance(brightness, dict) or not isinstance(rotation, dict):
        raise ValueError("dataset.augment.brightness and rotation must be mappings")

    brightness_enabled = bool(brightness.get("enabled", True))
    rotation_enabled = bool(rotation.get("enabled", False))
    if not brightness_enabled and not rotation_enabled:
        raise ValueError("Enable brightness and/or rotation for augmentation")

    low = float(brightness.get("min_factor", 0.8))
    high = float(brightness.get("max_factor", 1.2))
    angle = float(rotation.get("max_degrees", 2.0))
    if not all(map(math.isfinite, (low, high, angle))) or not (0.0 < low <= high <= 3.0):
        raise ValueError(
            f"Invalid brightness factors: min_factor={low}, max_factor={high} "
            "(expected 0 < min_factor <= max_factor <= 3.0)"
        )
    if not 0.0 <= angle <= 15.0:
        raise ValueError(f"rotation.max_degrees must be in [0, 15], got {angle}")

    index_start = _require_int(cfg.get("index_start", 100000), "index_start")
    if index_start < 1:
        raise ValueError(f"index_start must be positive, got {index_start}")

    seed = _require_int(cfg.get("seed", 42), "seed")
    overwrite = bool(cfg.get("overwrite", False))

    return _AugmentConfig(
        factor=factor,
        brightness_enabled=brightness_enabled,
        brightness_min=low,
        brightness_max=high,
        rotation_enabled=rotation_enabled,
        rotation_max_degrees=angle,
        index_start=index_start,
        seed=seed,
        overwrite=overwrite,
    )


def _read_episode_csv(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read an episode CSV and verify required image/timing columns are present."""
    with csv_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    if not fields or len(rows) < 3:
        raise ValueError(f"Invalid or too-short CSV (< 3 frames): {csv_path}")

    missing = [key for key in REQUIRED_CSV_COLUMNS if key not in fields]
    if missing:
        raise ValueError(f"Missing required column(s) {missing} in {csv_path}")
    return fields, rows


def _resolve_safe_image(episode_root: Path, relative_path: str) -> Path:
    """Resolve an episode-relative image path, rejecting traversal outside ``episode_root``."""
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Unsafe image path: {relative_path!r}")

    resolved = (episode_root / rel).resolve()
    if not resolved.is_relative_to(episode_root.resolve()) or not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _ensure_safe_target(target: Path, overwrite: bool) -> None:
    """Verify ``target`` can be created without risking any original raw episode."""
    if not target.exists():
        return
    if target.is_symlink() or not (target / "augmentation.json").is_file():
        raise ValueError(f"Refusing to overwrite non-augmented episode: {target}")
    if not overwrite:
        raise FileExistsError(
            f"Augmented episode already exists (set dataset.augment.overwrite=true): {target}"
        )


def _transform_image(
    source_image: Path,
    dest_image: Path,
    brightness_factor: float,
    rotation_degrees: float,
) -> None:
    """Apply episode-constant brightness scaling and optional bicubic rotation."""
    dest_image.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(source_image) as image:
            transformed = ImageEnhance.Brightness(image.convert("RGB")).enhance(
                brightness_factor
            )
            if rotation_degrees != 0.0:
                transformed = transformed.rotate(
                    rotation_degrees,
                    resample=Image.Resampling.BICUBIC,
                    expand=False,
                    fillcolor=(0, 0, 0),
                )
            transformed.save(dest_image)
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"Cannot transform image {source_image}") from error


def _materialize_single_episode(
    source: Path,
    target: Path,
    cfg: _AugmentConfig,
    episode_seed: int,
    *,
    source_number: int,
    copy_number: int,
) -> dict[str, Any]:
    """Create one augmented copy of ``source`` at ``target`` and return its metadata."""
    _ensure_safe_target(target, overwrite=cfg.overwrite)
    if target.exists():
        shutil.rmtree(target)

    _, rows = _read_episode_csv(source / "data.csv")

    # Sample once per episode so both cameras and every frame share identical
    # photometric/geometric parameters (preserves DIS optical flow fidelity).
    rng = random.Random(episode_seed)
    brightness_factor = (
        rng.uniform(cfg.brightness_min, cfg.brightness_max)
        if cfg.brightness_enabled
        else 1.0
    )
    rotation_degrees = (
        rng.uniform(-cfg.rotation_max_degrees, cfg.rotation_max_degrees)
        if cfg.rotation_enabled
        else 0.0
    )

    target.mkdir(parents=True)
    try:
        for entry in source.iterdir():
            if entry.name in _SKIP_DIRECT_COPY_NAMES:
                continue
            if entry.is_file():
                shutil.copy2(entry, target / entry.name)

        for row in rows:
            for column in IMAGE_COLUMNS:
                original = _resolve_safe_image(source, row[column])
                _transform_image(
                    original,
                    target / row[column],
                    brightness_factor=brightness_factor,
                    rotation_degrees=rotation_degrees,
                )

        # Preserve CSV bytes verbatim so timestamps, states, actions, and F/T
        # measurements remain bit-for-bit identical to the source episode.
        shutil.copy2(source / "data.csv", target / "data.csv")
        if (source / "metadata.json").is_file():
            shutil.copy2(source / "metadata.json", target / "metadata.json")

        meta = {
            "augmentation_schema": 2,
            "augmentation_type": "image_only",
            "source_episode": source.name,
            "source_number": source_number,
            "copy_number": copy_number,
            "frames": len(rows),
            "brightness_factor": brightness_factor,
            "rotation_degrees": rotation_degrees,
            "seed": episode_seed,
            "temporal_modification": False,
            "time_state_action_alignment": "unchanged",
        }
        (target / "augmentation.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        return meta
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


def _build_augmentation_schedule(
    originals: list[Path],
    numbers: list[int],
    factor: float,
    seed: int,
) -> list[tuple[Path, int, int]]:
    """Deterministically plan ``(source_path, source_number, copy_number)`` entries.

    Rounds half-up to the nearest integer number of augmented episodes.
    For example, 7 original episodes with ``factor=1.5`` produces 4 copies.
    """
    requested_copies = int(math.floor(len(originals) * (factor - 1.0) + 0.5))
    full_passes, remainder = divmod(requested_copies, len(originals))

    schedule: list[tuple[Path, int, int]] = [
        (source, number, copy_idx)
        for source, number in zip(originals, numbers, strict=True)
        for copy_idx in range(1, full_passes + 1)
    ]

    if remainder > 0:
        selected_numbers = set(random.Random(seed).sample(numbers, remainder))
        schedule.extend(
            (source, number, full_passes + 1)
            for source, number in zip(originals, numbers, strict=True)
            if number in selected_numbers
        )
    return schedule


def materialize_training_augmentations(dataset_cfg: dict[str, Any]) -> list[int]:
    """Generate train-only augmented raw episodes and return their episode indices.

    Returns an empty list immediately when ``dataset.augment.enabled`` is false.
    """
    augment_section = dataset_cfg.get("augment", {})
    if not augment_section.get("enabled", False):
        return []

    cfg = _validate_augment_config(augment_section)
    raw_root = Path(dataset_cfg["raw_root"]).expanduser().resolve()
    splits = dataset_cfg["splits"]
    if "train" not in splits or "validation" not in splits:
        raise ValueError("Both 'train' and 'validation' splits are required")

    originals = select_episode_directories(
        raw_root,
        dataset_cfg.get("episode_glob", "episode_*"),
        splits["train"]["ranges"],
    )
    original_numbers = [episode_number(path) for path in originals]
    validation_indices = expand_ranges(splits["validation"]["ranges"])

    # Guard against overlap with validation or any other non-train split.
    non_train_indices: set[int] = set()
    for split_name, split_cfg in splits.items():
        if split_name != "train":
            non_train_indices.update(expand_ranges(split_cfg["ranges"]))

    if set(original_numbers) & non_train_indices:
        raise ValueError("Train/validation split leakage detected")

    schedule = _build_augmentation_schedule(
        originals, original_numbers, cfg.factor, cfg.seed
    )
    augmented_ids = list(range(cfg.index_start, cfg.index_start + len(schedule)))

    occupied_indices = set(original_numbers) | non_train_indices
    if set(augmented_ids) & occupied_indices:
        raise ValueError("Augmentation indices overlap existing dataset splits")

    # Pre-validate all target directories before mutating disk.
    for aug_idx in augmented_ids:
        _ensure_safe_target(
            raw_root / f"episode_{aug_idx:06d}", overwrite=cfg.overwrite
        )

    episode_reports: list[dict[str, Any]] = []
    for aug_idx, (source, source_num, copy_num) in zip(
        augmented_ids, schedule, strict=True
    ):
        # Preserve deterministic per-episode seed formula for reproducibility.
        episode_seed = cfg.seed + source_num * 10007 + copy_num * 101
        target_name = f"episode_{aug_idx:06d}"
        meta = _materialize_single_episode(
            source,
            raw_root / target_name,
            cfg,
            episode_seed,
            source_number=source_num,
            copy_number=copy_num,
        )
        episode_reports.append({"augmented_episode": target_name, **meta})

    manifest = {
        "augmentation_schema": 2,
        "augmentation_type": "image_only",
        "augmentation_factor_requested": cfg.factor,
        "augmentation_factor_actual": (len(originals) + len(augmented_ids))
        / len(originals),
        "original_episode_count": len(originals),
        "augmented_episode_count": len(augmented_ids),
        "training_source_episodes": [path.name for path in originals],
        "augmented_episode_indices": augmented_ids,
        "validation_episode_indices": sorted(validation_indices),
        "episodes": episode_reports,
    }
    (raw_root / "augmentation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return augmented_ids