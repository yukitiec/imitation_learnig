"""Single source of truth for episode splits and ACT-generated augmentation in Touch steps 7/8.

Guarantees that:
  1. Train and validation episode ranges are strictly disjoint.
  2. When ``include_augmented_training: true``, every augmented episode is verified
     against ``augmentation_manifest.json`` and its per-episode ``augmentation.json``
     lineage so validation episodes can never leak into training.
  3. LeRobot episode ordering matches ``conversion_report.json`` before attaching
     future wrench sequences in Force Dreaming (Step 8).
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

PATTERN = re.compile(r"^episode_(\d+)$")
VALID_SPLITS: tuple[str, str] = ("train", "validation")


def _parse_int(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{context} must be an integer, got bool ({value!r})")
    return int(value)


def expand(ranges: Iterable[Iterable[int]]) -> set[int]:
    """Expand inclusive ``[first, last]`` ranges into a non-empty set of episode indices."""
    result: set[int] = set()
    range_count = 0
    for pair in ranges:
        items = list(pair)
        if len(items) != 2:
            raise ValueError(f"Invalid episode range (expected [lo, hi]): {pair!r}")
        lo = _parse_int(items[0], "Range start")
        hi = _parse_int(items[1], "Range end")
        if lo < 0 or hi < lo:
            raise ValueError(f"Invalid episode range: [{lo}, {hi}]")
        result.update(range(lo, hi + 1))
        range_count += 1

    if range_count == 0:
        raise ValueError("At least one episode range is required")
    return result


def _load_merged_dataset_section(config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve ``(merged_dataset_cfg, splits_mapping)`` for Step 7 or Step 8 configs."""
    data = dict(config["dataset"])
    splits = data.get("splits")
    if splits is not None:
        return data, splits

    # Step 8 configs reference Step 7's dataset_force_act.yaml for split provenance.
    split_path = data.get("split_config")
    if not split_path:
        raise ValueError(
            "Step 8 requires dataset.split_config pointing to dataset_force_act.yaml"
        )
    resolved_split_path = Path(split_path).expanduser().resolve()
    if not resolved_split_path.is_file():
        raise FileNotFoundError(f"Split config not found: {resolved_split_path}")

    with resolved_split_path.open("r", encoding="utf-8") as stream:
        split_document = yaml.safe_load(stream)
    split_dataset = split_document["dataset"]
    splits = split_dataset["splits"]

    merged = {**split_dataset, **data}
    if "include_augmented_training" not in data:
        merged["include_augmented_training"] = split_dataset.get(
            "include_augmented_training", False
        )
    return merged, splits


def _collect_validated_augmented_indices(
    raw_root: Path,
    train_indices: set[int],
    validation_indices: set[int],
) -> list[int]:
    """Validate ACT augmentation manifest and per-episode lineage against train/val splits."""
    manifest_path = raw_root / "augmentation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"include_augmented_training=true requires {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    source_episodes = manifest.get("training_source_episodes", [])
    source_indices: set[int] = set()
    for name in source_episodes:
        match = PATTERN.fullmatch(str(name))
        if match is None:
            raise ValueError(f"Invalid augmentation source episode name: {name!r}")
        source_indices.add(int(match.group(1)))

    if not source_indices or not source_indices <= train_indices or (source_indices & validation_indices):
        raise ValueError("Augmentation sources do not match the training split")

    augmented = [
        _parse_int(index, "augmented_episode_index")
        for index in manifest.get("augmented_episode_indices", [])
    ]
    if len(set(augmented)) != len(augmented):
        raise ValueError("Duplicate indices in augmentation_manifest.json")
    if set(augmented) & (train_indices | validation_indices):
        raise ValueError("Augmented episode IDs overlap original train/validation splits")

    allowed_sources = set(source_episodes)
    for index in augmented:
        episode_name = f"episode_{index:06d}"
        lineage_path = raw_root / episode_name / "augmentation.json"
        if not lineage_path.is_file():
            raise FileNotFoundError(f"Missing augmentation lineage file: {lineage_path}")
        info = json.loads(lineage_path.read_text(encoding="utf-8"))
        if info.get("source_episode") not in allowed_sources:
            raise ValueError(f"Invalid augmentation lineage for {episode_name}")

    return augmented


def resolve(
    config: Mapping[str, Any],
    *,
    split: str = "train",
    require_prepared: bool = True,
) -> list[str]:
    """Return sorted raw episode names for ``split``, including validated augmentations."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

    data, splits = _load_merged_dataset_section(config)
    train_indices = expand(splits["train"]["ranges"])
    validation_indices = expand(splits["validation"]["ranges"])
    if train_indices & validation_indices:
        raise ValueError("Train/validation episode overlap detected")

    # Guard against silent divergence if Step 8 specifies dataset.episode_ranges.
    if split == "train" and "episode_ranges" in data:
        explicit_train = expand(data["episode_ranges"])
        if explicit_train != train_indices:
            raise ValueError(
                "dataset.episode_ranges disagrees with split_config train ranges; "
                "keep both synchronized to avoid misaligned wrench targets."
            )

    chosen = set(train_indices if split == "train" else validation_indices)
    raw_root = Path(data["raw_root"]).expanduser().resolve()
    prepared_root = Path(data["prepared_root"]).expanduser().resolve()

    if split == "train" and bool(data.get("include_augmented_training", False)):
        augmented = _collect_validated_augmented_indices(
            raw_root, train_indices, validation_indices
        )
        chosen.update(augmented)

    names = [f"episode_{index:06d}" for index in sorted(chosen)]
    for name in names:
        csv_path = raw_root / name / "data.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing raw episode CSV: {csv_path}")
        if require_prepared:
            npz_path = prepared_root / f"{name}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(
                    f"Missing prepared force archive: {npz_path}. Run touch_runner prepare first."
                )
    return names


def verify_lerobot_order(names: list[str], converted_root: str | Path) -> list[str]:
    """Verify LeRobot episode indices match ``names`` to prevent F/T misalignment."""
    root = Path(converted_root)
    report_path = root / "conversion_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Missing conversion report for episode-order check: {report_path}"
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    entries = report.get("episodes", [])
    ordered = [entry.get("episode", entry.get("name")) for entry in entries]
    if ordered != names:
        raise ValueError(
            f"LeRobot episode order mismatch. Converted ({len(ordered)}): {ordered[:5]}...; "
            f"resolved ({len(names)}): {names[:5]}..."
        )

    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if int(info["total_episodes"]) != len(names):
        raise ValueError(
            f"LeRobot episode count mismatch: meta/info.json has {info['total_episodes']}, "
            f"resolved {len(names)}"
        )
    return names