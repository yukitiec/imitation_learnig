"""Validation and ACT-compatible configuration builder for Touch offline evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from act_pkg.evaluation_references import ReferenceSettings
from act_pkg.optflow import resolve_image_processing

EXPECTED_STATE_DIM = 12
EXPECTED_ACTION_DIM = 6
EXPECTED_EVAL_EPISODES = 24
EXPECTED_EPISODE_START = 101
EXPECTED_EPISODE_END = 124


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a YAML mapping, got {type(value).__name__}")
    return value


def validation_root(document: dict[str, Any]) -> Path:
    dataset = require_mapping(document.get("dataset"), "dataset")
    splits = require_mapping(dataset.get("splits"), "dataset.splits")
    validation = require_mapping(splits.get("validation"), "dataset.splits.validation")
    return Path(validation["output_root"]).expanduser().resolve()


def validation_ranges(document: dict[str, Any]) -> list[list[int]]:
    dataset = require_mapping(document.get("dataset"), "dataset")
    splits = require_mapping(dataset.get("splits"), "dataset.splits")
    validation = require_mapping(splits.get("validation"), "dataset.splits.validation")
    ranges = validation.get("ranges")
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("dataset.splits.validation.ranges must be a non-empty list")
    return ranges


def verify_force_dataset(
    root: Path, *, expected_image_method: str | None = None
) -> dict[str, Any]:
    """Verify converted 12D force validation dataset metadata and image features."""
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing force validation dataset metadata: {info_path}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = info.get("features", {})
    if features.get("observation.state", {}).get("shape") != [EXPECTED_STATE_DIM]:
        raise ValueError(
            f"Force validation requires observation.state shape [{EXPECTED_STATE_DIM}], "
            f"got {features.get('observation.state', {}).get('shape')}"
        )
    if features.get("action", {}).get("shape") != [EXPECTED_ACTION_DIM]:
        raise ValueError(
            f"Force validation requires action shape [{EXPECTED_ACTION_DIM}], "
            f"got {features.get('action', {}).get('shape')}"
        )
    if int(info.get("total_episodes", 0)) != EXPECTED_EVAL_EPISODES:
        raise ValueError(
            f"Evaluation requires exactly {EXPECTED_EVAL_EPISODES} held-out episodes, "
            f"found {info.get('total_episodes')}"
        )

    if expected_image_method is not None:
        image_keys = {k for k in features if k.startswith("observation.images.")}
        required_keys = {"observation.images.left", "observation.images.right"}
        if expected_image_method == "dis":
            required_keys.update(
                {"observation.images.left_flow", "observation.images.right_flow"}
            )
        if image_keys != required_keys:
            raise ValueError(
                f"Dataset image features {sorted(image_keys)} do not match "
                f"image_processing.method={expected_image_method!r} "
                f"(expected {sorted(required_keys)})"
            )
    return info


def verify_training_stats(training_stats_root: Path) -> None:
    """Verify that training_stats_root contains valid 12D state and 6D action statistics."""
    stats_path = training_stats_root / "meta" / "stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(
            f"Missing training statistics file: {stats_path}. "
            "Set evaluation.training_stats_root to the converted training dataset root."
        )
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for key, dim in (("observation.state", EXPECTED_STATE_DIM), ("action", EXPECTED_ACTION_DIM)):
        if key not in stats or len(stats[key].get("mean", [])) != dim:
            raise ValueError(
                f"Training stats at {stats_path} missing valid {dim}D '{key}' entries"
            )


def verify_raw_episode_mapping(document: dict[str, Any]) -> list[Path]:
    """Ensure validation ranges resolve deterministically to raw episodes 101..124."""
    dataset = require_mapping(document.get("dataset"), "dataset")
    raw_root = Path(dataset["raw_root"]).expanduser().resolve()
    ranges = validation_ranges(document)

    selected: list[Path] = []
    for directory in sorted(raw_root.glob("episode_*")):
        if directory.is_dir() and directory.name[8:].isdigit():
            index = int(directory.name[8:])
            if any(int(start) <= index <= int(end) for start, end in ranges):
                selected.append(directory)

    expected = [
        raw_root / f"episode_{index:06d}"
        for index in range(EXPECTED_EPISODE_START, EXPECTED_EPISODE_END + 1)
    ]
    if selected != expected:
        raise ValueError(
            f"Validation ranges must resolve to episodes "
            f"{EXPECTED_EPISODE_START}-{EXPECTED_EPISODE_END} in order"
        )
    for directory in selected:
        if not (directory / "data.csv").is_file():
            raise FileNotFoundError(f"Missing raw episode CSV: {directory / 'data.csv'}")
    return selected


def configure_act_evaluation(
    evaluation_document: dict[str, Any],
    dataset_document: dict[str, Any],
    *,
    force_dreaming: bool = False,
) -> dict[str, Any]:
    """Validate Touch evaluation YAML and produce an ACT-compatible evaluation dict."""
    dataset = require_mapping(evaluation_document.get("dataset"), "evaluation.dataset")
    settings = dict(require_mapping(evaluation_document.get("evaluation"), "evaluation"))

    checkpoints = settings.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError(
            "evaluation.checkpoints must be a non-empty YAML list "
            "(check indentation of '- /path/to/checkpoint' under 'checkpoints:')."
        )

    expected_val_root = validation_root(dataset_document)
    if Path(dataset["root"]).expanduser().resolve() != expected_val_root:
        raise ValueError(
            f"evaluation.dataset.root ({dataset['root']}) differs from "
            f"dataset_force_act validation split ({expected_val_root})"
        )

    dataset_cfg = require_mapping(dataset_document.get("dataset"), "dataset")
    image_processing_cfg = (
        dataset_cfg if "image_processing" in dataset_cfg else dataset_document
    )
    image_method, _ = resolve_image_processing(image_processing_cfg)
    verify_force_dataset(expected_val_root, expected_image_method=image_method)
    verify_raw_episode_mapping(dataset_document)

    if "training_stats_root" in settings and settings["training_stats_root"]:
        verify_training_stats(Path(settings["training_stats_root"]).expanduser().resolve())
    elif force_dreaming:
        raise ValueError(
            "evaluation.training_stats_root is required for Force-Dreaming wrench evaluation "
            "to unnormalize predicted F/T with training statistics."
        )

    references = ReferenceSettings.from_mapping(settings.get("references"))
    settings["references"] = dict(references.__dict__)
    settings.setdefault("execution_steps", 8)
    if int(settings["execution_steps"]) < 1:
        raise ValueError("evaluation.execution_steps must be >= 1")
    if "positions_csv" not in settings:
        raise ValueError("evaluation.positions_csv is required for 12-subsetting evaluation")
    if "hit_csv" not in settings:
        settings["hit_csv"] = str(Path(dataset["raw_root"]) / "image_frame_index.csv")

    if force_dreaming:
        settings["wrench_evaluation"] = "delegated_to_touch_pkg_evaluation_wrench"

    return {"dataset": dict(dataset), "evaluation": settings}