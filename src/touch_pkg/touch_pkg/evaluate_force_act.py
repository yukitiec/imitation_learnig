from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .step7_config import (
    load_yaml,
    validate_step7_config,
)

EXPECTED_STATE_DIM = 12


def require_mapping(
    value: Any,
    name: str,
) -> dict[str, Any]:
    if not isinstance(
        value,
        dict,
    ):
        raise ValueError(
            f"{name} must be a YAML mapping"
        )

    return value


def validation_root(
    dataset_document: dict[str, Any],
) -> Path:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    splits = require_mapping(
        dataset.get(
            "splits"
        ),
        "dataset.splits",
    )

    validation = require_mapping(
        splits.get(
            "validation"
        ),
        "dataset.splits.validation",
    )

    output_root = validation.get(
        "output_root"
    )

    if not output_root:
        raise ValueError(
            "dataset.splits.validation."
            "output_root is required"
        )

    return Path(
        output_root
    ).expanduser().resolve()


def validation_ranges(
    dataset_document: dict[str, Any],
) -> list[list[int]]:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    splits = require_mapping(
        dataset.get(
            "splits"
        ),
        "dataset.splits",
    )

    validation = require_mapping(
        splits.get(
            "validation"
        ),
        "dataset.splits.validation",
    )

    ranges = validation.get(
        "ranges"
    )

    if (
        not isinstance(
            ranges,
            list,
        )
        or not ranges
    ):
        raise ValueError(
            "dataset.splits.validation."
            "ranges must be nonempty"
        )

    return ranges


def verify_force_dataset(
    root: Path,
) -> None:
    info_path = (
        root
        / "meta"
        / "info.json"
    )

    if not info_path.is_file():
        raise FileNotFoundError(
            "Force-conditioned validation "
            "dataset is missing: "
            f"{info_path}. Run "
            "`touch_runner convert "
            "--split validation` first."
        )

    info = json.loads(
        info_path.read_text(
            encoding="utf-8"
        )
    )

    features = info.get(
        "features",
        {}
    )

    state_feature = features.get(
        "observation.state",
        {},
    )

    shape = state_feature.get(
        "shape"
    )

    if shape != [
        EXPECTED_STATE_DIM
    ]:
        raise ValueError(
            "Expected force-conditioned "
            "observation.state shape [12], "
            f"but {info_path} reports "
            f"{shape!r}"
        )

    total_episodes = int(
        info.get(
            "total_episodes",
            0,
        )
    )

    if total_episodes < 1:
        raise ValueError(
            "Validation dataset contains "
            "no episodes: "
            f"{root}"
        )


def verify_raw_episode_mapping(
    dataset_document: dict[str, Any],
) -> list[Path]:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    raw_root = Path(
        dataset.get(
            "raw_root",
            "",
        )
    ).expanduser().resolve()

    if not raw_root.is_dir():
        raise FileNotFoundError(
            "Raw dataset root is missing: "
            f"{raw_root}"
        )

    ranges = validation_ranges(
        dataset_document
    )

    selected: list[Path] = []

    for episode_dir in sorted(
        raw_root.glob(
            "episode_*"
        )
    ):
        if not episode_dir.is_dir():
            continue

        suffix = (
            episode_dir.name
            .removeprefix(
                "episode_"
            )
        )

        if not suffix.isdigit():
            continue

        episode_number = int(
            suffix
        )

        if any(
            int(first)
            <= episode_number
            <= int(last)
            for first, last
            in ranges
        ):
            selected.append(
                episode_dir
            )

    if not selected:
        raise ValueError(
            "The validation ranges "
            f"{ranges} selected no raw "
            f"episodes under {raw_root}"
        )

    for episode_dir in selected:
        csv_path = (
            episode_dir
            / "data.csv"
        )

        if not csv_path.is_file():
            raise FileNotFoundError(
                csv_path
            )

    return selected


def materialize_evaluation_configs(
    evaluation_path: Path,
    dataset_path: Path,
) -> tuple[
    tempfile.TemporaryDirectory[str],
    Path,
]:
    temporary = (
        tempfile.TemporaryDirectory(
            prefix=(
                "touch_force_evaluation_"
            )
        )
    )

    directory = Path(
        temporary.name
    )

    temporary_evaluation = (
        directory
        / "evaluate_force_act.yaml"
    )

    temporary_dataset = (
        directory
        / "dataset.yaml"
    )

    shutil.copy2(
        evaluation_path,
        temporary_evaluation,
    )

    shutil.copy2(
        dataset_path,
        temporary_dataset,
    )

    return (
        temporary,
        temporary_evaluation,
    )


def main(
    argv: list[str] | None = None,
) -> None:
    parser = argparse.ArgumentParser(
        prog=(
            "touch_runner evaluate"
        ),
        description=(
            "Evaluate force-conditioned "
            "ACT using act_pkg metrics "
            "and reconstruction plots."
        ),
    )

    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Force-ACT evaluation YAML"
        ),
    )

    parser.add_argument(
        "--dataset-config",
        default=(
            "/workspace/src/touch_pkg/"
            "config/dataset_force_act.yaml"
        ),
        help=(
            "Force dataset split YAML"
        ),
    )

    parser.add_argument(
        "--step7-config",
        default=(
            "/workspace/src/touch_pkg/"
            "config/step7_force_act.yaml"
        ),
        help=(
            "Step 7 preprocessing YAML"
        ),
    )

    arguments = parser.parse_args(
        argv
    )

    step7_path = Path(
        arguments.step7_config
    ).expanduser().resolve()

    evaluation_path = Path(
        arguments.config
    ).expanduser().resolve()

    dataset_path = Path(
        arguments.dataset_config
    ).expanduser().resolve()

    for path in (
        step7_path,
        evaluation_path,
        dataset_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                path
            )

    validate_step7_config(
        load_yaml(
            step7_path
        )
    )

    evaluation_document = (
        load_yaml(
            evaluation_path
        )
    )

    dataset_document = (
        load_yaml(
            dataset_path
        )
    )

    force_validation_root = (
        validation_root(
            dataset_document
        )
    )

    verify_force_dataset(
        force_validation_root
    )

    raw_episodes = (
        verify_raw_episode_mapping(
            dataset_document
        )
    )

    evaluation_dataset = (
        require_mapping(
            evaluation_document.get(
                "dataset"
            ),
            "evaluation dataset",
        )
    )

    configured_root = Path(
        evaluation_dataset.get(
            "root",
            "",
        )
    ).expanduser().resolve()

    if (
        configured_root
        != force_validation_root
    ):
        raise ValueError(
            "Evaluation dataset root does "
            "not match validation split: "
            f"{configured_root} != "
            f"{force_validation_root}"
        )

    print(
        "[touch_pkg] Force validation "
        f"dataset: {force_validation_root}"
    )

    print(
        "[touch_pkg] Raw validation "
        "episodes: "
        + ", ".join(
            episode.name
            for episode
            in raw_episodes
        )
    )

    temporary, temporary_config = (
        materialize_evaluation_configs(
            evaluation_path,
            dataset_path,
        )
    )

    from act_pkg.evaluate_act import (
        main as evaluate_act_main,
    )

    try:
        evaluate_act_main(
            [
                "--config",
                str(
                    temporary_config
                ),
            ]
        )
    finally:
        temporary.cleanup()


if __name__ == "__main__":
    main()