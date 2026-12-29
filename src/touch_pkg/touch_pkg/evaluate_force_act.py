"""Two-protocol offline evaluation for Force-Conditioned ACT using shared ACT metrics."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml

from .evaluation_config import (
    EXPECTED_STATE_DIM,
    configure_act_evaluation,
    require_mapping,
    validation_ranges,
    validation_root,
    verify_force_dataset,
    verify_raw_episode_mapping,
)
from .step7_config import load_yaml, validate_step7_config

__all__ = [
    "EXPECTED_STATE_DIM",
    "configure_act_evaluation",
    "materialize_evaluation_configs",
    "require_mapping",
    "validation_ranges",
    "validation_root",
    "verify_force_dataset",
    "verify_raw_episode_mapping",
    "main",
]


def materialize_evaluation_configs(
    evaluation_path: Path, dataset_path: Path
) -> tuple[tempfile.TemporaryDirectory[str], Path]:
    """Build a validated temporary ACT evaluation YAML from Touch configs."""
    evaluation = load_yaml(evaluation_path)
    dataset = load_yaml(dataset_path)
    resolved = configure_act_evaluation(evaluation, dataset, force_dreaming=False)
    temporary = tempfile.TemporaryDirectory(prefix="touch_force_evaluation_")
    path = Path(temporary.name) / "evaluate_force_act.yaml"
    path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    return temporary, path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="touch_runner evaluate")
    parser.add_argument("--config", required=True, help="Path to evaluate_force_act.yaml")
    parser.add_argument(
        "--dataset-config",
        default="/workspace/src/touch_pkg/config/dataset_force_act.yaml",
        help="Path to dataset_force_act.yaml",
    )
    parser.add_argument(
        "--step7-config",
        default="/workspace/src/touch_pkg/config/step7_force_act.yaml",
        help="Path to step7_force_act.yaml",
    )
    args = parser.parse_args(argv)

    validate_step7_config(load_yaml(args.step7_config))
    temporary, resolved_path = materialize_evaluation_configs(
        Path(args.config), Path(args.dataset_config)
    )
    try:
        from act_pkg.evaluate_act import evaluate

        evaluate(str(resolved_path))
    finally:
        temporary.cleanup()


if __name__ == "__main__":
    main()