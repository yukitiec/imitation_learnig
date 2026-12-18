"""Two-protocol force-conditioned ACT evaluation using shared ACT metrics."""
from __future__ import annotations
import argparse
import tempfile
from pathlib import Path
from typing import Any
import yaml
from .step7_config import load_yaml, validate_step7_config
from .evaluation_config import (EXPECTED_STATE_DIM, require_mapping,
    validation_root, validation_ranges, verify_force_dataset,
    verify_raw_episode_mapping, configure_act_evaluation)


def materialize_evaluation_configs(evaluation_path: Path, dataset_path: Path
                                   ) -> tuple[tempfile.TemporaryDirectory, Path]:
    """Preserve the original helper API, but produce a validated ACT YAML."""
    evaluation = load_yaml(evaluation_path)
    dataset = load_yaml(dataset_path)
    resolved = configure_act_evaluation(evaluation, dataset)
    temporary = tempfile.TemporaryDirectory(prefix='touch_force_evaluation_')
    path = Path(temporary.name)/'evaluate_force_act.yaml'
    path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding='utf-8')
    return temporary, path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner evaluate')
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset-config', default='/workspace/src/touch_pkg/config/dataset_force_act.yaml')
    parser.add_argument('--step7-config', default='/workspace/src/touch_pkg/config/step7_force_act.yaml')
    args = parser.parse_args(argv)
    validate_step7_config(load_yaml(args.step7_config))
    temporary, path = materialize_evaluation_configs(Path(args.config), Path(args.dataset_config))
    try:
        from act_pkg.evaluate_act import evaluate
        evaluate(str(path))
    finally:
        temporary.cleanup()


if __name__ == '__main__':
    main()
