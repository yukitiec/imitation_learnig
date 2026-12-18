"""Force-conditioned ACT launcher; delegates best-model selection to act_pkg."""
from __future__ import annotations
import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any
import yaml
from .step7_config import load_yaml, validate_step7_config


def set_steps(document: dict[str, Any], value: int) -> None:
    training = document.get('training')
    if not isinstance(training, dict) or 'steps' not in training:
        raise ValueError('training.steps required')
    if value < 1:
        raise ValueError('steps must be positive')
    training['steps'] = value


def verify_force_dataset(config: dict[str, Any]) -> None:
    dataset = config.get('dataset')
    if not isinstance(dataset, dict):
        raise ValueError('dataset mapping required')
    path = Path(dataset['root']).expanduser().resolve() / 'meta' / 'info.json'
    if not path.is_file():
        raise FileNotFoundError(path)
    shape = json.loads(path.read_text(encoding='utf-8')).get('features', {}).get('observation.state', {}).get('shape')
    if shape != [12]:
        raise ValueError(f'Force ACT expects 12D state, got {shape}')


def materialize_act_config(force_config: dict[str, Any], seed: int,
                           maximum_steps: int | None) -> tuple[Path, tempfile.TemporaryDirectory]:
    document = yaml.safe_load(yaml.safe_dump(force_config))
    if maximum_steps is not None:
        set_steps(document, maximum_steps)
    output = document.setdefault('output', {})
    output.setdefault('directory', '/workspace/outputs/touch/step7_force_act')
    output.setdefault('job_name', 'ur5e_batting_force_act')
    output.setdefault('push_to_hub', False)
    policy = document.setdefault('policy', {})
    if 'n_action_steps' in policy and 'execution_horizon' not in policy:
        policy['execution_horizon'] = policy.pop('n_action_steps')
    training = document.setdefault('training', {})
    training['seed'] = seed
    if 'precision' not in training:
        use_amp = bool(training.get('use_amp', True))
        training['precision'] = 'fp16' if use_amp else 'fp32'
    training.pop('use_amp', None)
    training.setdefault('wandb', False)
    # Force ACT is an ACT baseline, so the same training-loss selector applies.
    training.setdefault('best_checkpoint', {'enabled': True, 'metric': 'train_loss',
                                             'selection_mode': 'min'})
    # Prevent a sibling dataset.yaml from replacing the force-specific dataset.
    document['dataset']['force_specific'] = True
    temporary = tempfile.TemporaryDirectory(prefix='touch_force_act_')
    path = Path(temporary.name) / 'train_act.yaml'
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding='utf-8')
    return path, temporary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner train')
    parser.add_argument('--config', required=True)
    parser.add_argument('--act-config', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    validate_step7_config(load_yaml(args.config))
    force_config = load_yaml(args.act_config)
    verify_force_dataset(force_config)
    path, temporary = materialize_act_config(force_config, args.seed, args.max_steps)
    os.environ.update(TOUCH_PKG_PHASE='4', TOUCH_PKG_STEP='7',
                      TOUCH_PKG_STATE_LAYOUT='q_robot,fx,fy,fz,tx,ty,tz',
                      TOUCH_PKG_NORMALIZATION_OWNER='lerobot_act')
    from act_pkg.train_act import main as act_main
    delegated = ['--config', str(path), '--seed', str(args.seed)]
    if args.dry_run:
        delegated.append('--dry-run')
    if args.overwrite:
        delegated.append('--overwrite')
    try:
        act_main(delegated)
    finally:
        temporary.cleanup()


if __name__ == '__main__':
    main()
