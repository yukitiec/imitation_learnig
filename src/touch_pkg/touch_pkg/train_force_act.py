"""Force-conditioned ACT launcher delegated to the current act_pkg trainer.

Supports post-training --select-best-only without retraining or deleting weights.
"""
from __future__ import annotations

import argparse
import copy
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
        raise ValueError('train_force_act.yaml must contain training.steps')
    if value < 1:
        raise ValueError('--max-steps must be positive')
    training['steps'] = value


def verify_force_dataset(config: dict[str, Any]) -> None:
    dataset = config.get('dataset')
    if not isinstance(dataset, dict):
        raise ValueError('dataset must be a mapping')
    info = Path(dataset['root']).expanduser().resolve() / 'meta' / 'info.json'
    if not info.is_file():
        raise FileNotFoundError(info)
    metadata = json.loads(info.read_text(encoding='utf-8'))
    if metadata.get('features', {}).get('observation.state', {}).get('shape') != [12]:
        raise ValueError('Force ACT requires 12D observation.state')


def materialize_act_config(force_config: dict[str, Any], seed: int,
                           maximum_steps: int | None) -> tuple[Path, tempfile.TemporaryDirectory]:
    """Translate force YAML into an ACT YAML without changing the original."""
    if seed < 0:
        raise ValueError('seed must be nonnegative')
    document = copy.deepcopy(force_config)
    if maximum_steps is not None:
        set_steps(document, maximum_steps)
    output = document.setdefault('output', {})
    policy = document.setdefault('policy', {})
    training = document.setdefault('training', {})
    dataset = document.get('dataset')
    if not all(isinstance(section, dict) for section in (output, policy, training, dataset)):
        raise ValueError('dataset, policy, training, output must be mappings')
    output.setdefault('directory', '/workspace/outputs/touch/step7_force_act')
    output.setdefault('job_name', 'ur5e_batting_force_act')
    output.setdefault('push_to_hub', False)
    if 'n_action_steps' in policy:
        if 'execution_horizon' in policy and policy['execution_horizon'] != policy['n_action_steps']:
            raise ValueError('Conflicting execution_horizon and n_action_steps')
        policy['execution_horizon'] = policy.pop('n_action_steps')
    training['seed'] = seed
    if 'precision' not in training:
        use_amp = training.get('use_amp', True)
        if not isinstance(use_amp, bool):
            raise ValueError('training.use_amp must be boolean')
        training['precision'] = 'fp16' if use_amp else 'fp32'
    training.pop('use_amp', None)
    training.setdefault('wandb', False)
    training.setdefault('best_checkpoint', {
        'enabled': True, 'metric': 'train_loss', 'selection_mode': 'min'})
    # A temporary YAML must not be replaced by ACT's sibling dataset.yaml.
    dataset['force_specific'] = True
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
    parser.add_argument('--select-best-only', action='store_true',
                        help='Recover best checkpoint from a completed run; do not retrain')
    args = parser.parse_args(argv)
    if args.select_best_only and (args.overwrite or args.dry_run or args.max_steps is not None):
        parser.error('--select-best-only cannot be combined with --overwrite, --dry-run or --max-steps')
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
    if args.select_best_only:
        delegated.append('--select-best-only')
    try:
        act_main(delegated)
    finally:
        temporary.cleanup()


if __name__ == '__main__':
    main()
