"""ACT training launcher, with optional training-loss best checkpoint selection.

Force ACT (touch_pkg.train_force_act) delegates here and inherits this logic.
"""
from __future__ import annotations
import argparse
import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any
import torch
from .common import load_yaml, write_json
from .optflow import resolve_image_processing
from .best_checkpoint import select_best

SUPPORTED_PRECISIONS = {'fp32', 'fp16', 'bf16'}


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise KeyError(f'Missing required setting: {section}.{key}')
    return mapping[key]


def bool_flag(value: bool) -> str:
    return 'true' if value else 'false'


def cli_flag(name: str, value: Any) -> str:
    return f'--{name}={bool_flag(value) if isinstance(value, bool) else value}'


def resolve_training_dataset(dataset_config: dict[str, Any]) -> tuple[str, Path]:
    if 'splits' in dataset_config:
        train = require(require(dataset_config, 'splits', 'dataset'), 'train', 'dataset.splits')
        repo = str(require(train, 'repo_id', 'dataset.splits.train'))
        root = Path(require(train, 'output_root', 'dataset.splits.train'))
    else:
        repo = str(require(dataset_config, 'repo_id', 'dataset'))
        root = Path(require(dataset_config, 'root', 'dataset'))
    root = root.expanduser().resolve()
    if not (root / 'meta' / 'info.json').is_file():
        raise FileNotFoundError(root / 'meta' / 'info.json')
    return repo, root


def load_resolved_configuration(config_path: str, seed_override: int | None) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    config = load_yaml(path)
    # Preserve original split precedence, except for a materialized Touch YAML
    # whose dataset is explicitly force-specific.
    sibling = path.with_name('dataset.yaml')
    if sibling.is_file() and not config.get('dataset', {}).get('force_specific', False):
        split_dataset = load_yaml(sibling).get('dataset', {})
        if 'splits' in split_dataset:
            config['dataset'] = split_dataset
    dataset = require(config, 'dataset', 'root')
    policy = require(config, 'policy', 'root')
    training = require(config, 'training', 'root')
    output = require(config, 'output', 'root')
    if str(policy.get('type', 'act')) != 'act':
        raise ValueError('policy.type must be act')
    repo, root = resolve_training_dataset(dataset)
    mode, _ = resolve_image_processing(dataset)
    features = json.loads((root / 'meta' / 'info.json').read_text(encoding='utf-8'))['features']
    expected = {'observation.images.left', 'observation.images.right'}
    if mode == 'dis':
        expected |= {'observation.images.left_flow', 'observation.images.right_flow'}
    if not expected.issubset(features) or (mode == 'none' and any(k.endswith('_flow') for k in features)):
        raise ValueError('Image features mismatch image_processing setting')
    seed = int(training.get('seed', 0) if seed_override is None else seed_override)
    if seed < 0:
        raise ValueError('seed must be nonnegative')
    for section, key in ((training, 'batch_size'), (training, 'steps'),
                         (training, 'log_every_steps'), (training, 'checkpoint_every_steps'),
                         (policy, 'chunk_size'), (policy, 'execution_horizon')):
        if int(require(section, key, 'training/policy')) < 1:
            raise ValueError(f'{key} must be positive')
    if int(policy['execution_horizon']) > int(policy['chunk_size']):
        raise ValueError('execution_horizon exceeds chunk_size')
    device = str(training.get('device', 'cuda'))
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    precision = str(training.get('precision', 'fp32')).lower()
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f'Invalid precision: {precision}')
    push = bool(output.get('push_to_hub', False))
    if push and not output.get('policy_repo_id'):
        raise ValueError('output.policy_repo_id required for push_to_hub')
    best = training.get('best_checkpoint', {'enabled': False})
    if not isinstance(best, dict):
        raise ValueError('training.best_checkpoint must be a mapping')
    if best.get('enabled', False) and (best.get('metric') != 'train_loss' or best.get('selection_mode') != 'min'):
        raise ValueError('Best selection supports metric=train_loss and selection_mode=min')
    return dict(config_path=path, repo_id=repo, dataset_root=root, policy=policy,
                training=training, output=output, output_root=Path(output['directory']).expanduser().resolve(),
                seed=seed, device=device, precision=precision, push_to_hub=push,
                policy_repo_id=output.get('policy_repo_id'), best=best)


def build_command(resolved: dict[str, Any], output_dir: Path) -> list[str]:
    policy, training, output = (resolved[k] for k in ('policy', 'training', 'output'))
    command = ['lerobot-train', cli_flag('dataset.repo_id', resolved['repo_id']),
        cli_flag('dataset.root', resolved['dataset_root']), cli_flag('policy.type', 'act'),
        cli_flag('policy.chunk_size', int(policy['chunk_size'])),
        cli_flag('policy.n_action_steps', int(policy['execution_horizon'])),
        cli_flag('policy.device', resolved['device']),
        cli_flag('policy.push_to_hub', resolved['push_to_hub']),
        cli_flag('batch_size', int(training['batch_size'])),
        cli_flag('steps', int(training['steps'])),
        cli_flag('log_freq', int(training['log_every_steps'])),
        cli_flag('save_freq', int(training['checkpoint_every_steps'])),
        cli_flag('output_dir', output_dir),
        cli_flag('job_name', f"{output.get('job_name', 'ur5e_act')}_seed_{resolved['seed']}"),
        cli_flag('seed', resolved['seed']), cli_flag('wandb.enable', bool(training.get('wandb', False))),
        cli_flag('policy.use_amp', resolved['precision'] != 'fp32')]
    if resolved['push_to_hub']:
        command.append(cli_flag('policy.repo_id', resolved['policy_repo_id']))
        if 'private' in output:
            command.append(cli_flag('policy.private', bool(output['private'])))
    return command


def ensure_safe_seed_path(output_dir: Path, output_root: Path) -> None:
    if output_dir.is_symlink() or output_dir.parent.resolve() != output_root.resolve():
        raise ValueError(f'Unsafe run path: {output_dir}')
    if not output_dir.name.startswith('seed_') or not output_dir.name[5:].isdigit():
        raise ValueError(f'Invalid seed directory: {output_dir}')


def remove_existing_run(output_dir: Path, output_root: Path) -> None:
    ensure_safe_seed_path(output_dir, output_root)
    if output_dir.exists():
        shutil.rmtree(output_dir)


def remove_pending_manifest(manifest: Path, output_root: Path) -> None:
    if manifest.is_symlink() or manifest.parent.resolve() != output_root.resolve():
        raise ValueError(f'Unsafe manifest: {manifest}')
    manifest.unlink(missing_ok=True)


def build_manifest(resolved: dict[str, Any], output_dir: Path, command: list[str]) -> dict[str, Any]:
    return {'config_path': str(resolved['config_path']), 'seed': resolved['seed'],
            'training_dataset_repo_id': resolved['repo_id'],
            'training_dataset_root': str(resolved['dataset_root']),
            'output_directory': str(output_dir), 'device': resolved['device'],
            'requested_precision': resolved['precision'],
            'effective_precision': 'fp32' if resolved['precision'] == 'fp32' else 'LeRobot ACT AMP',
            'push_to_hub': resolved['push_to_hub'], 'policy_repo_id': resolved['policy_repo_id'],
            'best_checkpoint': resolved['best'], 'command': command,
            'torch_version': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'cuda_available': torch.cuda.is_available()}


def run_and_capture(command: list[str], output_dir: Path) -> None:
    """Stream LeRobot output without creating its output directory prematurely.

    LeRobot requires output_dir not to exist when resume=False. A sibling log
    survives failed training and is moved inside output_dir after success.
    """
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_dir.parent / f'{output_dir.name}_lerobot_training.log'
    with log_path.open('w', encoding='utf-8') as logfile:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end='', flush=True)
                logfile.write(line)
            code = process.wait()
    if code:
        raise RuntimeError(f'LeRobot training failed with exit code {code}; see {log_path}')
    if not output_dir.is_dir():
        raise RuntimeError(f'LeRobot did not create output directory: {output_dir}')
    shutil.move(str(log_path), str(output_dir / 'lerobot_training.log'))


def train(config_path: str, seed_override: int | None = None,
          dry_run: bool = False, overwrite: bool = False,
          select_best_only: bool = False) -> None:
    resolved = load_resolved_configuration(config_path, seed_override)
    root = resolved['output_root']
    output = root / f"seed_{resolved['seed']}"
    manifest_path = root / f"seed_{resolved['seed']}_training_manifest.json"
    ensure_safe_seed_path(output, root)
    command = build_command(resolved, output)
    if select_best_only:
        # Post-process an already completed run without invoking training,
        # deleting checkpoints, or touching the training log.
        if not output.is_dir():
            raise FileNotFoundError(output)
        report = select_best(output, int(resolved['training']['log_every_steps']),
                             bool(resolved['best'].get('enabled', False)))
        print('[Best ACT]', report.get('status') if report else 'disabled')
        return
    print('Executing:', shlex.join(command), flush=True)
    if dry_run:
        return  # Do not mutate disk in dry run.
    root.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if overwrite:
            remove_existing_run(output, root)
        elif output.is_dir() and not any(output.iterdir()):
            output.rmdir()
        else:
            raise FileExistsError(f'{output} exists; use --overwrite')
    remove_pending_manifest(manifest_path, root)
    write_json(manifest_path, build_manifest(resolved, output, command))
    run_and_capture(command, output)
    # Training succeeded. Finalize the manifest even if best selection is
    # unavailable due to differences in LeRobot log/checkpoint formats.
    shutil.move(str(manifest_path), str(output / 'training_manifest.json'))
    report = select_best(output, int(resolved['training']['log_every_steps']),
                         bool(resolved['best'].get('enabled', False)))
    if report and report.get('status') == 'selected':
        print(f"[Best ACT] step={report['winner']['step']} loss={report['winner']['loss']:.6f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Train ACT on the LeRobot training split')
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--select-best-only', action='store_true',
                        help='Post-process an existing completed run without retraining')
    args = parser.parse_args(argv)
    if args.select_best_only and (args.overwrite or args.dry_run):
        parser.error("--select-best-only cannot be combined with --overwrite or --dry-run")
    train(args.config, args.seed, args.dry_run, args.overwrite, args.select_best_only)


if __name__ == '__main__':
    main()
