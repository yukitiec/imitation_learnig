"""Flow Matching training, checkpoint management, and offline evaluation.

The custom PyTorch loop owns its output directory. Best checkpoint selection
uses rolling training loss at saved steps; it is NOT validation selection.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from .data import FlowDataset
from .model import FlowConfig, FlowPolicy
from .statistics import fit_training_stats, write_stats


def read_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError('YAML root must be a mapping')
    return value


def policy_from_config(cfg: dict[str, Any]) -> FlowConfig:
    policy = dict(cfg['policy'])
    processing = cfg['dataset'].get('image_processing', {})
    mode = processing.get('method', 'none') if processing.get('enabled', False) else 'none'
    if mode not in ('none', 'dis'):
        raise ValueError('Only none and dis are supported')
    policy['image_processing_method'] = mode
    shared = bool(policy.get('shared_image_encoder', not policy.get('separate_rgb_encoders', False)))
    policy['shared_image_encoder'] = shared
    policy['separate_rgb_encoders'] = not shared
    config = FlowConfig(**policy)
    config.validate()
    return config


def dataset_from_config(cfg, model_config):
    data = cfg['dataset']
    return FlowDataset(data['repo_id'], data['root'], model_config, fps=int(data.get('fps', 60)))


def initialize_wandb(cfg, seed, root):
    training = cfg['training']
    enabled = training.get('wandb', False)
    if not isinstance(enabled, bool):
        raise ValueError('training.wandb must be boolean')
    if not enabled:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError('Install wandb or set training.wandb=false') from exc
    mode = training.get('wandb_mode', 'online')
    if mode not in ('online', 'offline', 'disabled'):
        raise ValueError('wandb_mode must be online/offline/disabled')
    return wandb.init(project=training.get('wandb_project', 'ur5e_flow'),
                      entity=training.get('wandb_entity'),
                      name=training.get('wandb_run_name') or f'{root.parent.name}_seed_{seed}',
                      mode=mode, dir=str(root), config={**cfg, 'seed': seed})


def prepare_training_batch(batch, device, force_dreaming, mode):
    keys = ('state', 'left', 'right', 'action')
    missing = [key for key in keys if key not in batch]
    if missing:
        raise KeyError(f'Missing training keys: {missing}')
    data = {key: batch[key].to(device, non_blocking=True) for key in keys}
    if mode == 'dis':
        for key in ('left_flow', 'right_flow'):
            if key not in batch:
                raise KeyError(f'Missing DIS image key: {key}')
            data[key] = batch[key].to(device, non_blocking=True)
    if force_dreaming:
        if 'future_ft' not in batch:
            raise KeyError('force_dreaming requires future_ft')
        data['future_ft'] = batch['future_ft'].to(device, non_blocking=True)
    for key in ('action_valid', 'force_valid'):
        if key in batch:
            data[key] = batch[key].to(device, non_blocking=True)
    return data


def checkpoint_path(root: Path, step: int) -> Path:
    if step < 1:
        raise ValueError('Checkpoint step must be positive')
    return root / 'checkpoints' / f'{step:06d}'


def save_checkpoint(model, root, step):
    """Save a numbered checkpoint before making it eligible for selection."""
    destination = checkpoint_path(root, step) / 'pretrained_model'
    destination.mkdir(parents=True, exist_ok=False)
    model.save(destination)
    if not any(destination.iterdir()):
        raise RuntimeError(f'Model save produced no files: {destination}')
    print(f'[Checkpoint] {destination}', flush=True)


def update_checkpoint_link(root: Path, name: str, step: int) -> None:
    """Atomically repoint a symlink to an existing numbered checkpoint."""
    if name not in ('best', 'last'):
        raise ValueError('Only best and last checkpoint links are supported')
    checkpoints = root / 'checkpoints'
    numbered = checkpoint_path(root, step)
    if not (numbered / 'pretrained_model').is_dir():
        raise FileNotFoundError(f'Incomplete numbered checkpoint: {numbered}')
    link = checkpoints / name
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f'Refusing to replace non-symlink: {link}')
    pending = checkpoints / f'{name}_pending'
    if pending.is_symlink():
        pending.unlink()
    elif pending.exists():
        raise FileExistsError(f'Unexpected pending checkpoint path: {pending}')
    pending.symlink_to(numbered.name, target_is_directory=True)
    os.replace(pending, link)


def save_best_checkpoint(model, root: Path, step: int, score: float, metric: str,
                         window_steps: int = 100) -> None:
    """Select an existing checkpoint without saving duplicate model weights.

    The model parameter is retained for compatibility with existing callers.
    Scores are rolling training losses, not held-out validation metrics.
    """
    if not math.isfinite(score) or window_steps < 1:
        raise ValueError('Invalid best checkpoint score/window')
    update_checkpoint_link(root, 'best', step)
    report = {'step': step, 'metric': metric, 'score': score,
              'window_steps': window_steps,
              'selection_source': 'rolling_training_loss',
              'warning': 'Not a validation-selected checkpoint'}
    checkpoints = root / 'checkpoints'
    pending = checkpoints / 'best_metric.pending.json'
    pending.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    os.replace(pending, checkpoints / 'best_metric.json')
    print(f'[Best] step={step} {metric}={score:.6f}', flush=True)


def prepare_output(root: Path, seed: int, overwrite: bool, dry_run: bool) -> None:
    """Reject unsafe output paths and avoid modifying disk on dry runs."""
    if seed < 0 or root.name != f'seed_{seed}' or root.is_symlink():
        raise ValueError(f'Unsafe output directory: {root}')
    if root.exists():
        if dry_run:
            print(f'[Dry run] Preserving {root}')
            return
        if not overwrite:
            raise FileExistsError(f'{root} exists; use --overwrite')
        if not root.is_dir():
            raise ValueError(f'Output is not a directory: {root}')
        shutil.rmtree(root)
    if not dry_run:
        root.mkdir(parents=True, exist_ok=False)


def train(args):
    if args.seed < 0:
        raise ValueError('Seed must be nonnegative')
    cfg = read_config(args.config)
    policy_config = policy_from_config(cfg)
    training = cfg['training']
    steps = int(args.max_steps if args.max_steps is not None else training['steps'])
    batch_size = int(training.get('batch_size', 16))
    workers = int(training.get('num_workers', 2))
    lr = float(training.get('lr', 1e-4))
    # CLI lambda takes precedence without modifying the original YAML file.
    weight = float(args.lambda_force if args.lambda_force is not None else
                   training.get('lambda_force', 0.001 if policy_config.force_dreaming else 0.0))
    if args.lambda_force is not None and not policy_config.force_dreaming:
        raise ValueError('--lambda-force requires policy.force_dreaming=true')
    cfg['training']['lambda_force'] = weight
    grad_clip = float(training.get('grad_clip_norm', 1.0))
    # Prefer primary action/flow loss over auxiliary force loss for selection.
    best_metric = str(training.get('best_metric', 'flow_loss'))
    if best_metric not in ('flow_loss', 'total_loss'):
        raise ValueError('training.best_metric must be flow_loss or total_loss')
    selection_window = int(training.get('best_window_steps', 100))
    log_every = int(training.get('log_every_steps', 100))
    checkpoint_every = int(training.get('checkpoint_every_steps', 5000))
    if min(steps, batch_size, selection_window, log_every, checkpoint_every) < 1 or workers < 0:
        raise ValueError('Invalid training counts')
    if not all(math.isfinite(v) and v > 0 for v in (lr, grad_clip)):
        raise ValueError('Invalid optimizer parameters')
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('lambda_force must be finite and nonnegative')
    device = torch.device(training.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    output_base = Path(cfg['output']['directory']).expanduser().resolve()
    # Force-dreaming lambda sweeps must never overwrite one another.
    if policy_config.force_dreaming:
        output_base = output_base / f'lambda_{weight:g}'
    root = output_base / f'seed_{args.seed}'
    # A true dry run must not initialize the dataset, train, or remove outputs.
    if getattr(args, 'dry_run', False):
        prepare_output(root, args.seed, args.overwrite, True)
        print(f'[Dry run] Output: {root}; steps={steps}; batch_size={batch_size}')
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dataset = dataset_from_config(cfg, policy_config)
    if len(dataset) < batch_size:
        raise ValueError('Dataset smaller than batch size')
    prepare_output(root, args.seed, args.overwrite, False)
    # Record effective lambda and all training settings for reproducibility.
    with (root / 'training_config.yaml').open('w', encoding='utf-8') as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False)
    model = FlowPolicy(policy_config)
    if policy_config.shared_image_encoder:
        assert model.left_image_encoder is model.right_image_encoder
        if policy_config.image_processing_method == 'dis':
            assert model.left_flow_encoder is model.left_image_encoder
            assert model.right_flow_encoder is model.left_image_encoder
    stats = fit_training_stats(model, dataset)
    write_stats(root / 'training_normalization_stats.json', stats)
    model = model.to(device).train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == 'cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_window = deque(maxlen=selection_window)
    best_score = float('inf')
    run = initialize_wandb(cfg, args.seed, root)
    start = time.perf_counter()
    interval = start
    seen = 0
    iterator = iter(loader)
    try:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            data = prepare_training_batch(batch, device, policy_config.force_dreaming,
                                          policy_config.image_processing_method)
            seen += data['state'].shape[0]
            optimizer.zero_grad(set_to_none=True)
            total, flow, force = model(
                data['state'], data['left'], data['right'], data['action'],
                left_flow=data.get('left_flow'), right_flow=data.get('right_flow'),
                future_ft=data.get('future_ft'), force_weight=weight,
                action_mask=data.get('action_valid'), force_mask=data.get('force_valid'))
            if not all(bool(torch.isfinite(x).all()) for x in (total, flow, force)):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip,
                                                  error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % log_every == 0 or step == steps:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                weighted = float(model.last_weighted_force.item())
                ratio = float(model.last_R_F.item())
                metrics = {'train/loss': float(total.detach().item()),
                    'train/flow_loss': float(flow.detach().item()),
                    'train/force_loss': float(force.detach().item()),
                    'loss/weighted_force': weighted, 'loss/R_F': ratio,
                    'train/lambda_force': weight, 'train/grad_norm': float(norm.item()),
                    'train/learning_rate': lr,
                    'train/samples_per_second': seen / max(now - interval, 1e-9),
                    'train/elapsed_seconds': now - start}
                print(f'step={step}/{steps} flow={metrics["train/flow_loss"]:.6f} '
                      f'force={metrics["train/force_loss"]:.6f} R_F={ratio:.6f} '
                      f'grad={metrics["train/grad_norm"]:.4f}', flush=True)
                if run is not None:
                    run.log(metrics, step=step)
                interval, seen = time.perf_counter(), 0
            # Observe each minibatch but select only fully saved checkpoints.
            score = float(flow.detach().item()) if best_metric == 'flow_loss' else float(total.detach().item())
            if not math.isfinite(score):
                raise FloatingPointError(f'Nonfinite selection loss at step {step}')
            loss_window.append(score)
            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(model, root, step)
                rolling_score = float(np.mean(loss_window))
                if rolling_score < best_score:
                    save_best_checkpoint(model, root, step, rolling_score,
                                         best_metric, selection_window)
                    best_score = rolling_score
                    if run is not None:
                        run.summary['best_step'] = step
                        run.summary['best_score'] = best_score
                        run.summary['best_metric'] = best_metric
                # Update last after each complete save, including interrupted runs.
                update_checkpoint_link(root, 'last', step)
        if run is not None:
            run.summary['completed_steps'] = steps
    finally:
        if run is not None:
            run.finish()


def evaluate(args):
    from .evaluate_figures import evaluate_with_figures
    evaluate_with_figures(args)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='flow_runner')
    subs = parser.add_subparsers(dest='command', required=True)
    training = subs.add_parser('train')
    training.add_argument('--config', required=True)
    training.add_argument('--seed', type=int, default=0)
    training.add_argument('--max-steps', type=int)
    training.add_argument('--lambda-force', type=float, default=None,
                          help='Override training.lambda_force for force dreaming')
    training.add_argument('--overwrite', action='store_true')
    training.add_argument('--dry-run', action='store_true')
    training.set_defaults(func=train)
    evaluation = subs.add_parser('evaluate')
    evaluation.add_argument('--config', required=True)
    evaluation.set_defaults(func=evaluate)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
