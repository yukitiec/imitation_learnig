"""Flow training with optional DIS inputs and force-loss ratio diagnostics."""
from __future__ import annotations
import argparse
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
    with Path(path).open(encoding='utf-8') as stream:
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
    missing = [k for k in keys if k not in batch]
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


def save_checkpoint(model, root, step):
    destination = root / 'checkpoints' / f'{step:06d}' / 'pretrained_model'
    destination.mkdir(parents=True, exist_ok=False)
    model.save(destination)
    print(f'[Checkpoint] {destination}', flush=True)


def save_best_checkpoint(model, root: Path, step: int, score: float, metric: str) -> None:
    """Save the lowest observed training metric as best (not validation-best).

    Write to a temporary sibling, then replace the prior best checkpoint.
    This avoids treating a partially written checkpoint as complete.
    """
    if not math.isfinite(score):
        raise ValueError('Best checkpoint score must be finite')
    best_root = root / 'checkpoints' / 'best'
    temporary = root / 'checkpoints' / 'best_pending'
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    model.save(temporary / 'pretrained_model')
    (temporary / 'best_metric.json').write_text(json.dumps({
        'step': step, 'metric': metric, 'score': score,
        'selection_source': 'training_minibatch',
        'warning': 'Not a validation-selected checkpoint',
    }, indent=2) + '\n', encoding='utf-8')
    if best_root.exists():
        shutil.rmtree(best_root)
    os.replace(temporary, best_root)
    print(f'[Best] step={step} {metric}={score:.6f}', flush=True)


def train(args):
    cfg = read_config(args.config)
    policy_config = policy_from_config(cfg)
    training = cfg['training']
    steps = int(args.max_steps if args.max_steps is not None else training['steps'])
    batch_size = int(training.get('batch_size', 16))
    workers = int(training.get('num_workers', 2))
    lr = float(training.get('lr', 1e-4))
    # CLI override takes precedence over YAML, without changing the YAML file.
    weight = float(args.lambda_force if args.lambda_force is not None else
                   training.get('lambda_force', 0.001 if policy_config.force_dreaming else 0.0))
    if args.lambda_force is not None and not policy_config.force_dreaming:
        raise ValueError('--lambda-force requires policy.force_dreaming=true')
    # Record the effective value in the run-specific configuration and W&B.
    cfg['training']['lambda_force'] = weight
    grad_clip = float(training.get('grad_clip_norm', 1.0))
    # Without a validation loader, "best" is selected using training minibatch
    # loss only. For force dreaming, prefer the primary flow loss so the
    # auxiliary force objective cannot select a worse action policy.
    best_metric = str(training.get('best_metric', 'flow_loss'))
    if best_metric not in ('flow_loss', 'total_loss'):
        raise ValueError('training.best_metric must be flow_loss or total_loss')
    best_score = float('inf')
    best_step = None
    log_every = int(training.get('log_every_steps', 100))
    checkpoint_every = int(training.get('checkpoint_every_steps', 5000))
    if min(steps, batch_size, log_every, checkpoint_every) < 1 or workers < 0:
        raise ValueError('Invalid training counts')
    if not all(math.isfinite(v) and v > 0 for v in (lr, grad_clip)):
        raise ValueError('Invalid optimizer parameters')
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('lambda_force must be finite and nonnegative')
    device = torch.device(training.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dataset = dataset_from_config(cfg, policy_config)
    if len(dataset) < batch_size:
        raise ValueError('Dataset smaller than batch size')
    output_base = Path(cfg['output']['directory']).expanduser().resolve()
    # Distinct lambda values must never overwrite one another.
    if policy_config.force_dreaming:
        output_base = output_base / f'lambda_{weight:g}'
    root = output_base / f'seed_{args.seed}'
    if root.exists():
        if not args.overwrite:
            raise FileExistsError(f'{root} exists; use --overwrite')
        if root.is_symlink() or root.name != f'seed_{args.seed}':
            raise ValueError('Unsafe output directory')
        shutil.rmtree(root)
    root.mkdir(parents=True)
    # Save the effective configuration, including the CLI lambda override.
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
    run = initialize_wandb(cfg, args.seed, root)
    start = time.perf_counter(); interval = start; seen = 0; iterator = iter(loader)
    try:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader); batch = next(iterator)
            data = prepare_training_batch(batch, device, policy_config.force_dreaming,
                                          policy_config.image_processing_method)
            seen += data['state'].shape[0]
            optimizer.zero_grad(set_to_none=True)
            total, flow, force = model(data['state'], data['left'], data['right'], data['action'],
                left_flow=data.get('left_flow'), right_flow=data.get('right_flow'),
                future_ft=data.get('future_ft'), force_weight=weight,
                action_mask=data.get('action_valid'), force_mask=data.get('force_valid'))
            if not torch.isfinite(total):
                raise FloatingPointError(f'Non-finite loss at step {step}')
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % log_every == 0 or step == steps:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                weighted = float(model.last_weighted_force.item())
                ratio = float(model.last_R_F.item())
                metrics = {'train/loss': float(total.detach().item()),
                    'train/flow_loss': float(flow.item()), 'train/force_loss': float(force.item()),
                    'loss/weighted_force': weighted, 'loss/R_F': ratio,
                    'train/lambda_force': weight, 'train/grad_norm': float(norm.item()),
                    'train/learning_rate': lr, 'train/samples_per_second': seen / max(now-interval, 1e-9),
                    'train/elapsed_seconds': now-start}
                print(f'step={step}/{steps} flow={metrics["train/flow_loss"]:.6f} '
                      f'force={metrics["train/force_loss"]:.6f} R_F={ratio:.6f} '
                      f'grad={metrics["train/grad_norm"]:.4f}', flush=True)
                if run is not None:
                    run.log(metrics, step=step)
                interval = time.perf_counter(); seen = 0
            # Compare every step, not only periodic checkpoint steps.
            score = float(flow.item()) if best_metric == 'flow_loss' else float(total.detach().item())
            if math.isfinite(score) and score < best_score:
                best_score, best_step = score, step
                save_best_checkpoint(model, root, step, score, best_metric)
                if run is not None:
                    run.summary['best_step'] = best_step
                    run.summary['best_score'] = best_score
                    run.summary['best_metric'] = best_metric
            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(model, root, step)
        last = root / 'checkpoints' / 'last' / 'pretrained_model'
        last.mkdir(parents=True, exist_ok=True)
        model.save(last)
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
    training.set_defaults(func=train)
    evaluation = subs.add_parser('evaluate')
    evaluation.add_argument('--config', required=True)
    evaluation.set_defaults(func=evaluate)
    args = parser.parse_args(argv)
    args.func(args)

if __name__ == '__main__':
    main()
