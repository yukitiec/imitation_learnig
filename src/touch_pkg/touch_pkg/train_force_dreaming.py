"""Force-dreaming ACT training with rolling ACT-loss best checkpoint selection.

The primary ACT loss selects among complete numbered checkpoints. Auxiliary
force loss remains part of optimization but not checkpoint ranking.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .best_dreaming import BestDreamingCheckpoint
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingACT
from .split_resolver import resolve, verify_lerobot_order

_ALLOWED_LAMBDAS = (0.001,0.002,0.003,0.004,0.005,0.006,0.007,0.008,0.009, 0.01, 0.05, 0.1)
Precision = Literal['fp32', 'bf16', 'fp16']


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    with resolved.open(encoding='utf-8') as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f'Configuration must be a mapping: {resolved}')
    return document


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f'{key} must be a mapping')
    return value


def positive_int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool):
        raise ValueError(f'{section}.{key} must be positive')
    try:
        result = int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{section}.{key} must be positive') from exc
    if result < 1:
        raise ValueError(f'{section}.{key} must be positive')
    return result


def positive_float(mapping: dict[str, Any], key: str, section: str) -> float:
    value = float(mapping.get(key, 0.0))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{section}.{key} must be finite and positive')
    return value


def parse_episode_names(ranges: Any) -> list[str]:
    """Retained for backwards compatibility with non-augmented experiments."""
    if not isinstance(ranges, list) or not ranges:
        raise ValueError('dataset.episode_ranges must be a non-empty list')
    names: list[str] = []
    used: set[int] = set()
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f'Episode range must be [first, last]: {value!r}')
        first, last = map(int, value)
        if first < 0 or last < first:
            raise ValueError(f'Invalid episode range: {value!r}')
        for index in range(first, last + 1):
            if index in used:
                raise ValueError(f'Episode {index} occurs in multiple ranges')
            used.add(index)
            names.append(f'episode_{index:06d}')
    return names


def stats_vector(stats: dict[str, Any], feature: str, field: str) -> Tensor:
    try:
        value = stats[feature][field]
    except (KeyError, TypeError) as exc:
        raise KeyError(f'Missing statistics: {feature}.{field}') from exc
    tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    if not torch.isfinite(tensor).all():
        raise ValueError(f'Non-finite statistics: {feature}.{field}')
    return tensor


def load_stats(root: Path) -> dict[str, Any]:
    path = root / 'meta' / 'stats.json'
    if not path.is_file():
        raise FileNotFoundError(path)
    stats = json.loads(path.read_text(encoding='utf-8'))
    if stats_vector(stats, 'observation.state', 'mean').numel() != 12:
        raise ValueError('Force dreaming requires 12D observation.state statistics')
    if stats_vector(stats, 'action', 'mean').numel() != 6:
        raise ValueError('Force dreaming requires 6D action statistics')
    return stats


def move_and_normalize_batch(batch: dict[str, Any], stats: dict[str, Any],
                             device: torch.device) -> tuple[dict[str, Any], Tensor, Tensor]:
    result = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
              for key, value in batch.items()}
    required = {'observation.state', 'action', 'action_is_pad', 'future_ft', 'future_ft_is_pad'}
    missing = sorted(required.difference(result))
    if missing:
        raise KeyError(f'Training batch missing keys: {missing}')
    state_mean = stats_vector(stats, 'observation.state', 'mean').to(device)
    state_std = stats_vector(stats, 'observation.state', 'std').clamp_min(1e-6).to(device)
    action_mean = stats_vector(stats, 'action', 'mean').to(device)
    action_std = stats_vector(stats, 'action', 'std').clamp_min(1e-6).to(device)
    result['observation.state'] = (result['observation.state'].float() - state_mean) / state_std
    result['action'] = (result['action'].float() - action_mean) / action_std
    future_ft = (result.pop('future_ft').float() - state_mean[-6:]) / state_std[-6:]
    future_pad = result.pop('future_ft_is_pad').bool()
    for name, value in (('observation.state', result['observation.state']),
                        ('action', result['action']), ('future_ft', future_ft)):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f'Non-finite normalized tensor: {name}')
    return result, future_ft, future_pad


def seed_everything(seed: int) -> None:
    if seed < 0:
        raise ValueError('seed must be non-negative')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_lambda(config_value: Any, override: float | None) -> float:
    value = float(config_value if override is None else override)
    if value not in _ALLOWED_LAMBDAS:
        raise ValueError(f'lambda_force must be one of {_ALLOWED_LAMBDAS}; got {value}')
    return value


def resolve_precision(training: dict[str, Any], override: str | None,
                      device: torch.device) -> Precision:
    requested = str(override or training.get('precision', 'bf16')).lower()
    if requested not in ('fp32', 'bf16', 'fp16'):
        raise ValueError('precision must be fp32, bf16, or fp16')
    if device.type != 'cuda':
        return 'fp32'
    if requested == 'bf16' and not torch.cuda.is_bf16_supported():
        print('[touch_pkg] BF16 unsupported; falling back to FP32', flush=True)
        return 'fp32'
    return requested  # type: ignore[return-value]


def autocast_settings(precision: Precision, device: torch.device) -> tuple[bool, torch.dtype]:
    if device.type != 'cuda' or precision == 'fp32':
        return False, torch.float32
    return True, torch.bfloat16 if precision == 'bf16' else torch.float16


def nonfinite_gradient_names(model: nn.Module) -> list[str]:
    return [name for name, parameter in model.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]


def resolve_output(output_root: Any, lambda_force: float, seed: int) -> Path:
    root = Path(output_root).expanduser().resolve()
    output = root / f'lambda_{lambda_force:g}' / f'seed_{seed}'
    if seed < 0 or root not in output.parents or output.name != f'seed_{seed}':
        raise ValueError(f'Unsafe output path: {output}')
    return output


def prepare_output(output: Path, overwrite: bool, dry_run: bool) -> None:
    if output.is_symlink():
        raise ValueError(f'Refusing symlinked output: {output}')
    if not output.exists():
        if not dry_run:
            output.mkdir(parents=True, exist_ok=False)
        return
    if dry_run:
        print(f'[touch_pkg] Dry run: preserving {output}')
        return
    if not overwrite:
        raise FileExistsError(f'Output exists: {output}; pass --overwrite')
    shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)


def save_checkpoint(output: Path, model: ForceDreamingACT,
                    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                    step: int, metadata: dict[str, Any]) -> None:
    """Save complete deployable ACT and force-head state before updating last."""
    checkpoint = output / 'checkpoints' / f'{step:06d}'
    checkpoint.mkdir(parents=True, exist_ok=False)
    model.act_policy.save_pretrained(checkpoint / 'pretrained_model')
    torch.save(model.force_head.state_dict(), checkpoint / 'force_dream_head.pt')
    torch.save(optimizer.state_dict(), checkpoint / 'optimizer.pt')
    torch.save(scaler.state_dict(), checkpoint / 'grad_scaler.pt')
    (checkpoint / 'force_dreaming.json').write_text(
        json.dumps({'step': step, **metadata}, indent=2) + '\n', encoding='utf-8')
    latest = output / 'checkpoints' / 'last'
    if latest.is_symlink() or latest.is_file():
        latest.unlink()
    elif latest.is_dir():
        shutil.rmtree(latest)
    latest.symlink_to(checkpoint.name, target_is_directory=True)


def resolve_training_episodes(config: dict[str, Any], converted_root: Path) -> list[str]:
    """Validate augmented lineage, prepared NPZs and exact LeRobot order."""
    names = resolve(config, split='train', require_prepared=True)
    return verify_lerobot_order(names, converted_root)


def train(config_path: str, seed: int, max_steps: int | None,
          lambda_force_override: float | None, precision_override: str | None,
          overwrite: bool, dry_run: bool) -> None:
    config = load_yaml(config_path)
    dataset_cfg = require_mapping(config, 'dataset')
    model_cfg = require_mapping(config, 'model')
    training_cfg = require_mapping(config, 'training')
    steps = int(max_steps) if max_steps is not None else positive_int(training_cfg, 'steps', 'training')
    if steps < 1:
        raise ValueError('steps must be positive')
    lambda_force = resolve_lambda(model_cfg.get('lambda_force'), lambda_force_override)
    horizon = positive_int(model_cfg, 'horizon', 'model')
    if int(model_cfg.get('force_dim', 6)) != 6:
        raise ValueError('model.force_dim must be 6')
    if bool(model_cfg.get('tactile_enabled', False)) or float(model_cfg.get('lambda_tactile', 0)) != 0:
        raise ValueError('Force-only Step 8 requires tactile_enabled=false and lambda_tactile=0')

    root = Path(dataset_cfg['root']).expanduser().resolve()
    prepared_root = Path(dataset_cfg['prepared_root']).expanduser().resolve()
    initial_policy = Path(model_cfg['initial_policy']).expanduser().resolve()
    for required in (root / 'meta' / 'info.json', root / 'meta' / 'stats.json', initial_policy):
        if not required.exists():
            raise FileNotFoundError(required)
    # Resolve augmented episodes before potentially deleting output directories.
    episode_names = resolve_training_episodes(config, root)
    device = torch.device(str(training_cfg.get('device', 'cuda')))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    precision = resolve_precision(training_cfg, precision_override, device)
    amp_enabled, amp_dtype = autocast_settings(precision, device)
    output = resolve_output(training_cfg['output_root'], lambda_force, seed)

    # Best selection is based on rolling primary ACT loss, not total/force loss.
    best_cfg = training_cfg.get('best_checkpoint', {})
    if not isinstance(best_cfg, dict):
        raise ValueError('training.best_checkpoint must be a mapping')
    best_enabled = best_cfg.get('enabled', True)
    if not isinstance(best_enabled, bool):
        raise ValueError('training.best_checkpoint.enabled must be boolean')
    if best_enabled and (best_cfg.get('metric', 'train_loss') != 'train_loss'
                         or best_cfg.get('selection_mode', 'min') != 'min'):
        raise ValueError('Best checkpoint supports metric=train_loss, selection_mode=min')
    best_window = positive_int({'best_window_steps': training_cfg.get('best_window_steps', 100)},
                               'best_window_steps', 'training')
    resolved = {'config': str(Path(config_path).expanduser().resolve()),
                'dataset_root': str(root), 'prepared_root': str(prepared_root),
                'initial_policy': str(initial_policy), 'lambda_force': lambda_force,
                'horizon': horizon, 'steps': steps, 'seed': seed,
                'output': str(output), 'device': str(device), 'precision': precision,
                'episode_names': episode_names, 'episode_count': len(episode_names),
                'best_checkpoint': {'enabled': best_enabled, 'metric': 'rolling_train_act_loss',
                                    'window_steps': best_window}}
    print(json.dumps(resolved, indent=2), flush=True)
    prepare_output(output, overwrite, dry_run)
    if dry_run:
        return
    seed_everything(seed)
    dataset = ForceDreamingDataset(str(dataset_cfg['repo_id']), root, prepared_root,
                                   horizon, float(dataset_cfg['fps']), episode_names)
    batch_size = positive_int(training_cfg, 'batch_size', 'training')
    workers = int(training_cfg.get('num_workers', 4))
    if workers < 0 or len(dataset) < batch_size:
        raise ValueError('Invalid workers or batch size exceeds dataset length')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == 'cuda', drop_last=True,
                        persistent_workers=workers > 0)
    stats = load_stats(root)
    from lerobot.policies.act.modeling_act import ACTPolicy
    policy = ACTPolicy.from_pretrained(initial_policy)
    model = ForceDreamingACT(policy, force_dim=6).to(device)
    model.train()
    if not model.act_policy.training or not model.act_policy.model.training:
        raise RuntimeError('ACT policy did not enter training mode')
    optimizer = torch.optim.AdamW(model.parameters(),
        lr=positive_float(training_cfg, 'learning_rate', 'training'),
        weight_decay=float(training_cfg.get('weight_decay', 1e-4)))
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16' and device.type == 'cuda')
    max_grad_norm = positive_float(training_cfg, 'max_grad_norm', 'training')
    log_every = positive_int(training_cfg, 'log_every_steps', 'training')
    checkpoint_every = positive_int(training_cfg, 'checkpoint_every_steps', 'training')
    best_tracker = BestDreamingCheckpoint(output, window=best_window) if best_enabled else None

    wandb_run = None
    if bool(training_cfg.get('wandb', False)):
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError('training.wandb=true requires wandb installed') from exc
        wandb_run = wandb.init(
            project=str(training_cfg.get('wandb_project', 'ur5e-force-dreaming-act')),
            name=f'lambda_{lambda_force:g}_seed_{seed}', dir=str(output),
            config={**resolved, 'wandb': True})
    iterator = iter(loader)
    try:
        for step in range(1, steps + 1):
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw_batch = next(iterator)
            batch, future_ft, future_pad = move_and_normalize_batch(raw_batch, stats, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                losses, _ = model(batch, future_ft, future_pad, lambda_force)
            if not all(bool(torch.isfinite(value).all()) for value in
                       (losses.total, losses.act, losses.force, losses.weighted_force, losses.R_F)):
                raise FloatingPointError(f'Non-finite loss at step {step}')
            scaler.scale(losses.total).backward()
            scaler.unscale_(optimizer)
            bad = nonfinite_gradient_names(model)
            if bad:
                raise FloatingPointError(f'Non-finite gradients at step {step}: {bad[:20]}')
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if not bool(torch.isfinite(gradient_norm)):
                raise FloatingPointError(f'Non-finite gradient norm at step {step}')
            scaler.step(optimizer)
            scaler.update()

            # Observe each step, but select only AFTER saving a full checkpoint.
            if best_tracker is not None:
                best_tracker.observe(float(losses.act.detach().item()))
            if step == 1 or step % log_every == 0:
                print(f'step={step} total={losses.total.item():.6f} '
                      f'act={losses.act.item():.6f} force={losses.force.item():.6f} '
                      f'weighted_force={losses.weighted_force.item():.6f} '
                      f'R_F={losses.R_F.item():.6f} '
                      f'lambda_force={lambda_force:g} precision={precision} '
                      f'grad_norm={float(gradient_norm):.6f} '
                      f'valid_force_elements={losses.valid_force_elements}', flush=True)
            if wandb_run is not None and (step == 1 or step % log_every == 0 or step == steps):
                wandb_run.log({
                    'loss/total': float(losses.total.detach().item()),
                    'loss/act': float(losses.act.detach().item()),
                    'loss/force': float(losses.force.detach().item()),
                    'loss/weighted_force': float(losses.weighted_force.detach().item()),
                    'loss/R_F': float(losses.R_F.detach().item()),
                    'train/grad_norm': float(gradient_norm),
                    'train/lambda_force': float(lambda_force),
                    'train/valid_force_elements': losses.valid_force_elements,
                }, step=step)
            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(output, model, optimizer, scaler, step, resolved)
                if best_tracker is not None and best_tracker.consider(step):
                    if wandb_run is not None:
                        wandb_run.summary['best_step'] = best_tracker.step
                        wandb_run.summary['best_train_act_loss'] = best_tracker.best
    finally:
        model.close()
        if wandb_run is not None:
            wandb_run.finish()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner dream-train')
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--lambda-force', type=float, choices=_ALLOWED_LAMBDAS)
    parser.add_argument('--precision', choices=('fp32', 'bf16', 'fp16'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    train(args.config, args.seed, args.max_steps, args.lambda_force,
          args.precision, args.overwrite, args.dry_run)


if __name__ == '__main__':
    main()
