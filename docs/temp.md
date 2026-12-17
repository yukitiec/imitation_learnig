## Incorporate optical flow images to touch_pkg too.
- model formulation and dataset handling should be changed properly.
- For now, I focus on steps from data preparation, convertion and training the model.
- The packages to revise are `touch_pkg`, `diffusion_pkg` and `flow_pkg`.
- First, I will move on to touch_pkg which include force/torque to the dataset.
- Please make sure that the image encoder is shared between raw image and optical-flow image.
	- this should be optional in yaml file.
- Please fully refactor the implementations only if updates are necessary to accomodate the optical flow images and data augmentation. Data augmentation may be okay because I have refactored the implementation. However, please check it again.

## `/src/touch_pkg/config/step7_force_act.yaml`
```yaml
phase: 4
step: 7
method: force_conditioned_act

force_torque:
  dimension: 6
  frame: tool
  # Average the first 10 unloaded, stationary sensor samples.
  calibration_samples: 10
  # Use 1.0 initially unless the deployment buffer implements the identical
  # stateful filter used during offline preprocessing.
  low_pass_alpha: 0.9 # EMA for force measurement
  clip_force_newton: 200.0 # force maximum value : 200 N
  clip_torque_newton_meter: 20.0 #torque maximum value : 20 N*m
  standardization_epsilon: 1.0e-6

dataset:
  raw_root: /workspace/datasets/raw
  prepared_root: /workspace/datasets/touch_step7
  state_features:
    - observation.q_robot
    - observation.ft
  output_state_feature: observation.state

  # F/T remains in calibrated physical units in the prepared dataset.
  # LeRobot ACT applies per-dimension MEAN_STD normalization once.
  normalization_owner: lerobot_act
  prestandardize_force_torque: false
  
  action_feature: action
  minimum_episodes: 2

policy:
  type: act
  implementation: act_pkg
  # chunksize, horizon describes how far the policy predicts into the future.
  # n_action_steps describes how many predicted actions are actually executed before switching to another prediction.
  # This is conceptually similar to receding-horizon model predictive control.
  chunk_size: 30 # 0.5 s for dynamic task.
  execution_horizon: 8 # execute 0.133-sec action
  output_dir: /workspace/outputs/touch/step7_force_act

# Step 8 placeholders. They remain disabled for Step 7.
touch_dreaming:
  enabled: false
  force_prediction_weight: 0.0
  tactile_latent_prediction_weight: 0.0
```

## `src/touch_pkg/config/train_force_act.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train

policy:
  type: act
  chunk_size: 30 # effective horizon in CVAE training
  execution_horizon: 8 # actually executed horizon : 0.133 seconds

training:
  batch_size: 16
  steps: 10000
  log_every_steps: 1000
  checkpoint_every_steps: 5000
  device: cuda
  precision: fp16
  wandb: true # register log to wandb

output:
  directory: /workspace/outputs/touch/step7_force_act
  job_name: ur5e_batting_force_act
  push_to_hub: false

```

## `/src/touch_pkg/config/step8_force_dreaming.yaml` : I have collected 100 episodes for training and 24 episodes for valiataion.
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train

  raw_root: /workspace/datasets/raw
  prepared_root: /workspace/datasets/touch_step7

  split_config: /workspace/src/touch_pkg/config/dataset_force_act.yaml

  # include augmented data.
  include_augmented_training: true

  fps: 60
  episode_ranges: [[1, 100]]

model:
  # Start from the successfully trained Step 7 force-conditioned ACT policy.
  initial_policy: /workspace/outputs/touch/step7_force_act/seed_0/checkpoints/last/pretrained_model
  horizon: 30 # actin chunk horizon
  execution_horizon: 8 # actually executed horizon : 0.133 seconds
  force_dim: 6 
  lambda_force: 0.001 # smaller than 0.01 is better.
  tactile_enabled: false # tactile sensor is not used, so remove from the original HTD.
  lambda_tactile: 0.0 # no tactile information is used.

training:
  output_root: /workspace/outputs/touch/step8_force_dreaming
  device: cuda
  batch_size: 8
  num_workers: 4
  steps: 10000
  learning_rate: 0.00001 # if grad norm is over 10-> 0.00001 to 0.000005
  weight_decay: 0.0001
  max_grad_norm: 15.0
  precision: bf16 # BF16 avoids the narrow FP16 exponent range.
  log_every_steps: 1000
  checkpoint_every_steps: 5000
  wandb: true # register log to wandb

```

## `/src/touch_pkg/config/dataset_force_act.yaml` : I have collected 100 episodes for training and 24 episodes for valiataion.
```yaml
dataset:
  raw_root: /workspace/datasets/raw
  prepared_root: /workspace/datasets/touch_step7
  fps: 60
  image_size: [512, 512]
  summary: /workspace/datasets/lerobot/force_conversion_summary.json

  # Automatically include ACT-generated training augmentations.
  include_augmented_training: true

  splits:
    train:
      repo_id: local/ur5e_batting_force_train
      output_root: /workspace/datasets/lerobot/ur5e_batting_force_train
      ranges: [[1, 100]]
    validation:
      repo_id: local/ur5e_batting_force_validation
      output_root: /workspace/datasets/lerobot/ur5e_batting_force_validation
      ranges: [[101, 124]]

```

## `/src/touch_pkg/touch_pkg/step7_config.py`
```python
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from .force import ForceTorqueSpec


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one YAML configuration as a mapping.

    The returned dictionary is intentionally not mutated by validation.
    """

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {resolved}")

    with resolved.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)

    if value is None:
        raise ValueError(f"Configuration file is empty: {resolved}")
    if not isinstance(value, dict):
        raise ValueError(
            f"Configuration must contain a top-level mapping: {resolved}; "
            f"got {type(value).__name__}"
        )
    return value


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a YAML mapping")
    return value


def _positive_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric; got {value!r}") from error
    if parsed <= 0.0:
        raise ValueError(f"{name} must be positive; got {parsed}")
    return parsed


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer; got boolean {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an integer; got {value!r}") from error
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1; got {parsed}")
    return parsed


def build_force_torque_spec(value: Any) -> ForceTorqueSpec:
    """Construct ForceTorqueSpec without requiring a from_mapping method.

    This keeps configuration parsing in config.py and the numerical processing
    implementation in force.py. It is compatible with the fully reimplemented
    dataclass whose public fields are calibration_samples, low_pass_alpha,
    clip_force_newton, and clip_torque_newton_meter.
    """

    force_config = _mapping(value, "force_torque")

    dimension = _positive_int(force_config.get("dimension", 6), "force_torque.dimension")
    if dimension != 6:
        raise ValueError(
            "force_torque.dimension must be 6 for [fx, fy, fz, tx, ty, tz]; "
            f"got {dimension}"
        )

    frame = str(force_config.get("frame", "tool")).strip()
    if not frame:
        raise ValueError("force_torque.frame must be a non-empty string")

    calibration_samples = _positive_int(
        force_config.get("calibration_samples", 10),
        "force_torque.calibration_samples",
    )
    low_pass_alpha = _positive_float(
        force_config.get("low_pass_alpha", 1.0),
        "force_torque.low_pass_alpha",
    )
    if low_pass_alpha > 1.0:
        raise ValueError(
            "force_torque.low_pass_alpha must lie in (0, 1]; "
            f"got {low_pass_alpha}"
        )

    clip_force = _positive_float(
        force_config.get("clip_force_newton", 200.0),
        "force_torque.clip_force_newton",
    )
    clip_torque = _positive_float(
        force_config.get("clip_torque_newton_meter", 20.0),
        "force_torque.clip_torque_newton_meter",
    )

    # The current ForceTorqueSpec intentionally contains only parameters used by
    # preprocessing. dimension and frame remain validated configuration metadata.
    return ForceTorqueSpec(
        calibration_samples=calibration_samples,
        low_pass_alpha=low_pass_alpha,
        clip_force_newton=clip_force,
        clip_torque_newton_meter=clip_torque,
    )


def validate_step7_config(value: dict[str, Any]) -> ForceTorqueSpec:
    """Validate the complete force-conditioned ACT Step 7 contract."""

    phase = value.get("phase")
    step = value.get("step")
    if phase != 4 or step != 7:
        raise ValueError(
            f"Configuration must declare phase: 4 and step: 7; got phase={phase!r}, step={step!r}"
        )

    policy = _mapping(value.get("policy"), "policy")
    if policy.get("type") != "act":
        raise ValueError(
            f"Step 7 supports policy.type: act; got {policy.get('type')!r}"
        )

    dataset = _mapping(value.get("dataset"), "dataset")
    state_features = dataset.get("state_features")
    expected_features = ["observation.q_robot", "observation.ft"]
    if state_features != expected_features:
        raise ValueError(
            "dataset.state_features must be exactly "
            f"{expected_features} in that order; got {state_features!r}"
        )

    output_feature = dataset.get("output_state_feature", "observation.state")
    if output_feature != "observation.state":
        raise ValueError(
            "dataset.output_state_feature must be 'observation.state'; "
            f"got {output_feature!r}"
        )

    prestandardize = dataset.get("prestandardize_force_torque", False)
    if prestandardize is not False:
        raise ValueError(
            "dataset.prestandardize_force_torque must be false because LeRobot ACT "
            "applies MEAN_STD normalization to observation.state"
        )

    normalization_owner = dataset.get("normalization_owner", "lerobot_act")
    if normalization_owner != "lerobot_act":
        raise ValueError(
            "dataset.normalization_owner must be 'lerobot_act'; "
            f"got {normalization_owner!r}"
        )

    return build_force_torque_spec(value.get("force_torque"))

```

## `/src/touch_pkg/touch_pkg/train_force_dreaming.py`
```python
"""Step 8 ACT force dreaming with manifest-resolved augmented training episodes."""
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
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingACT
from .split_resolver import resolve, verify_lerobot_order

_ALLOWED_LAMBDAS = (0.001, 0.01, 0.05, 0.1)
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
    value = int(mapping.get(key, 0))
    if value < 1:
        raise ValueError(f'{section}.{key} must be positive')
    return value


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
    result['observation.state'] = (result['observation.state'].float()-state_mean)/state_std
    result['action'] = (result['action'].float()-action_mean)/action_std
    future_ft = (result.pop('future_ft').float()-state_mean[-6:])/state_std[-6:]
    future_pad = result.pop('future_ft_is_pad').bool()
    for name, value in [('observation.state', result['observation.state']),
                        ('action', result['action']), ('future_ft', future_ft)]:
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
    if root not in output.parents or not output.name.startswith('seed_'):
        raise ValueError(f'Unsafe output path: {output}')
    return output


def prepare_output(output: Path, overwrite: bool, dry_run: bool) -> None:
    if not output.exists():
        if not dry_run:
            output.mkdir(parents=True, exist_ok=False)
        return
    if dry_run:
        print(f'[touch_pkg] Dry run: preserving {output}')
        return
    if not overwrite:
        raise FileExistsError(f'Output exists: {output}; pass --overwrite')
    if output.is_symlink():
        raise ValueError(f'Refusing to remove symlinked output: {output}')
    shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)


def save_checkpoint(output: Path, model: ForceDreamingACT,
                    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                    step: int, metadata: dict[str, Any]) -> None:
    checkpoint = output / 'checkpoints' / f'{step:06d}'
    checkpoint.mkdir(parents=True, exist_ok=False)
    model.act_policy.save_pretrained(checkpoint / 'pretrained_model')
    torch.save(model.force_head.state_dict(), checkpoint / 'force_dream_head.pt')
    torch.save(optimizer.state_dict(), checkpoint / 'optimizer.pt')
    torch.save(scaler.state_dict(), checkpoint / 'grad_scaler.pt')
    (checkpoint / 'force_dreaming.json').write_text(
        json.dumps({'step': step, **metadata}, indent=2)+'\n', encoding='utf-8')
    latest = output / 'checkpoints' / 'last'
    if latest.is_symlink() or latest.is_file():
        latest.unlink()
    elif latest.is_dir():
        shutil.rmtree(latest)
    latest.symlink_to(checkpoint.name, target_is_directory=True)


def resolve_training_episodes(config: dict[str, Any], converted_root: Path) -> list[str]:
    """Validate augmented lineage, prepared NPZs and exact LeRobot episode order."""
    names = resolve(config, split='train', require_prepared=True)
    return verify_lerobot_order(names, converted_root)


def train(config_path: str, seed: int, max_steps: int | None,
          lambda_force_override: float | None, precision_override: str | None,
          overwrite: bool, dry_run: bool) -> None:
    config = load_yaml(config_path)
    dataset_cfg = require_mapping(config, 'dataset')
    model_cfg = require_mapping(config, 'model')
    training_cfg = require_mapping(config, 'training')
    steps = int(max_steps if max_steps is not None else positive_int(training_cfg, 'steps', 'training'))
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
    for required in (root/'meta'/'info.json', root/'meta'/'stats.json', initial_policy):
        if not required.exists():
            raise FileNotFoundError(required)
    # Resolve BEFORE output deletion, even for --dry-run.
    episode_names = resolve_training_episodes(config, root)
    device = torch.device(str(training_cfg.get('device', 'cuda')))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    precision = resolve_precision(training_cfg, precision_override, device)
    amp_enabled, amp_dtype = autocast_settings(precision, device)
    output = resolve_output(training_cfg['output_root'], lambda_force, seed)
    resolved = {'config': str(Path(config_path).expanduser().resolve()),
                'dataset_root': str(root), 'prepared_root': str(prepared_root),
                'initial_policy': str(initial_policy), 'lambda_force': lambda_force,
                'horizon': horizon, 'steps': steps, 'seed': seed,
                'output': str(output), 'device': str(device), 'precision': precision,
                'episode_names': episode_names, 'episode_count': len(episode_names)}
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
    iterator = iter(loader)
    try:
        for step in range(1, steps+1):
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
                       (losses.total, losses.act, losses.force)):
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
            if step == 1 or step % log_every == 0:
                print(f'step={step} total={losses.total.item():.6f} '
                      f'act={losses.act.item():.6f} force={losses.force.item():.6f} '
                      f'lambda_force={lambda_force:g} precision={precision} '
                      f'grad_norm={float(gradient_norm):.6f} '
                      f'valid_force_elements={losses.valid_force_elements}', flush=True)
            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(output, model, optimizer, scaler, step, resolved)
    finally:
        model.close()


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
```

## `/src/touch_pkg/touch_pkg/train_force_act.py`
```python
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any
import yaml
from .step7_config import load_yaml, validate_step7_config


def set_steps(document: dict[str, Any], value: int) -> None:
    training = document.get("training")
    if not isinstance(training, dict) or "steps" not in training:
        raise ValueError("train_force_act.yaml must contain training.steps")
    training["steps"] = value


def verify_force_dataset(config: dict[str, Any]) -> None:
    dataset = config.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("train_force_act.yaml must contain dataset mapping")
    root = Path(dataset.get("root", "")).expanduser().resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Force LeRobot dataset is missing: {info_path}")
    import json
    info = json.loads(info_path.read_text(encoding="utf-8"))
    shape = info.get("features", {}).get("observation.state", {}).get("shape")
    if shape != [12]:
        raise ValueError(f"Expected force observation.state [12], got {shape!r} in {info_path}")


def materialize_act_config(force_config: dict[str, Any], seed: int, maximum_steps: int | None) -> tuple[Path, tempfile.TemporaryDirectory[str]]:
    document = yaml.safe_load(yaml.safe_dump(force_config))
    if maximum_steps is not None:
        if maximum_steps < 1:
            raise ValueError("--max-steps must be positive")
        set_steps(document, maximum_steps)
        print(f"[touch_pkg] Smoke-test override: training.steps={maximum_steps}")
    output = document.setdefault("output", {})
    if not isinstance(output, dict):
        raise ValueError("output must be a mapping")
    output.setdefault("directory", "/workspace/outputs/touch/step7_force_act")
    output.setdefault("job_name", "ur5e_batting_force_act")
    output.setdefault("push_to_hub", False)

    policy = document.setdefault("policy", {})
    if "n_action_steps" in policy and "execution_horizon" not in policy:
        policy["execution_horizon"] = policy.pop("n_action_steps")

    training = document.setdefault("training", {})
    training.setdefault("seed", seed)
    training.setdefault("precision", "fp16" if training.pop("use_amp", True) else "fp32")
    training.setdefault("wandb", False)

    temporary = tempfile.TemporaryDirectory(prefix="touch_force_act_")
    path = Path(temporary.name) / "train_act.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path, temporary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="touch_runner train")
    parser.add_argument("--config", required=True, help="Step 7 force preprocessing config")
    parser.add_argument("--act-config", required=True, help="Force-specific training YAML")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    validate_step7_config(load_yaml(args.config))
    force_train = load_yaml(args.act_config)
    verify_force_dataset(force_train)
    materialized, temporary = materialize_act_config(force_train, args.seed, args.max_steps)

    os.environ.update(
        TOUCH_PKG_PHASE="4",
        TOUCH_PKG_STEP="7",
        TOUCH_PKG_STATE_LAYOUT="q_robot,fx,fy,fz,tx,ty,tz",
        TOUCH_PKG_NORMALIZATION_OWNER="lerobot_act",
    )
    from act_pkg.train_act import main as train_act_main
    delegated = ["--config", str(materialized), "--seed", str(args.seed)]
    if args.dry_run:
        delegated.append("--dry-run")
    if args.overwrite:
        delegated.append("--overwrite")
    try:
        train_act_main(delegated)
    finally:
        temporary.cleanup()


if __name__ == "__main__":
    main()

```

## `/src/touch_pkg/touch_pkg/split_resolver.py`
```python
"""Single source of truth for ACT-generated augmentation in Touch steps 7/8."""
from __future__ import annotations
import json
import re
from pathlib import Path

PATTERN = re.compile(r'^episode_(\d+)$')


def expand(ranges):
    result = set()
    for pair in ranges:
        if len(pair) != 2:
            raise ValueError(f'Invalid episode range {pair}')
        lo, hi = map(int, pair)
        if lo < 0 or hi < lo:
            raise ValueError(f'Invalid episode range {pair}')
        result.update(range(lo, hi + 1))
    return result


def resolve(config, *, split='train', require_prepared=True):
    """Return sorted raw episode names, including validated augmented training copies.

    Accepts step7 converter config (dataset.splits) or step8 config
    (dataset.episode_ranges plus optional dataset.split_config).
    """
    data = config['dataset']
    splits = data.get('splits')
    if splits is None:
        # Step 8 may refer to the Step 7 split YAML for validation provenance.
        split_path = data.get('split_config')
        if not split_path:
            raise ValueError('Step 8 requires dataset.split_config pointing to dataset_force_act.yaml')
        import yaml
        with Path(split_path).open(encoding='utf-8') as stream:
            split_config = yaml.safe_load(stream)['dataset']
        splits = split_config['splits']
        data = {**split_config, **data}
        if 'include_augmented_training' not in data:
            data = {**data, 'include_augmented_training': split_config.get('include_augmented_training', False)}
    train = expand(splits['train']['ranges'])
    validation = expand(splits['validation']['ranges'])
    if train & validation:
        raise ValueError('Train/validation episode overlap')
    chosen = set(train if split == 'train' else validation)
    if split == 'train' and data.get('include_augmented_training', False):
        root = Path(data['raw_root']).expanduser()
        manifest_path = root / 'augmentation_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        sources = set()
        for name in manifest['training_source_episodes']:
            match = PATTERN.fullmatch(name)
            if match is None:
                raise ValueError(f'Invalid augmentation source {name}')
            sources.add(int(match.group(1)))
        if not sources or not sources <= train or sources & validation:
            raise ValueError('Augmentation sources do not match training split')
        augmented = [int(i) for i in manifest['augmented_episode_indices']]
        if len(set(augmented)) != len(augmented):
            raise ValueError('Duplicate augmented indices')
        if set(augmented) & (train | validation):
            raise ValueError('Augmented IDs overlap original splits')
        for index in augmented:
            name = f'episode_{index:06d}'
            info = json.loads((root / name / 'augmentation.json').read_text(encoding='utf-8'))
            if info.get('source_episode') not in manifest['training_source_episodes']:
                raise ValueError(f'Invalid lineage for {name}')
            chosen.add(index)
    root = Path(data['raw_root']).expanduser()
    prepared = Path(data['prepared_root']).expanduser()
    names = [f'episode_{i:06d}' for i in sorted(chosen)]
    for name in names:
        if not (root / name / 'data.csv').is_file():
            raise FileNotFoundError(root / name / 'data.csv')
        if require_prepared and not (prepared / f'{name}.npz').is_file():
            raise FileNotFoundError(prepared / f'{name}.npz')
    return names


def verify_lerobot_order(names, converted_root):
    """Require explicit source order from conversion report to avoid F/T misalignment."""
    path = Path(converted_root) / 'conversion_report.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing conversion report for episode order: {path}')
    report = json.loads(path.read_text(encoding='utf-8'))
    entries = report.get('episodes', [])
    ordered = [entry.get('episode', entry.get('name')) for entry in entries]
    if ordered != names:
        raise ValueError(f'LeRobot episode order mismatch. Converted: {ordered}; resolved: {names}')
    info = json.loads((Path(converted_root) / 'meta' / 'info.json').read_text(encoding='utf-8'))
    if int(info['total_episodes']) != len(names):
        raise ValueError('LeRobot episode count mismatch')
    return names

```

## `/src/touch_pkg/touch_pkg/prepare_force.py`
```python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .step7_config import load_yaml, validate_step7_config
from .dataset_validator import episode_arrays
from .force import concatenate_state, process_ft


def prepare(
    config_path: str, raw_root: str, output_root: str, overwrite: bool = False
) -> None:
    spec = validate_step7_config(load_yaml(config_path))
    root = Path(raw_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    episodes = sorted(path for path in root.glob("episode_*") if path.is_dir())
    if len(episodes) < 2:
        raise ValueError("At least two episodes are required")

    items = []
    for episode_dir in episodes:
        q_robot, raw_ft, action, source_row_indices, metadata = episode_arrays(episode_dir)
        calibrated_ft, bias = process_ft(raw_ft, spec)
        state = concatenate_state(q_robot, calibrated_ft)
        if not (len(state) == len(action) == len(source_row_indices)):
            raise ValueError(f"{episode_dir}: aligned array lengths differ")

        target = output / f"{episode_dir.name}.npz"
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} exists; pass --overwrite")
        np.savez_compressed(
            target,
            observation_state=state.astype(np.float32),
            observation_q_robot=q_robot.astype(np.float32),
            observation_ft=calibrated_ft.astype(np.float32),
            action=action.astype(np.float32),
            ft_bias=bias.astype(np.float32),
            source_row_indices=source_row_indices.astype(np.int64),
        )
        items.append(
            {
                "episode": episode_dir.name,
                "frames": len(state),
                "source_row_indices_first": int(source_row_indices[0]),
                "source_row_indices_last": int(source_row_indices[-1]),
                "ft_bias": bias.tolist(),
                **metadata,
            }
        )

    manifest = {
        "schema_version": 4,
        "phase": 4,
        "step": 7,
        "normalization": {
            "offline_standardization_applied": False,
            "owner": "LeRobot ACT",
            "mode": "MEAN_STD",
        },
        "alignment": {
            "index_name": "source_row_indices",
            "index_base": 0,
            "meaning": "Original zero-based data.csv data-row index before filtering",
        },
        "episodes": items,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    prepare(args.config, args.raw_root, args.output_root, args.overwrite)


if __name__ == "__main__":
    main()

```

## `/src/touch_pkg/touch_pkg/force_dreaming_model.py`
```python
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ForceDreamingLoss:
    total: Tensor
    act: Tensor
    force: Tensor
    valid_force_elements: int


class ForceDreamingACT(nn.Module):
    """ACT plus a training-only future-wrench head.

	ACT decoder tokens
	├── action_head → action chunk
	└── force_head  → future F/T chunk

    A forward-pre-hook captures the ACT decoder tokens immediately before the
    standard action head. The force head therefore reads the same shared decoder
    representation as the action head. Gradients from the auxiliary force loss
    update both the force head and ACT's shared visual/transformer trunk.

	force loss
	→ force head
	→ shared decoder tokens
	→ transformer decoder
	→ transformer encoder and visual/state representation

    At deployment, use ``act_policy`` alone. The hook and force head are not
    needed for action inference.
    """

    def __init__(self, act_policy: nn.Module, force_dim: int = 6) -> None:
        super().__init__()
        self.act_policy = act_policy
        action_head = getattr(getattr(act_policy, "model", None), "action_head", None)
        if not isinstance(action_head, nn.Linear):
            raise TypeError("ACT policy must expose model.action_head as nn.Linear")
        self.force_head = nn.Sequential(
            nn.LayerNorm(action_head.in_features),
            nn.Linear(action_head.in_features, action_head.in_features),
            nn.GELU(),
            nn.Linear(action_head.in_features, force_dim),
        )
        self._decoder_tokens: Tensor | None = None
        self._hook = action_head.register_forward_pre_hook(self._capture_action_head_input)

    def _capture_action_head_input(self, module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        if len(inputs) != 1 or inputs[0].ndim != 3:
            raise RuntimeError("Unexpected ACT action-head input")
        self._decoder_tokens = inputs[0]

    def close(self) -> None:
        self._hook.remove()

    def forward(
        self,
        batch: dict[str, Tensor],
        future_ft: Tensor,
        future_ft_is_pad: Tensor,
        lambda_force: float,
    ) -> tuple[ForceDreamingLoss, Tensor]:
        self._decoder_tokens = None
        act_loss, act_metrics = self.act_policy(batch)
        if self._decoder_tokens is None:
            raise RuntimeError("ACT decoder-token hook did not run")

        predicted_ft = self.force_head(self._decoder_tokens)
        horizon = min(predicted_ft.shape[1], future_ft.shape[1])
        predicted_ft = predicted_ft[:, :horizon]
        target = future_ft[:, :horizon]
        pad = future_ft_is_pad[:, :horizon]
        element_loss = F.smooth_l1_loss(predicted_ft, target, reduction="none")
        valid = (~pad).unsqueeze(-1).expand_as(element_loss)
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            force_loss = element_loss.sum() * 0.0
        else:
            force_loss = (element_loss * valid).sum() / valid.sum()
        total = act_loss + float(lambda_force) * force_loss
        return (
            ForceDreamingLoss(total, act_loss, force_loss, valid_count),
            predicted_ft,
        )

```

## `/src/touch_pkg/touch_pkg/force_dreaming_dataset.py`
```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class ForceDreamingDataset(Dataset):
    """Attach future calibrated F/T chunks to a LeRobot ACT dataset."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        prepared_root: str | Path,
        horizon: int,
        fps: float,
        episode_names: list[str],
    ) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.horizon = int(horizon)
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        delta = {"action": [index / float(fps) for index in range(self.horizon)]}
        self.base = LeRobotDataset(repo_id, root=Path(root), delta_timestamps=delta)
        from .split_resolver import verify_lerobot_order
        verify_lerobot_order(episode_names, root)
        self.force_sequences: list[torch.Tensor] = []
        prepared = Path(prepared_root)
        for name in episode_names:
            path = prepared / f"{name}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as archive:
                ft = np.asarray(archive["observation_ft"], dtype=np.float32)
            if ft.ndim != 2 or ft.shape[1] != 6 or not np.isfinite(ft).all():
                raise ValueError(f"{path}: observation_ft must be finite [T,6]")
            self.force_sequences.append(torch.from_numpy(ft))

        info = json.loads((Path(root) / "meta" / "info.json").read_text())
        if int(info["total_episodes"]) != len(self.force_sequences):
            raise ValueError(
                "Prepared/LeRobot episode count mismatch: "
                f"{len(self.force_sequences)} vs {info['total_episodes']}"
            )

    def __len__(self) -> int:
        return len(self.base)

    @staticmethod
    def _scalar(value: Any) -> int:
        if torch.is_tensor(value):
            return int(value.reshape(-1)[0].item())
        return int(np.asarray(value).reshape(-1)[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        episode_index = self._scalar(item["episode_index"])
        frame_index = self._scalar(item["frame_index"])
        if not 0 <= episode_index < len(self.force_sequences):
            raise IndexError(f"Invalid LeRobot episode_index {episode_index}")
        sequence = self.force_sequences[episode_index]
        if not 0 <= frame_index < len(sequence):
            raise IndexError(f"Invalid frame_index {frame_index} in episode {episode_index}")
        target = torch.zeros((self.horizon, 6), dtype=torch.float32)
        pad = torch.ones(self.horizon, dtype=torch.bool)
        # The paper predicts t+1 ... t+H, not the current wrench at t.
        available = max(0, min(self.horizon, len(sequence) - frame_index - 1))
        if available:
            target[:available] = sequence[frame_index + 1 : frame_index + 1 + available]
            pad[:available] = False
        item["future_ft"] = target
        item["future_ft_is_pad"] = pad
        return item

```

## `/src/touch_pkg/touch_pkg/dataset_validator.py`
```python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .step7_config import load_yaml, validate_step7_config
from .force import ForceTorqueSpec, concatenate_state, process_ft

DOF = 6
Q_ROBOT_COLUMNS = tuple(f"q_robot_{index}" for index in range(DOF))
FT_COLUMNS = ("fx", "fy", "fz", "tx", "ty", "tz")
ACTION_COLUMN_CANDIDATES = (
    tuple(f"robot_qdot_cmd_{index}" for index in range(DOF)),
    tuple(f"learned_qdot_raw_{index}" for index in range(DOF)),
    tuple(f"q_gello_{index}" for index in range(DOF)),
)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV header is missing: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV contains no rows: {path}")
    return rows


def _matrix(
    rows: Sequence[dict[str, str]], columns: Sequence[str], path: Path
) -> np.ndarray:
    missing = [column for column in columns if column not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    output = np.empty((len(rows), len(columns)), dtype=np.float32)
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(columns):
            value = row.get(column, "")
            try:
                output[row_index, column_index] = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}: invalid value at CSV row {row_index + 2}, "
                    f"column {column}: {value!r}"
                ) from error
    return output


def _select_action(
    rows: Sequence[dict[str, str]], path: Path
) -> tuple[np.ndarray, tuple[str, ...]]:
    available = set(rows[0])
    rejected = []
    for columns in ACTION_COLUMN_CANDIDATES:
        if not all(column in available for column in columns):
            rejected.append(f"{columns[0]}*: missing")
            continue
        candidate = _matrix(rows, columns, path)
        if np.isfinite(candidate).any():
            return candidate, columns
        rejected.append(f"{columns[0]}*: all non-finite")
    raise ValueError(f"{path}: no usable action columns; {rejected}")


def episode_arrays(
    episode_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return aligned arrays plus original zero-based CSV row indices."""

    q_path, ft_path, action_path = (
        episode_dir / "q_robot.npy",
        episode_dir / "ft.npy",
        episode_dir / "action.npy",
    )
    npy_paths = (q_path, ft_path, action_path)
    if any(path.is_file() for path in npy_paths):
        if not all(path.is_file() for path in npy_paths):
            missing = [str(path) for path in npy_paths if not path.is_file()]
            raise FileNotFoundError(f"{episode_dir}: partial NPY episode; missing {missing}")
        q_robot = np.asarray(np.load(q_path, allow_pickle=False), dtype=np.float32)
        ft = np.asarray(np.load(ft_path, allow_pickle=False), dtype=np.float32)
        action = np.asarray(np.load(action_path, allow_pickle=False), dtype=np.float32)
        indices_path = episode_dir / "source_row_indices.npy"
        indices = (
            np.asarray(np.load(indices_path, allow_pickle=False), dtype=np.int64)
            if indices_path.is_file()
            else np.arange(len(q_robot), dtype=np.int64)
        )
        return q_robot, ft, action, indices, {
            "source": "npy",
            "rows": int(len(q_robot)),
            "retained_rows": int(len(q_robot)),
            "dropped_nonfinite_rows": 0,
            "action_columns": ["action.npy"],
        }

    csv_path = episode_dir / "data.csv"
    rows = _read_csv_rows(csv_path)
    q_robot = _matrix(rows, Q_ROBOT_COLUMNS, csv_path)
    ft = _matrix(rows, FT_COLUMNS, csv_path)
    action, action_columns = _select_action(rows, csv_path)

    retained_mask = (
        np.isfinite(q_robot).all(axis=1)
        & np.isfinite(ft).all(axis=1)
        & np.isfinite(action).all(axis=1)
    )
    retained_indices = np.flatnonzero(retained_mask).astype(np.int64)
    if len(retained_indices) == 0:
        raise ValueError(f"{csv_path}: no jointly finite q_robot/F-T/action rows")

    return (
        q_robot[retained_mask],
        ft[retained_mask],
        action[retained_mask],
        retained_indices,
        {
            "source": "data.csv",
            "rows": len(rows),
            "retained_rows": int(len(retained_indices)),
            "dropped_nonfinite_rows": int((~retained_mask).sum()),
            "action_columns": list(action_columns),
        },
    )


def validate_dataset(config_path: str, raw_root: str) -> dict[str, Any]:
    spec: ForceTorqueSpec = validate_step7_config(load_yaml(config_path))
    root = Path(raw_root).expanduser().resolve()
    episodes = sorted(path for path in root.glob("episode_*") if path.is_dir())
    if len(episodes) < 2:
        raise ValueError(f"At least two episodes are required; found {len(episodes)}")

    reports = []
    dimensions = None
    for episode_dir in episodes:
        q_robot, raw_ft, action, source_indices, metadata = episode_arrays(episode_dir)
        calibrated_ft, bias = process_ft(raw_ft, spec)
        state = concatenate_state(q_robot, calibrated_ft)
        current = (state.shape[1], action.shape[1])
        dimensions = current if dimensions is None else dimensions
        if current != dimensions or not (len(state) == len(action) == len(source_indices)):
            raise ValueError(f"{episode_dir}: inconsistent aligned dimensions")
        reports.append(
            {
                "episode": episode_dir.name,
                "frames": len(state),
                "state_dim": current[0],
                "action_dim": current[1],
                "first_source_row_index": int(source_indices[0]),
                "last_source_row_index": int(source_indices[-1]),
                "ft_bias": bias.tolist(),
                "ft_calibrated_mean": calibrated_ft.mean(axis=0).tolist(),
                "ft_calibrated_std": calibrated_ft.std(axis=0).tolist(),
                **metadata,
            }
        )

    assert dimensions is not None
    return {
        "raw_root": str(root),
        "episodes": len(reports),
        "state_dim": dimensions[0],
        "action_dim": dimensions[1],
        "normalization": {
            "offline_standardization_applied": False,
            "owner": "LeRobot ACT",
            "mode": "MEAN_STD",
        },
        "items": reports,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    report = validate_dataset(args.config, args.raw_root)
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        path = Path(args.report).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

```

## `/src/touch_pkg/touch_pkg/dataset_converter.py`
```python
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .step7_config import load_yaml
from .split_resolver import resolve

REQUIRED_KEYS = (
    "observation_state",
    "observation_q_robot",
    "observation_ft",
    "action",
)


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise KeyError(f"Missing required setting: {section}.{key}")
    return mapping[key]


def validate_split_ranges(ranges: Any) -> list[tuple[int, int]]:
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("split.ranges must be a non-empty list")
    parsed: list[tuple[int, int]] = []
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Each episode range must be [first, last]; got {value!r}")
        first, last = int(value[0]), int(value[1])
        if first < 0 or last < first:
            raise ValueError(f"Invalid episode range: {value!r}")
        parsed.append((first, last))
    return parsed


def episode_number(path: Path) -> int:
    try:
        return int(path.name.removeprefix("episode_"))
    except ValueError as error:
        raise ValueError(f"Invalid episode directory name: {path.name}") from error


def select_episodes(raw_root: Path, ranges: list[tuple[int, int]]) -> list[Path]:
    selected = []
    for path in sorted(raw_root.glob("episode_*")):
        if not path.is_dir():
            continue
        number = episode_number(path)
        if any(first <= number <= last for first, last in ranges):
            selected.append(path)
    if not selected:
        raise ValueError(f"No raw episodes selected from {raw_root} for ranges {ranges}")
    return selected


def read_csv_rows(episode_dir: Path) -> list[dict[str, str]]:
    csv_path = episode_dir / "data.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{csv_path}: no rows")
    return rows


def image_from_row(episode_dir: Path, row: dict[str, str], key: str) -> Image.Image:
    relative = row.get(key)
    if not relative:
        raise ValueError(f"{episode_dir / 'data.csv'}: missing {key}")
    path = episode_dir / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def load_prepared(prepared_root: Path, episode_name: str) -> dict[str, np.ndarray]:
    path = prepared_root / f"{episode_name}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Prepared force episode is missing: {path}. Run touch_runner prepare first."
        )
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in REQUIRED_KEYS if key not in archive]
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}")
        result = {key: np.asarray(archive[key]) for key in archive.files}
    state = result["observation_state"]
    q_robot = result["observation_q_robot"]
    ft = result["observation_ft"]
    action = result["action"]
    if state.ndim != 2 or state.shape[1] != 12:
        raise ValueError(f"{path}: observation_state must be [T,12], got {state.shape}")
    if q_robot.shape != (len(state), 6) or ft.shape != (len(state), 6):
        raise ValueError(f"{path}: q_robot and ft must be [T,6]")
    if action.shape != (len(state), 6):
        raise ValueError(f"{path}: action must be [T,6], got {action.shape}")
    if not all(np.isfinite(value).all() for value in (state, q_robot, ft, action)):
        raise ValueError(f"{path}: arrays contain non-finite values")
    return result


def create_dataset(repo_id: str, root: Path, fps: int):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.images.left": {
            "dtype": "image",
            "shape": (3, 512, 512),
            "names": ["channels", "height", "width"],
        },
        "observation.images.right": {
            "dtype": "image",
            "shape": (3, 512, 512),
            "names": ["channels", "height", "width"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (12,),
            "names": {
                "motors": [
                    "q_robot_0", "q_robot_1", "q_robot_2", "q_robot_3", "q_robot_4", "q_robot_5",
                    "fx", "fy", "fz", "tx", "ty", "tz",
                ]
            },
        },
        "observation.q_robot": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"motors": [f"q_robot_{index}" for index in range(6)]},
        },
        "observation.ft": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"axes": ["fx", "fy", "fz", "tx", "ty", "tz"]},
        },
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": {"motors": [f"qdot_{index}" for index in range(6)]},
        },
    }
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=root,
        robot_type="ur5e_force_act",
        features=features,
        use_videos=False,
    )


def convert_split(config: dict[str, Any], split_name: str, overwrite: bool) -> dict[str, Any]:
    dataset_config = require(config, "dataset", "root")
    splits = require(dataset_config, "splits", "dataset")
    split = require(splits, split_name, "dataset.splits")
    raw_root = Path(require(dataset_config, "raw_root", "dataset")).expanduser().resolve()
    prepared_root = Path(require(dataset_config, "prepared_root", "dataset")).expanduser().resolve()
    output_root = Path(require(split, "output_root", f"dataset.splits.{split_name}")).expanduser().resolve()
    repo_id = str(require(split, "repo_id", f"dataset.splits.{split_name}"))
    fps = int(require(dataset_config, "fps", "dataset"))
    image_size = tuple(dataset_config.get("image_size", [512, 512]))
    if image_size != (512, 512):
        raise ValueError("This converter currently requires image_size: [512, 512]")

    episodes = [raw_root / name for name in resolve(config, split=split_name, require_prepared=True)]
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists: {output_root}; pass --overwrite")
        shutil.rmtree(output_root)

    dataset = create_dataset(repo_id, output_root, fps)
    converted = []
    for episode_dir in episodes:
        rows = read_csv_rows(episode_dir)
        prepared = load_prepared(prepared_root, episode_dir.name)
        row_indices = prepared.get("source_row_indices")
        if row_indices is None:
            if len(rows) != len(prepared["observation_state"]):
                raise ValueError(
                    f"{episode_dir}: CSV has {len(rows)} rows but prepared archive has "
                    f"{len(prepared['observation_state'])}; regenerate prepared data with source_row_indices"
                )
            row_indices = np.arange(len(rows), dtype=np.int64)
        row_indices = np.asarray(row_indices, dtype=np.int64)
        if len(row_indices) != len(prepared["observation_state"]):
            raise ValueError(f"{episode_dir}: source_row_indices length mismatch")

        for prepared_index, csv_index in enumerate(row_indices):
            row = rows[int(csv_index)]
            left = image_from_row(episode_dir, row, "image1_path").resize(image_size)
            right = image_from_row(episode_dir, row, "image2_path").resize(image_size)
            dataset.add_frame(
                {
                    "observation.images.left": left,
                    "observation.images.right": right,
                    "observation.state": prepared["observation_state"][prepared_index].astype(np.float32),
                    "observation.q_robot": prepared["observation_q_robot"][prepared_index].astype(np.float32),
                    "observation.ft": prepared["observation_ft"][prepared_index].astype(np.float32),
                    "action": prepared["action"][prepared_index].astype(np.float32),
                },
                task="ur5e batting with force conditioning",
            )
        dataset.save_episode()
        converted.append({"episode": episode_dir.name, "frames": len(row_indices)})
        print(f"[{split_name}] adding {episode_dir.name} ({len(row_indices)} frames)", flush=True)

    report = {"split": split_name, "repo_id": repo_id, "root": str(output_root), "episodes": converted}
    (output_root / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert prepared force-conditioned episodes to LeRobotDataset")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("train", "validation", "all"), default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    selected = ("train", "validation") if args.split == "all" else (args.split,)
    reports = [convert_split(config, name, args.overwrite) for name in selected]
    summary_path = Path(config["dataset"].get("summary", "/workspace/datasets/lerobot/force_conversion_summary.json"))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"splits": reports}, indent=2) + "\n", encoding="utf-8")
    print(f"Converted split(s): {', '.join(selected)}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()

```