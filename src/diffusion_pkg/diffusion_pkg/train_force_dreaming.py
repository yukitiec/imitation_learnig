from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .common import load_yaml, write_json
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingDiffusion
from .image_features import validate_dataset_images, assert_shared_diffusion_encoder

ALLOWED_FORCE_WEIGHTS = (0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.05, 0.1)


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{key}' must be a mapping")
    return value


def positive_int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = int(mapping.get(key, 0))
    if value < 1:
        raise ValueError(f"{section}.{key} must be a positive integer")
    return value


def positive_float(mapping: dict[str, Any], key: str, section: str) -> float:
    value = float(mapping.get(key, 0.0))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{section}.{key} must be finite and positive")
    return value


def episode_names(ranges: Any) -> list[str]:
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("dataset.episode_ranges must be a non-empty list")
    names: list[str] = []
    selected: set[int] = set()
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Episode range must be [first, last]; got {value!r}")
        first, last = map(int, value)
        if first < 0 or last < first:
            raise ValueError(f"Invalid episode range: {value!r}")
        for index in range(first, last + 1):
            if index in selected:
                raise ValueError(f"Episode {index} appears in multiple ranges")
            selected.add(index)
            names.append(f"episode_{index:06d}")
    return names


def resolve_pretrained_model(path: str | Path) -> Path:
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if directory.is_dir() and any(
            (directory / filename).is_file()
            for filename in (
                "model.safetensors",
                "pytorch_model.bin",
                "model.pt",
                "model.pth",
            )
        ):
            return directory
    raise FileNotFoundError(f"No local pretrained Diffusion Policy found under {candidate}")


def load_force_statistics(dataset_root: Path) -> tuple[Tensor, Tensor]:
    path = dataset_root / "meta" / "stats.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    stats = json.loads(path.read_text(encoding="utf-8"))
    try:
        mean = torch.as_tensor(
            stats["observation.state"]["mean"], dtype=torch.float32
        ).reshape(-1)
        std = torch.as_tensor(
            stats["observation.state"]["std"], dtype=torch.float32
        ).reshape(-1)
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid observation.state statistics in {path}") from error
    if mean.numel() != 12 or std.numel() != 12:
        raise ValueError(f"Force dreaming requires 12D state statistics; got {mean.numel()}")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError(f"Non-finite state statistics in {path}")
    return mean[-6:], std[-6:].clamp_min(1.0e-6)


def seed_everything(seed: int) -> None:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_output(output_root: Any, lambda_force: float, seed: int) -> Path:
    root = Path(output_root).expanduser().resolve()
    output = root / f"lambda_{lambda_force:g}" / f"seed_{seed}"
    if root not in output.parents or not output.name.startswith("seed_"):
        raise ValueError(f"Unsafe output path: {output}")
    return output


def prepare_output(
    output: Path,
    overwrite: bool,
    dry_run: bool,
) -> None:

    if output.is_symlink():
        raise ValueError(
            f"Refusing symlinked output: {output}"
        )

    if not output.exists():
        if not dry_run:
            output.mkdir(
                parents=True,
                exist_ok=False,
            )
        return

    if dry_run:
        print(
            f"Dry run: preserving existing output {output}"
        )
        return

    if not overwrite:
        raise FileExistsError(
            f"Output exists: {output}; pass --overwrite"
        )

    shutil.rmtree(output)

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def nonfinite_gradient_names(model: torch.nn.Module) -> list[str]:
    return [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]


def save_checkpoint(
    *,
    output: Path,
    step: int,
    model: ForceDreamingDiffusion,
    optimizer: torch.optim.Optimizer,
    preprocessor: Any,
    postprocessor: Any,
    metadata: dict[str, Any],
) -> Path:
    checkpoint = output / "checkpoints" / f"{step:06d}"
    checkpoint.mkdir(parents=True, exist_ok=False)
    pretrained_model = checkpoint / "pretrained_model"

    # LeRobot's processor factory expects policy_preprocessor.json and
    # policy_postprocessor.json beside the policy weights. Save all deployable
    # inference artifacts into the same directory.
    model.policy.save_pretrained(pretrained_model)
    preprocessor.save_pretrained(pretrained_model)
    postprocessor.save_pretrained(pretrained_model)

    torch.save(model.force_head.state_dict(), checkpoint / "force_dream_head.pt")
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    write_json(checkpoint / "manifest.json", {"step": step, **metadata})

    required = (
        pretrained_model / "policy_preprocessor.json",
        pretrained_model / "policy_postprocessor.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Checkpoint processor artifacts were not created: " + ", ".join(missing)
        )

    latest = output / "checkpoints" / "last"
    if latest.is_symlink() or latest.exists():
        if latest.is_dir() and not latest.is_symlink():
            shutil.rmtree(latest)
        else:
            latest.unlink()
    latest.symlink_to(checkpoint.name, target_is_directory=True)
    return checkpoint


def train(
    config_path: str,
    seed: int,
    lambda_force_override: float | None,
    max_steps: int | None,
    overwrite: bool,
    dry_run: bool,
) -> None:
    config = load_yaml(config_path)
    dataset_cfg = require_mapping(config, "dataset")
    model_cfg = require_mapping(config, "model")
    training_cfg = require_mapping(config, "training")

    lambda_force = float(
        model_cfg["lambda_force"]
        if lambda_force_override is None
        else lambda_force_override
    )
    if lambda_force not in ALLOWED_FORCE_WEIGHTS:
        raise ValueError(f"lambda_force must be one of {ALLOWED_FORCE_WEIGHTS}")
    steps = int(max_steps) if max_steps is not None else positive_int(
        training_cfg, "steps", "training"
    )
    if steps < 1:
        raise ValueError("--max-steps must be positive")
    horizon = positive_int(model_cfg, "horizon", "model")

    dataset_root = Path(dataset_cfg["root"]).expanduser().resolve()
    prepared_root = Path(dataset_cfg["prepared_root"]).expanduser().resolve()
    initial_policy = resolve_pretrained_model(model_cfg["initial_policy"])
    if not (dataset_root / "meta" / "info.json").is_file():
        raise FileNotFoundError(dataset_root / "meta" / "info.json")
    image_info = validate_dataset_images(dataset_root,
        expected_mode=dataset_cfg.get("image_processing", {}).get("method") if dataset_cfg.get("image_processing", {}).get("enabled", False) else "none")
    output = resolve_output(training_cfg["output_root"], lambda_force, seed)
    prepare_output(output, overwrite, dry_run)

    device = torch.device(str(training_cfg.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is false")

    resolved = {
        "config": str(Path(config_path).expanduser().resolve()),
        "dataset_root": str(dataset_root),
        "prepared_root": str(prepared_root),
        "initial_policy": str(initial_policy),
        "lambda_force": lambda_force,
        "horizon": horizon,
        "steps": steps,
        "seed": seed,
        "output": str(output),
        "device": str(device),
    }
    print(json.dumps(resolved, indent=2))
    if dry_run:
        return

    seed_everything(seed)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = DiffusionPolicy.from_pretrained(initial_policy).to(device)
    policy.train()
    assert_shared_diffusion_encoder(policy)
    if set(policy.config.image_features) != set(image_info["image_features"]):
        raise ValueError("Pretrained policy image keys differ from converted dataset")
    if int(policy.config.horizon) != horizon:
        raise ValueError(
            f"model.horizon={horizon} does not match checkpoint horizon="
            f"{policy.config.horizon}"
        )

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, initial_policy
    )
    fps = float(dataset_cfg["fps"])
    delta_timestamps = {
        "action": [index / fps for index in policy.config.action_delta_indices],
        "observation.state": [
            index / fps for index in policy.config.observation_delta_indices
        ],
    }
    delta_timestamps |= {
        key: [index / fps for index in policy.config.observation_delta_indices]
        for key in policy.config.image_features
    }
    base = LeRobotDataset(
        str(dataset_cfg["repo_id"]),
        root=dataset_root,
        delta_timestamps=delta_timestamps,
    )
    dataset = ForceDreamingDataset(
        base,
        prepared_root,
        horizon,
        _resolve_episode_names(dataset_cfg, dataset_root),
    )
    workers = int(training_cfg.get("num_workers", 4))
    loader = DataLoader(
        dataset,
        batch_size=positive_int(training_cfg, "batch_size", "training"),
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )

    ft_mean, ft_std = load_force_statistics(dataset_root)
    ft_mean, ft_std = ft_mean.to(device), ft_std.to(device)
    model = ForceDreamingDiffusion(policy, horizon).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=positive_float(training_cfg, "learning_rate", "training"),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    max_grad_norm = positive_float(training_cfg, "max_grad_norm", "training")
    log_every = positive_int(training_cfg, "log_every_steps", "training")
    checkpoint_every = positive_int(
        training_cfg, "checkpoint_every_steps", "training"
    )

    # W&B is optional; no import, authentication or network operation when disabled.
    wandb_run = None
    if bool(training_cfg.get("wandb", False)):
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("training.wandb=true requires pip install wandb") from exc
        wandb_run = wandb.init(
            project=str(training_cfg.get("wandb_project", "ur5e-force-dreaming-diffusion")),
            name=f"lambda_{lambda_force:g}_seed_{seed}",
            dir=str(output),
            config={**resolved, "wandb": True},
        )
    # A rolling training-loss average is more stable than a single minibatch.
    # This is TRAINING-best, not validation-best.
    best_score = float('inf')
    best_step = None
    loss_window = []
    selection_window = positive_int(training_cfg, 'best_window_steps', 'training') if 'best_window_steps' in training_cfg else 100
    iterator = iter(loader)
    try:
        for step in range(1, steps + 1):
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw_batch = next(iterator)

            future_ft = raw_batch.pop("future_ft").to(device, non_blocking=True).float()
            future_pad = raw_batch.pop("future_ft_is_pad").to(
                device, non_blocking=True
            ).bool()
            batch = preprocessor(raw_batch)
            batch = move_batch(batch, device)
            future_ft = (future_ft - ft_mean) / ft_std
            if not torch.isfinite(future_ft).all():
                raise FloatingPointError(f"Non-finite normalized future F/T at step {step}")

            optimizer.zero_grad(set_to_none=True)
            loss, parts, _ = model(batch, future_ft, future_pad, lambda_force)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite total loss at step {step}")
            loss.backward()
            bad = nonfinite_gradient_names(model)
            if bad:
                raise FloatingPointError(
                    f"Non-finite gradients at step {step}; first parameters: {bad[:20]}"
                )
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_grad_norm
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"Non-finite gradient norm at step {step}")
            optimizer.step()
            loss_window.append(float(parts['diffusion'].item()))
            if len(loss_window) > selection_window:
                loss_window.pop(0)

            if step == 1 or step % log_every == 0:
                print(
                    f"step={step} total={loss.item():.6f} "
                    f"diffusion={parts['diffusion'].item():.6f} "
                    f"force={parts['force'].item():.6f} "
                    f"weighted_force={parts['weighted_force'].item():.6f} "
                    f"R_F={parts['R_F'].item():.6f} "
                f"grad_norm={float(gradient_norm):.6f}",
                    flush=True,
                )
            if wandb_run is not None and (step == 1 or step % log_every == 0 or step == steps):
                wandb_run.log({
                    "loss/total": float(loss.detach().item()),
                    "loss/diffusion": float(parts["diffusion"].item()),
                    "loss/force": float(parts["force"].item()),
                    "loss/weighted_force": float(parts["weighted_force"].item()),
                    "loss/R_F": float(parts["R_F"].item()),
                    "train/grad_norm": float(gradient_norm),
                    "train/lambda_force": lambda_force,
                }, step=step)
            if step == steps or step % checkpoint_every == 0:
                checkpoint = save_checkpoint(
                    output=output,
                    step=step,
                    model=model,
                    optimizer=optimizer,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    metadata=resolved,
                )
                print(f"Saved checkpoint: {checkpoint}", flush=True)
                # Select among saved checkpoints using a rolling mean of the
                # primary action loss. Force loss must not determine action-best.
                score = float(np.mean(loss_window))
                if math.isfinite(score) and score < best_score:
                    best_score, best_step = score, step
                    best_dir = output / 'checkpoints' / 'best'
                    # Point to the immutable numbered checkpoint; avoid
                    # duplicating large diffusion model weights.
                    if best_dir.is_symlink() or best_dir.is_file():
                        best_dir.unlink()
                    elif best_dir.exists():
                        shutil.rmtree(best_dir)
                    best_dir.symlink_to(checkpoint.name, target_is_directory=True)
                    write_json(output / 'checkpoints' / 'best_metric.json', {
                        'metric': 'rolling_train_diffusion_loss',
                        'score': best_score, 'step': best_step,
                        'window_steps': selection_window,
                        'selection_source': 'training',
                    })
                    if wandb_run is not None:
                        wandb_run.summary['best_step'] = best_step
                        wandb_run.summary['best_diffusion_loss'] = best_score
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_runner dream-train")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lambda-force", type=float, choices=ALLOWED_FORCE_WEIGHTS)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    train(
        args.config,
        args.seed,
        args.lambda_force,
        args.max_steps,
        args.overwrite,
        args.dry_run,
    )




def _resolve_episode_names(dataset_cfg, dataset_root):
    """Use Touch split manifest if configured; otherwise legacy ranges."""
    if dataset_cfg.get("split_config"):
        from touch_pkg.split_resolver import resolve, verify_lerobot_order
        names = resolve({"dataset": dataset_cfg}, split="train", require_prepared=True)
        return verify_lerobot_order(names, dataset_root)
    return episode_names(dataset_cfg["episode_ranges"])


if __name__ == "__main__":
    main()
