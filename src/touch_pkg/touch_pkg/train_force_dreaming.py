"""Step 8 Force-Dreaming ACT trainer with verified normalization and best checkpoints.

Initializes from a trained Step 7 Force-Conditioned ACT policy and fine-tunes it
jointly with an auxiliary future-wrench prediction head (``ForceDreamingACT``):
  * Input/output normalization: LeRobot's ``preprocessor``/``postprocessor`` loaded
    from the Step 7 checkpoint own ACT state/action/image preprocessing and are
    verified on step 1 against the training split's ``meta/stats.json``.
  * Auxiliary wrench targets: future calibrated F/T chunks ``(t+1 .. t+H)`` are
    standardized using the exact training-set ``observation.state[-6:]`` statistics
    and persisted alongside every checkpoint in ``force_normalization.json``.
  * Visual streams: validates 2-RGB vs. 2-RGB+2-DIS flow parity across config,
    dataset ``meta/info.json``, and the loaded Step 7 policy's input features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader

from act_pkg.optflow import flow_feature_names, resolve_image_processing

from .best_dreaming import BestDreamingCheckpoint
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingACT
from .split_resolver import resolve, verify_lerobot_order

_ALLOWED_LAMBDAS: tuple[float, ...] = (
    0.0005,
    0.001,
    0.002,
    0.003,
    0.004,
    0.005,
    0.006,
    0.007,
    0.008,
    0.009,
    0.01,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
)
Precision = Literal["fp32", "bf16", "fp16"]

BASE_RGB_FEATURES: frozenset[str] = frozenset(
    {"observation.images.left", "observation.images.right"}
)
DIS_FLOW_FEATURES: frozenset[str] = frozenset(flow_feature_names())
MAX_CONSECUTIVE_FP16_OVERFLOWS = 20


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and verify its root is a mapping."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    with resolved.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f"Configuration must be a mapping: {resolved}")
    return document


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def positive_int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{section}.{key} must be positive")
    try:
        result = int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{section}.{key} must be positive") from exc
    if result < 1:
        raise ValueError(f"{section}.{key} must be positive")
    return result


def positive_float(mapping: dict[str, Any], key: str, section: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{section}.{key} must be finite and positive")
    try:
        parsed = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{section}.{key} must be finite and positive") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{section}.{key} must be finite and positive")
    return parsed


def parse_episode_names(ranges: Any) -> list[str]:
    """Retained for backwards compatibility with non-augmented experiments."""
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("dataset.episode_ranges must be a nonempty list")
    names: list[str] = []
    used: set[int] = set()
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Invalid episode range: {value}")
        first, last = map(int, value)
        if first < 0 or last < first:
            raise ValueError(f"Invalid episode range: {value}")
        for index in range(first, last + 1):
            if index in used:
                raise ValueError(f"Duplicate episode {index}")
            used.add(index)
            names.append(f"episode_{index:06d}")
    return names


def stats_vector(stats: dict[str, Any], feature: str, field: str) -> Tensor:
    """Extract a finite 1-D ``float32`` statistics vector from ``meta/stats.json``."""
    try:
        value = stats[feature][field]
    except (KeyError, TypeError) as exc:
        raise KeyError(f"Missing statistics: {feature}.{field}") from exc
    tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Nonfinite statistics: {feature}.{field}")
    return tensor


def load_stats(root: Path) -> dict[str, Any]:
    """Load ``meta/stats.json`` and verify 12-D state and 6-D action dimensions."""
    path = root / "meta" / "stats.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    stats = json.loads(path.read_text(encoding="utf-8"))
    if stats_vector(stats, "observation.state", "mean").numel() != 12:
        raise ValueError("Force dreaming requires 12-D observation.state")
    if stats_vector(stats, "action", "mean").numel() != 6:
        raise ValueError("Force dreaming requires 6-D action")
    return stats


def move_and_normalize_batch(
    batch: dict[str, Any],
    stats: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], Tensor, Tensor]:
    """Manual MEAN_STD normalization helper (retained for standalone/unit-test callers)."""
    result = {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    missing = {
        "observation.state",
        "action",
        "action_is_pad",
        "future_ft",
        "future_ft_is_pad",
    } - result.keys()
    if missing:
        raise KeyError(f"Missing batch keys: {sorted(missing)}")

    state_mean = stats_vector(stats, "observation.state", "mean").to(device)
    state_std = stats_vector(stats, "observation.state", "std").clamp_min(1e-6).to(device)
    action_mean = stats_vector(stats, "action", "mean").to(device)
    action_std = stats_vector(stats, "action", "std").clamp_min(1e-6).to(device)

    result["observation.state"] = (result["observation.state"].float() - state_mean) / state_std
    result["action"] = (result["action"].float() - action_mean) / action_std
    future_ft = (result.pop("future_ft").float() - state_mean[-6:]) / state_std[-6:]
    future_pad = result.pop("future_ft_is_pad").bool()

    for name, tensor in (
        ("state", result["observation.state"]),
        ("action", result["action"]),
        ("future_ft", future_ft),
    ):
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Nonfinite normalized {name}")
    return result, future_ft, future_pad


def verify_processor_statistics(
    preprocessor,
    raw_batch: dict[str, Any],
    processed_batch: dict[str, Any],
    stats: dict[str, Any],
    device: torch.device,
) -> None:
    """Fail before optimization if checkpoint normalization disagrees with training stats.

    Compares actual ``preprocessor`` outputs against ``meta/stats.json`` MEAN_STD
    on real batch values without assuming private safetensors key names.
    """
    del preprocessor  # Kept in signature for caller compatibility.
    for feature, size in (("observation.state", 12), ("action", 6)):
        if feature not in raw_batch or feature not in processed_batch:
            raise KeyError(f"Processor omitted {feature}")
        mean = stats_vector(stats, feature, "mean").to(device)
        std = stats_vector(stats, feature, "std").clamp_min(1e-6).to(device)
        if mean.numel() != size or std.numel() != size:
            raise ValueError(f"Invalid {feature} statistics dimensions")
        expected = (raw_batch[feature].to(device).float() - mean) / std
        actual = processed_batch[feature].to(device).float()
        if expected.shape != actual.shape or not torch.allclose(
            expected, actual, atol=2e-4, rtol=2e-4
        ):
            max_diff = (
                float((expected - actual).abs().max())
                if expected.shape == actual.shape
                else float("inf")
            )
            raise ValueError(
                f"Initial ACT checkpoint processor disagrees with training "
                f"meta/stats.json for {feature}; maximum difference={max_diff:.6g}. "
                "Do not mix normalization sources or overwrite existing checkpoints."
            )


def force_normalization_record(stats: dict[str, Any], root: Path) -> dict[str, Any]:
    """Build the exact training-set wrench normalization record saved per checkpoint."""
    source = Path(root) / "meta" / "stats.json"
    mean = stats_vector(stats, "observation.state", "mean")[-6:]
    std = stats_vector(stats, "observation.state", "std")[-6:].clamp_min(1e-6)
    return {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "feature": "observation.state[-6:]",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "units": ["N", "N", "N", "Nm", "Nm", "Nm"],
    }


def _validate_image_feature_parity(
    dataset_cfg: dict[str, Any],
    dataset_root: Path,
    policy_input_features: set[str] | None = None,
) -> None:
    """Validate 2-RGB vs. 4-stream DIS flow parity across YAML, dataset, and policy."""
    info_path = dataset_root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    dataset_features = set(info.get("features", {}).keys())

    if "image_processing" in dataset_cfg:
        mode, _ = resolve_image_processing(dataset_cfg)
        expected = set(BASE_RGB_FEATURES)
        if mode == "dis":
            expected |= DIS_FLOW_FEATURES
        missing = sorted(expected - dataset_features)
        unexpected_flow = (
            sorted(key for key in dataset_features if key.endswith("_flow"))
            if mode == "none"
            else []
        )
        if missing or unexpected_flow:
            raise ValueError(
                f"Dataset features in {info_path} mismatch image_processing mode '{mode}'. "
                f"Missing: {missing}; unexpected flow keys: {unexpected_flow}"
            )

    if policy_input_features is not None:
        policy_images = {
            key for key in policy_input_features if key.startswith("observation.images.")
        }
        dataset_images = {
            key for key in dataset_features if key.startswith("observation.images.")
        }
        if policy_images and policy_images != dataset_images:
            raise ValueError(
                f"Step 7 initial_policy image features {sorted(policy_images)} "
                f"do not match training dataset image features {sorted(dataset_images)}"
            )


def seed_everything(seed: int) -> None:
    if isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be nonnegative, got {seed!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_lambda(config_value: Any, override: float | None) -> float:
    value = float(config_value if override is None else override)
    if value not in _ALLOWED_LAMBDAS:
        raise ValueError(f"lambda_force must be one of {_ALLOWED_LAMBDAS}, got {value}")
    return value


def resolve_precision(
    training: dict[str, Any],
    override: str | None,
    device: torch.device,
) -> Precision:
    requested = str(override or training.get("precision", "bf16")).lower()
    if requested not in ("fp32", "bf16", "fp16"):
        raise ValueError(f"precision must be fp32, bf16, or fp16, got {requested!r}")
    if device.type != "cuda":
        return "fp32"
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        print("[touch_pkg] BF16 unsupported on this GPU; falling back to FP32", flush=True)
        return "fp32"
    return requested  # type: ignore[return-value]


def autocast_settings(
    precision: Precision,
    device: torch.device,
) -> tuple[bool, torch.dtype]:
    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32
    return True, torch.bfloat16 if precision == "bf16" else torch.float16


def nonfinite_gradient_names(model: nn.Module) -> list[str]:
    return [
        name
        for name, param in model.named_parameters()
        if param.grad is not None and not torch.isfinite(param.grad).all()
    ]


def resolve_output(output_root: Any, lambda_force: float, seed: int) -> Path:
    root = Path(output_root).expanduser().resolve()
    output = root / f"lambda_{lambda_force:g}" / f"seed_{seed}"
    if seed < 0 or root not in output.parents or output.name != f"seed_{seed}":
        raise ValueError(f"Unsafe output path: {output}")
    return output


def prepare_output(output: Path, overwrite: bool, dry_run: bool) -> None:
    if output.is_symlink():
        raise ValueError(f"Refusing symlinked output: {output}")
    if not output.exists():
        if not dry_run:
            output.mkdir(parents=True, exist_ok=False)
        return
    if dry_run:
        print(f"[touch_pkg] Dry run: preserving {output}")
        return
    if not overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite to replace")
    shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)


def _atomic_symlink(link_path: Path, target_name: str) -> None:
    """Atomically replace a directory symlink without leaving a missing-link window."""
    if link_path.exists() and not link_path.is_symlink():
        raise FileExistsError(f"Refusing to replace non-symlink: {link_path}")
    pending = link_path.with_name(f"{link_path.name}_pending")
    if pending.is_symlink():
        pending.unlink()
    elif pending.exists():
        raise FileExistsError(f"Unexpected non-symlink at {pending}")
    pending.symlink_to(target_name, target_is_directory=True)
    os.replace(pending, link_path)


def save_checkpoint(
    output: Path,
    model: ForceDreamingACT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    metadata: dict[str, Any],
    preprocessor=None,
    postprocessor=None,
    force_normalization: dict[str, Any] | None = None,
) -> None:
    """Persist deployable ACT + processors + force head before updating ``checkpoints/last``."""
    if preprocessor is None or postprocessor is None:
        raise ValueError("Cannot save deployable checkpoint without pre/post processors")
    if force_normalization is None:
        raise ValueError("Training force normalization record must be saved")

    checkpoint = output / "checkpoints" / f"{step:06d}"
    checkpoint.mkdir(parents=True, exist_ok=False)

    pretrained_dir = checkpoint / "pretrained_model"
    model.act_policy.save_pretrained(pretrained_dir)
    preprocessor.save_pretrained(pretrained_dir)
    postprocessor.save_pretrained(pretrained_dir)

    (checkpoint / "force_normalization.json").write_text(
        json.dumps(force_normalization, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(model.force_head.state_dict(), checkpoint / "force_dream_head.pt")
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    torch.save(scaler.state_dict(), checkpoint / "grad_scaler.pt")
    (checkpoint / "force_dreaming.json").write_text(
        json.dumps({"step": step, **metadata}, indent=2) + "\n", encoding="utf-8"
    )

    _atomic_symlink(output / "checkpoints" / "last", checkpoint.name)


def resolve_training_episodes(config: dict[str, Any], converted_root: Path) -> list[str]:
    """Validate augmented lineage, prepared NPZs, and LeRobot episode order."""
    names = resolve(config, split="train", require_prepared=True)
    return verify_lerobot_order(names, converted_root)


def train(
    config_path: str,
    seed: int,
    max_steps: int | None,
    lambda_force_override: float | None,
    precision_override: str | None,
    overwrite: bool,
    dry_run: bool,
) -> None:
    """Run Step 8 Force-Dreaming ACT training for one ``(lambda_force, seed)`` run."""
    config = load_yaml(config_path)
    dataset_cfg = require_mapping(config, "dataset")
    model_cfg = require_mapping(config, "model")
    training_cfg = require_mapping(config, "training")

    steps = (
        int(max_steps)
        if max_steps is not None
        else positive_int(training_cfg, "steps", "training")
    )
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")

    lambda_force = resolve_lambda(model_cfg.get("lambda_force"), lambda_force_override)
    horizon = positive_int(model_cfg, "horizon", "model")
    if "execution_horizon" in model_cfg:
        exec_horizon = positive_int(model_cfg, "execution_horizon", "model")
        if exec_horizon > horizon:
            raise ValueError(
                f"model.execution_horizon ({exec_horizon}) exceeds model.horizon ({horizon})"
            )
    if int(model_cfg.get("force_dim", 6)) != 6:
        raise ValueError("model.force_dim must be 6")
    if bool(model_cfg.get("tactile_enabled", False)) or float(
        model_cfg.get("lambda_tactile", 0.0)
    ) != 0.0:
        raise ValueError(
            "Force-only training requires tactile_enabled=false and lambda_tactile=0"
        )

    dataset_root = Path(dataset_cfg["root"]).expanduser().resolve()
    prepared_root = Path(dataset_cfg["prepared_root"]).expanduser().resolve()
    initial_policy = Path(model_cfg["initial_policy"]).expanduser().resolve()
    for required in (
        dataset_root / "meta" / "info.json",
        dataset_root / "meta" / "stats.json",
        initial_policy,
    ):
        if not required.exists():
            raise FileNotFoundError(required)

    # Validate dataset features and augmented episode order before touching output dirs.
    _validate_image_feature_parity(dataset_cfg, dataset_root)
    episode_names = resolve_training_episodes(config, dataset_root)

    device = torch.device(str(training_cfg.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    precision = resolve_precision(training_cfg, precision_override, device)
    amp_enabled, amp_dtype = autocast_settings(precision, device)
    output = resolve_output(training_cfg["output_root"], lambda_force, seed)

    best_cfg = training_cfg.get("best_checkpoint", {})
    if not isinstance(best_cfg, dict):
        raise ValueError("training.best_checkpoint must be a mapping")
    best_enabled = best_cfg.get("enabled", True)
    if not isinstance(best_enabled, bool):
        raise ValueError("training.best_checkpoint.enabled must be boolean")
    if best_enabled and (
        best_cfg.get("metric", "train_loss") != "train_loss"
        or best_cfg.get("selection_mode", "min") != "min"
    ):
        raise ValueError("Only metric='train_loss' and selection_mode='min' are supported")
    best_window = positive_int(
        {"best_window_steps": training_cfg.get("best_window_steps", 100)},
        "best_window_steps",
        "training",
    )

    weight_decay = float(training_cfg.get("weight_decay", 1e-4))
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(f"training.weight_decay must be finite and >= 0, got {weight_decay}")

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
        "precision": precision,
        "episode_names": episode_names,
        "episode_count": len(episode_names),
        "best_checkpoint": {
            "enabled": best_enabled,
            "metric": "rolling_train_act_loss",
            "window_steps": best_window,
        },
    }
    print(json.dumps(resolved, indent=2), flush=True)
    prepare_output(output, overwrite, dry_run)
    if dry_run:
        return

    seed_everything(seed)

    dataset = ForceDreamingDataset(
        repo_id=str(dataset_cfg["repo_id"]),
        root=dataset_root,
        prepared_root=prepared_root,
        horizon=horizon,
        fps=float(dataset_cfg["fps"]),
        episode_names=episode_names,
    )
    batch_size = positive_int(training_cfg, "batch_size", "training")
    workers = int(training_cfg.get("num_workers", 4))
    if workers < 0 or len(dataset) < batch_size:
        raise ValueError(
            f"Invalid num_workers ({workers}) or batch_size ({batch_size}) > dataset ({len(dataset)})"
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(workers > 0),
    )

    stats = load_stats(dataset_root)
    force_normalization = force_normalization_record(stats, dataset_root)
    # Cache training-set wrench MEAN_STD tensors on device once before the loop.
    ft_mean = stats_vector(stats, "observation.state", "mean")[-6:].to(device)
    ft_std = stats_vector(stats, "observation.state", "std")[-6:].clamp_min(1e-6).to(device)

    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = ACTPolicy.from_pretrained(initial_policy)
    policy_chunk_size = getattr(policy.config, "chunk_size", None)
    if policy_chunk_size is not None and horizon > int(policy_chunk_size):
        raise ValueError(
            f"model.horizon ({horizon}) exceeds Step 7 policy chunk_size ({policy_chunk_size})"
        )
    policy_input_features = set(getattr(policy.config, "input_features", {}).keys())
    _validate_image_feature_parity(dataset_cfg, dataset_root, policy_input_features)

    preprocessor, postprocessor = make_pre_post_processors(policy.config, initial_policy)
    model = ForceDreamingACT(policy, force_dim=6).to(device)
    model.train()
    if not model.act_policy.training or not model.act_policy.model.training:
        raise RuntimeError("ACT policy failed to enter training mode")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=positive_float(training_cfg, "learning_rate", "training"),
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(precision == "fp16" and device.type == "cuda")
    )
    max_grad_norm = positive_float(training_cfg, "max_grad_norm", "training")
    log_every = positive_int(training_cfg, "log_every_steps", "training")
    checkpoint_every = positive_int(training_cfg, "checkpoint_every_steps", "training")
    best_tracker = (
        BestDreamingCheckpoint(output, window=best_window) if best_enabled else None
    )

    wandb_run = None
    if bool(training_cfg.get("wandb", False)):
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("training.wandb=true requires wandb to be installed") from exc
        wandb_run = wandb.init(
            project=str(training_cfg.get("wandb_project", "ur5e-force-dreaming-act")),
            name=f"lambda_{lambda_force:g}_seed_{seed}",
            dir=str(output),
            config={**resolved, "wandb": True},
        )

    iterator = iter(loader)
    processor_checked = False
    consecutive_fp16_overflows = 0

    try:
        for step in range(1, steps + 1):
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw_batch = next(iterator)

            # LeRobot preprocessor owns ACT state/action normalization and image
            # preprocessing. Auxiliary future wrenches use cached training-set stats.
            raw = dict(raw_batch)
            future_ft = raw.pop("future_ft").to(device, non_blocking=True).float()
            future_pad = raw.pop("future_ft_is_pad").to(device, non_blocking=True).bool()
            future_ft = (future_ft - ft_mean) / ft_std
            # Zero padded targets post-normalization so padding stays cleanly at 0.
            future_ft = future_ft.masked_fill(future_pad.unsqueeze(-1), 0.0)
            if not torch.isfinite(future_ft).all():
                raise FloatingPointError(f"Nonfinite normalized future_ft at step {step}")

            # Snapshot unnormalized tensors on step 1 before running preprocessor
            # so verification cannot be fooled by in-place processor mutations.
            raw_snapshot = (
                {
                    "observation.state": raw["observation.state"].detach().clone(),
                    "action": raw["action"].detach().clone(),
                }
                if not processor_checked
                else None
            )

            batch = preprocessor(raw)
            batch = {
                key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }

            if not processor_checked:
                assert raw_snapshot is not None
                verify_processor_statistics(preprocessor, raw_snapshot, batch, stats, device)
                processor_checked = True
                print(
                    "[touch_pkg] ACT processor matches training dataset statistics",
                    flush=True,
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                losses, _ = model(batch, future_ft, future_pad, lambda_force)

            if not all(
                bool(torch.isfinite(value).all())
                for value in (
                    losses.total,
                    losses.act,
                    losses.force,
                    losses.weighted_force,
                    losses.R_F,
                )
            ):
                raise FloatingPointError(f"Nonfinite loss at step {step}")

            scaler.scale(losses.total).backward()
            scaler.unscale_(optimizer)

            bad_grads = nonfinite_gradient_names(model)
            if bad_grads:
                if scaler.is_enabled():
                    # Under FP16 GradScaler, inf/nan gradients trigger dynamic scale backoff.
                    consecutive_fp16_overflows += 1
                    if consecutive_fp16_overflows > MAX_CONSECUTIVE_FP16_OVERFLOWS:
                        raise FloatingPointError(
                            f"Persistent FP16 gradient overflow at step {step}: {bad_grads[:20]}"
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    continue
                raise FloatingPointError(
                    f"Nonfinite gradients at step {step}: {bad_grads[:20]}"
                )

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if not bool(torch.isfinite(grad_norm)):
                if scaler.is_enabled():
                    consecutive_fp16_overflows += 1
                    if consecutive_fp16_overflows > MAX_CONSECUTIVE_FP16_OVERFLOWS:
                        raise FloatingPointError(
                            f"Persistent FP16 nonfinite grad_norm at step {step}"
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    continue
                raise FloatingPointError(f"Nonfinite gradient norm at step {step}")

            consecutive_fp16_overflows = 0
            scaler.step(optimizer)
            scaler.update()

            # Force dreaming shapes gradients, while primary ACT loss selects best checkpoints.
            if best_tracker is not None:
                best_tracker.observe(float(losses.act.detach().item()))

            if step == 1 or step % log_every == 0:
                print(
                    f"step={step} total={losses.total.item():.6f} "
                    f"act={losses.act.item():.6f} force={losses.force.item():.6f} "
                    f"weighted_force={losses.weighted_force.item():.6f} "
                    f"R_F={losses.R_F.item():.6f} lambda_force={lambda_force:g} "
                    f"precision={precision} grad_norm={float(grad_norm):.6f} "
                    f"valid_force_elements={losses.valid_force_elements}",
                    flush=True,
                )

            if wandb_run is not None and (
                step == 1 or step % log_every == 0 or step == steps
            ):
                wandb_run.log(
                    {
                        "loss/total": float(losses.total.detach().item()),
                        "loss/act": float(losses.act.detach().item()),
                        "loss/force": float(losses.force.detach().item()),
                        "loss/weighted_force": float(losses.weighted_force.detach().item()),
                        "loss/R_F": float(losses.R_F.detach().item()),
                        "train/grad_norm": float(grad_norm),
                        "train/lambda_force": lambda_force,
                        "train/valid_force_elements": losses.valid_force_elements,
                    },
                    step=step,
                )

            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(
                    output,
                    model,
                    optimizer,
                    scaler,
                    step,
                    resolved,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    force_normalization=force_normalization,
                )
                if best_tracker is not None and best_tracker.consider(step):
                    if wandb_run is not None:
                        wandb_run.summary["best_step"] = best_tracker.step
                        wandb_run.summary["best_train_act_loss"] = best_tracker.best
    finally:
        model.close()
        if wandb_run is not None:
            wandb_run.finish()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Step 8 Force-Dreaming ACT training."""
    parser = argparse.ArgumentParser(
        prog="touch_runner dream-train",
        description="Fine-tune Force-Conditioned ACT with auxiliary future wrench dreaming",
    )
    parser.add_argument("--config", required=True, help="Path to step8_force_dreaming.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--lambda-force", type=float, choices=_ALLOWED_LAMBDAS)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    train(
        config_path=args.config,
        seed=args.seed,
        max_steps=args.max_steps,
        lambda_force_override=args.lambda_force,
        precision_override=args.precision,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()