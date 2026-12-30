"""Flow Matching (Temporal U-Net + ODE) training, checkpointing, and evaluation CLI.

Handles all three formulations in one unified trainer:
  * Baseline          (6-D state, ``force_dreaming=false``)
  * Force-conditioned (12-D state, ``force_dreaming=false``)
  * Force-dreaming    (12-D state, ``force_dreaming=true``, optional ``model.initial_policy``
                       warm-start + ``lambda_force`` sweep isolation)

Best checkpoint selection tracks the rolling mean of primary ``flow_loss`` (or
``total_loss``) over ``best_window_steps`` at saved steps; it is a training-loss
proxy, NOT held-out validation selection.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import FlowDataset
from .model import FlowConfig, FlowPolicy, resolve_model_directory
from .statistics import (
    fit_training_stats,
    verify_and_attach_force_stats,
    write_stats,
)

Precision = Literal["fp32", "bf16", "fp16"]
MAX_CONSECUTIVE_FP16_OVERFLOWS = 20


def read_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file whose root is a mapping."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if value is None:
        raise ValueError(f"Configuration file is empty: {resolved}")
    if not isinstance(value, dict):
        raise ValueError(f"YAML root must be a mapping: {resolved}")
    return value


def _require_positive_int(mapping: dict[str, Any], key: str, section: str, default: Any = None) -> int:
    raw = mapping.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"{section}.{key} must be a positive integer, got bool")
    try:
        parsed = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{section}.{key} must be a positive integer") from exc
    if parsed < 1:
        raise ValueError(f"{section}.{key} must be positive, got {parsed}")
    return parsed


def _require_nonnegative_int(mapping: dict[str, Any], key: str, section: str, default: int) -> int:
    raw = mapping.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"{section}.{key} must be a nonnegative integer, got bool")
    try:
        parsed = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{section}.{key} must be a nonnegative integer") from exc
    if parsed < 0:
        raise ValueError(f"{section}.{key} must be nonnegative, got {parsed}")
    return parsed


def _require_positive_float(mapping: dict[str, Any], key: str, section: str, default: Any = None) -> float:
    raw = mapping.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"{section}.{key} must be finite and positive, got bool")
    try:
        parsed = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{section}.{key} must be finite and positive") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{section}.{key} must be finite and positive, got {parsed}")
    return parsed


def _require_nonnegative_float(mapping: dict[str, Any], key: str, section: str, default: float) -> float:
    raw = mapping.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"{section}.{key} must be finite and nonnegative, got bool")
    try:
        parsed = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{section}.{key} must be finite and nonnegative") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{section}.{key} must be finite and nonnegative, got {parsed}")
    return parsed


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2) + "\n"
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(serialized)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def policy_from_config(cfg: dict[str, Any]) -> FlowConfig:
    """Resolve and validate ``FlowConfig`` from the YAML ``policy`` and ``dataset`` blocks."""
    policy = dict(cfg["policy"])
    processing = cfg["dataset"].get("image_processing", {})
    if processing is None:
        processing = {}
    if not isinstance(processing, dict):
        raise ValueError("dataset.image_processing must be a YAML mapping")

    enabled = processing.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(
            f"dataset.image_processing.enabled must be boolean, got {enabled!r}"
        )
    mode = str(processing.get("method", "none")).strip().lower() if enabled else "none"
    if mode not in ("none", "dis"):
        raise ValueError(
            f"Only 'none' and 'dis' image_processing methods are supported, got {mode!r}"
        )
    policy["image_processing_method"] = mode

    if "shared_image_encoder" in policy and "separate_rgb_encoders" in policy:
        shared = bool(policy["shared_image_encoder"])
        separate = bool(policy["separate_rgb_encoders"])
        if shared == separate:
            raise ValueError(
                "policy.shared_image_encoder and policy.separate_rgb_encoders "
                "cannot both have the same boolean value"
            )
    else:
        shared = bool(
            policy.get(
                "shared_image_encoder", not policy.get("separate_rgb_encoders", False)
            )
        )
    policy["shared_image_encoder"] = shared
    policy["separate_rgb_encoders"] = not shared

    config = FlowConfig(**policy)
    config.validate()
    return config


def dataset_from_config(cfg: dict[str, Any], model_config: FlowConfig) -> FlowDataset:
    """Construct ``FlowDataset`` from YAML ``dataset`` settings."""
    data = cfg["dataset"]
    fps = _require_positive_int(data, "fps", "dataset", default=60)
    return FlowDataset(
        str(data["repo_id"]),
        Path(data["root"]).expanduser().resolve(),
        model_config,
        fps=fps,
    )


def resolve_precision(
    training_cfg: dict[str, Any],
    override: str | None,
    device: torch.device,
) -> Precision:
    """Resolve AMP precision (default ``fp32`` to preserve original Flow Matching numerics)."""
    requested = str(override or training_cfg.get("precision", "fp32")).strip().lower()
    if requested not in ("fp32", "bf16", "fp16"):
        raise ValueError(f"precision must be fp32, bf16, or fp16, got {requested!r}")
    if device.type != "cuda":
        return "fp32"
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        print("[flow_pkg] BF16 unsupported on this GPU; falling back to FP32", flush=True)
        return "fp32"
    return requested  # type: ignore[return-value]


def autocast_settings(
    precision: Precision,
    device: torch.device,
) -> tuple[bool, torch.dtype]:
    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32
    return True, torch.bfloat16 if precision == "bf16" else torch.float16


def initialize_wandb(cfg: dict[str, Any], seed: int, root: Path) -> Any:
    """Initialize Weights & Biases logging when ``training.wandb`` is true."""
    training = cfg["training"]
    enabled = training.get("wandb", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.wandb must be boolean")
    if not enabled:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("Install wandb or set training.wandb=false") from exc

    mode = str(training.get("wandb_mode", "online")).strip().lower()
    if mode not in ("online", "offline", "disabled"):
        raise ValueError("training.wandb_mode must be online, offline, or disabled")

    default_name = (
        f"{root.parent.parent.name}_{root.parent.name}_seed_{seed}"
        if root.parent.name.startswith("lambda_")
        else f"{root.parent.name}_seed_{seed}"
    )
    return wandb.init(
        project=training.get("wandb_project", "ur5e_flow"),
        entity=training.get("wandb_entity"),
        name=training.get("wandb_run_name") or default_name,
        mode=mode,
        dir=str(root),
        config={**cfg, "seed": seed},
    )


def prepare_training_batch(
    batch: dict[str, Any],
    device: torch.device,
    force_dreaming: bool,
    mode: str,
) -> dict[str, torch.Tensor]:
    """Validate required batch keys and move tensors to ``device``."""
    required = ("state", "left", "right", "action")
    missing = [key for key in required if key not in batch]
    if missing:
        raise KeyError(f"Missing required training batch keys: {missing}")

    data = {key: batch[key].to(device, non_blocking=True) for key in required}
    if mode == "dis":
        for key in ("left_flow", "right_flow"):
            if key not in batch:
                raise KeyError(f"Missing DIS optical-flow batch key: {key}")
            data[key] = batch[key].to(device, non_blocking=True)
    if force_dreaming:
        if "future_ft" not in batch:
            raise KeyError("force_dreaming=true requires 'future_ft' in batch")
        data["future_ft"] = batch["future_ft"].to(device, non_blocking=True)
    for key in ("action_valid", "force_valid"):
        if key in batch:
            data[key] = batch[key].to(device, non_blocking=True)
    return data


def checkpoint_path(root: Path, step: int) -> Path:
    if step < 1:
        raise ValueError("Checkpoint step must be positive")
    return root / "checkpoints" / f"{step:06d}"


def save_checkpoint(model: FlowPolicy, root: Path, step: int) -> Path:
    """Save a numbered checkpoint before making it eligible for best/last selection."""
    destination = checkpoint_path(root, step) / "pretrained_model"
    destination.mkdir(parents=True, exist_ok=False)
    model.save(destination)
    if not (destination / "model.pt").is_file() or not (destination / "config.json").is_file():
        raise RuntimeError(f"Model save produced incomplete checkpoint: {destination}")
    print(f"[Checkpoint] {destination}", flush=True)
    return destination


def update_checkpoint_link(root: Path, name: str, step: int) -> None:
    """Atomically repoint ``checkpoints/{best,last}`` to a completed numbered checkpoint."""
    if name not in ("best", "last"):
        raise ValueError("Only 'best' and 'last' checkpoint links are supported")
    checkpoints = root / "checkpoints"
    numbered = checkpoint_path(root, step)
    if not (numbered / "pretrained_model").is_dir():
        raise FileNotFoundError(f"Incomplete numbered checkpoint: {numbered}")

    link = checkpoints / name
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f"Refusing to replace non-symlink path: {link}")

    pending = checkpoints / f"{name}_pending"
    if pending.is_symlink():
        pending.unlink()
    elif pending.exists():
        raise FileExistsError(f"Unexpected pending checkpoint path: {pending}")

    pending.symlink_to(numbered.name, target_is_directory=True)
    os.replace(pending, link)


def save_best_checkpoint(
    model: FlowPolicy,
    root: Path,
    step: int,
    score: float,
    metric: str,
    window_steps: int = 100,
) -> None:
    """Point ``checkpoints/best`` at an existing numbered checkpoint without duplicating weights.

    The ``model`` argument is retained for signature compatibility with existing callers.
    Scores are rolling training losses, not held-out validation metrics.
    """
    _ = model
    if not math.isfinite(score) or window_steps < 1:
        raise ValueError("Invalid best checkpoint score or window_steps")
    update_checkpoint_link(root, "best", step)

    report = {
        "step": step,
        "metric": metric,
        "score": score,
        "window_steps": window_steps,
        "selection_source": "rolling_training_loss",
        "warning": "Not a validation-selected checkpoint",
    }
    _write_json_atomic(root / "checkpoints" / "best_metric.json", report)
    print(f"[Best] step={step} {metric}={score:.6f}", flush=True)


def prepare_output(root: Path, seed: int, overwrite: bool, dry_run: bool) -> None:
    """Reject unsafe output paths and leave disk untouched during ``--dry-run``."""
    if isinstance(seed, bool) or seed < 0 or root.name != f"seed_{seed}" or root.is_symlink():
        raise ValueError(f"Unsafe output directory: {root}")
    if root.exists():
        if dry_run:
            print(f"[Dry run] Preserving existing output: {root}", flush=True)
            return
        if not overwrite:
            raise FileExistsError(f"{root} exists; pass --overwrite")
        if not root.is_dir():
            raise ValueError(f"Output exists and is not a directory: {root}")
        shutil.rmtree(root)
    if not dry_run:
        root.mkdir(parents=True, exist_ok=False)


def _nonfinite_gradient_names(model: torch.nn.Module) -> list[str]:
    return [
        name
        for name, param in model.named_parameters()
        if param.grad is not None and not torch.isfinite(param.grad).all()
    ]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_initial_policy(cfg: dict[str, Any]) -> Path | None:
    """Resolve optional ``model.initial_policy`` for fine-tuning / force dreaming."""
    model_section = cfg.get("model")
    if model_section is None:
        return None
    if not isinstance(model_section, dict):
        raise ValueError("Configuration section 'model' must be a mapping")
    raw_path = model_section.get("initial_policy")
    if raw_path is None or str(raw_path).strip() == "":
        return None
    return resolve_model_directory(str(raw_path))


def train(args: argparse.Namespace) -> None:
    """Run Flow Matching training (baseline, force-conditioned, or force-dreaming)."""
    if isinstance(args.seed, bool) or args.seed < 0:
        raise ValueError(f"seed must be a nonnegative integer, got {args.seed!r}")

    cfg = read_config(args.config)
    policy_config = policy_from_config(cfg)
    training = cfg["training"]

    steps = _require_positive_int(
        {"steps": args.max_steps if args.max_steps is not None else training.get("steps")},
        "steps",
        "training",
    )
    batch_size = _require_positive_int(training, "batch_size", "training", default=16)
    workers = _require_nonnegative_int(training, "num_workers", "training", default=2)
    lr = _require_positive_float(training, "lr", "training", default=1e-4)
    weight_decay = _require_nonnegative_float(
        training, "weight_decay", "training", default=1e-4
    )
    grad_clip = _require_positive_float(
        training, "grad_clip_norm", "training", default=1.0
    )
    selection_window = _require_positive_int(
        training, "best_window_steps", "training", default=100
    )
    log_every = _require_positive_int(
        training, "log_every_steps", "training", default=100
    )
    checkpoint_every = _require_positive_int(
        training, "checkpoint_every_steps", "training", default=5000
    )

    # CLI --lambda-force overrides YAML without mutating the source file on disk.
    default_lambda = 0.001 if policy_config.force_dreaming else 0.0
    weight = _require_nonnegative_float(
        {
            "lambda_force": (
                args.lambda_force
                if args.lambda_force is not None
                else training.get("lambda_force", default_lambda)
            )
        },
        "lambda_force",
        "training",
        default=default_lambda,
    )
    if args.lambda_force is not None and not policy_config.force_dreaming:
        raise ValueError("--lambda-force requires policy.force_dreaming=true")
    cfg["training"]["lambda_force"] = weight

    best_metric = str(training.get("best_metric", "flow_loss")).strip()
    if best_metric not in ("flow_loss", "total_loss"):
        raise ValueError("training.best_metric must be 'flow_loss' or 'total_loss'")

    device = torch.device(str(training.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is false")

    precision = resolve_precision(
        training, getattr(args, "precision", None), device
    )
    amp_enabled, amp_dtype = autocast_settings(precision, device)

    # Validate dataset metadata and optional initial_policy BEFORE touching outputs.
    dataset_root = Path(cfg["dataset"]["root"]).expanduser().resolve()
    if not (dataset_root / "meta" / "info.json").is_file():
        raise FileNotFoundError(
            f"LeRobot dataset metadata not found: {dataset_root / 'meta' / 'info.json'}"
        )
    initial_policy_dir = _resolve_initial_policy(cfg)

    output_base = Path(cfg["output"]["directory"]).expanduser().resolve()
    # Isolate force-dreaming lambda sweeps so different weights never collide.
    if policy_config.force_dreaming:
        output_base = output_base / f"lambda_{weight:g}"
    root = output_base / f"seed_{args.seed}"

    preflight = {
        "config": str(Path(args.config).expanduser().resolve()),
        "dataset_root": str(dataset_root),
        "initial_policy": str(initial_policy_dir) if initial_policy_dir else None,
        "output": str(root),
        "state_dim": policy_config.state_dim,
        "action_dim": policy_config.action_dim,
        "image_mode": policy_config.image_processing_method,
        "image_normalization": policy_config.image_normalization,
        "normalization_mode": policy_config.normalization_mode,
        "force_dreaming": policy_config.force_dreaming,
        "lambda_force": weight,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "grad_clip_norm": grad_clip,
        "precision": precision,
        "seed": args.seed,
        "device": str(device),
    }
    print(json.dumps(preflight, indent=2), flush=True)

    # True dry run validates config/paths without decoding data or mutating disk.
    if getattr(args, "dry_run", False):
        prepare_output(root, args.seed, args.overwrite, dry_run=True)
        return

    _seed_everything(args.seed)
    dataset = dataset_from_config(cfg, policy_config)
    if len(dataset) < batch_size:
        raise ValueError(
            f"Dataset length ({len(dataset)}) is smaller than batch_size ({batch_size})"
        )

    model = FlowPolicy(policy_config)
    if policy_config.shared_image_encoder:
        assert model.left_image_encoder is model.right_image_encoder
        if policy_config.image_processing_method == "dis":
            assert model.left_flow_encoder is model.left_image_encoder
            assert model.right_flow_encoder is model.left_image_encoder

    # Load pretrained backbone (if configured) and fit/verify normalization stats
    # BEFORE deleting any existing output directory under --overwrite.
    if initial_policy_dir is not None:
        source_cfg = model.load_pretrained_backbone(initial_policy_dir)
        print(
            f"[flow_pkg] Warm-started from {initial_policy_dir} "
            f"(source force_dreaming={source_cfg.force_dreaming})",
            flush=True,
        )
        stats = verify_and_attach_force_stats(model, dataset)
    else:
        stats = fit_training_stats(model, dataset)

    prepare_output(root, args.seed, args.overwrite, dry_run=False)
    with (root / "training_config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False)
    write_stats(root / "training_normalization_stats.json", stats)

    model = model.to(device).train()
    # drop_last=True prevents a trailing size-1 minibatch from crashing ResNet BatchNorm.
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(precision == "fp16" and device.type == "cuda")
    )

    loss_window: deque[float] = deque(maxlen=selection_window)
    best_score = float("inf")
    run = initialize_wandb(cfg, args.seed, root)
    start_time = time.perf_counter()
    interval_start = start_time
    seen_samples = 0
    consecutive_fp16_overflows = 0
    iterator = iter(loader)

    try:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            data = prepare_training_batch(
                batch,
                device,
                policy_config.force_dreaming,
                policy_config.image_processing_method,
            )
            seen_samples += int(data["state"].shape[0])

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                total, flow, force = model(
                    data["state"],
                    data["left"],
                    data["right"],
                    data["action"],
                    left_flow=data.get("left_flow"),
                    right_flow=data.get("right_flow"),
                    future_ft=data.get("future_ft"),
                    force_weight=weight,
                    action_mask=data.get("action_valid"),
                    force_mask=data.get("force_valid"),
                )

            if not all(bool(torch.isfinite(x).all()) for x in (total, flow, force)):
                raise FloatingPointError(f"Non-finite loss at step {step}")

            scaler.scale(total).backward()
            scaler.unscale_(optimizer)

            bad_grads = _nonfinite_gradient_names(model)
            if bad_grads:
                if scaler.is_enabled():
                    consecutive_fp16_overflows += 1
                    if consecutive_fp16_overflows > MAX_CONSECUTIVE_FP16_OVERFLOWS:
                        raise FloatingPointError(
                            f"Persistent FP16 gradient overflow at step {step}: "
                            f"{bad_grads[:20]}"
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    continue
                raise FloatingPointError(
                    f"Non-finite gradients at step {step}; first parameters: {bad_grads[:20]}"
                )

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if not bool(torch.isfinite(grad_norm)):
                if scaler.is_enabled():
                    consecutive_fp16_overflows += 1
                    if consecutive_fp16_overflows > MAX_CONSECUTIVE_FP16_OVERFLOWS:
                        raise FloatingPointError(
                            f"Persistent FP16 non-finite grad_norm at step {step}"
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    continue
                raise FloatingPointError(f"Non-finite gradient norm at step {step}")

            consecutive_fp16_overflows = 0
            scaler.step(optimizer)
            scaler.update()

            if step == 1 or step % log_every == 0 or step == steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                weighted = float(model.last_weighted_force.item())
                ratio = float(model.last_R_F.item())
                metrics = {
                    "train/loss": float(total.detach().item()),
                    "train/flow_loss": float(flow.detach().item()),
                    "train/force_loss": float(force.detach().item()),
                    "loss/weighted_force": weighted,
                    "loss/R_F": ratio,
                    "train/lambda_force": weight,
                    "train/grad_norm": float(grad_norm.item()),
                    "train/learning_rate": lr,
                    "train/samples_per_second": seen_samples
                    / max(now - interval_start, 1e-9),
                    "train/elapsed_seconds": now - start_time,
                }
                print(
                    f"step={step}/{steps} flow={metrics['train/flow_loss']:.6f} "
                    f"force={metrics['train/force_loss']:.6f} R_F={ratio:.6f} "
                    f"grad={metrics['train/grad_norm']:.4f}",
                    flush=True,
                )
                if run is not None:
                    run.log(metrics, step=step)
                interval_start = time.perf_counter()
                seen_samples = 0

            # Track every step in rolling window; only promote fully saved checkpoints.
            step_score = (
                float(flow.detach().item())
                if best_metric == "flow_loss"
                else float(total.detach().item())
            )
            if not math.isfinite(step_score):
                raise FloatingPointError(f"Non-finite selection loss at step {step}")
            loss_window.append(step_score)

            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(model, root, step)
                rolling_score = float(np.mean(loss_window))
                if rolling_score < best_score:
                    save_best_checkpoint(
                        model,
                        root,
                        step,
                        rolling_score,
                        best_metric,
                        selection_window,
                    )
                    best_score = rolling_score
                    if run is not None:
                        run.summary["best_step"] = step
                        run.summary["best_score"] = best_score
                        run.summary["best_metric"] = best_metric
                update_checkpoint_link(root, "last", step)

        if run is not None:
            run.summary["completed_steps"] = steps
    finally:
        if run is not None:
            run.finish()


def evaluate(args: argparse.Namespace) -> None:
    """Delegate offline evaluation + figure generation to ``evaluate_figures``."""
    from .evaluate_figures import evaluate_with_figures

    evaluate_with_figures(args)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``flow_runner``."""
    parser = argparse.ArgumentParser(
        prog="flow_runner",
        description="Conditional Flow Matching (Temporal U-Net + ODE) trainer and evaluator",
    )
    subs = parser.add_subparsers(dest="command", required=True)

    train_parser = subs.add_parser("train", help="Train a Flow Matching policy")
    train_parser.add_argument("--config", required=True, help="Path to train_*.yaml")
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--max-steps", type=int)
    train_parser.add_argument(
        "--lambda-force",
        type=float,
        default=None,
        help="Override training.lambda_force for force dreaming",
    )
    train_parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    train_parser.add_argument("--overwrite", action="store_true")
    train_parser.add_argument("--dry-run", action="store_true")
    train_parser.set_defaults(func=train)

    eval_parser = subs.add_parser("evaluate", help="Evaluate a trained Flow Matching policy")
    eval_parser.add_argument("--config", required=True)
    eval_parser.set_defaults(func=evaluate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()