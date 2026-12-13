"""Flow training and deterministic-noise evaluation with model-owned MEAN_STD."""

from __future__ import annotations

import argparse
import json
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


# ============================================================
# Configuration
# ============================================================

def read_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""

    with open(path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    return config


def dataset_from_config(
    cfg: dict[str, Any],
    model_config: FlowConfig,
) -> FlowDataset:
    """Construct the dataset using the existing FlowDataset interface."""

    data_cfg = cfg["dataset"]

    return FlowDataset(
        data_cfg["repo_id"],
        data_cfg["root"],
        model_config,
        int(data_cfg.get("fps", 60)),
    )


def resolve_device(name: str) -> torch.device:
    """Validate and return the requested PyTorch device."""

    device = torch.device(name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device '{name}' requested, but CUDA is unavailable."
        )

    return device


def synchronize_device(device: torch.device) -> None:
    """Synchronize CUDA when accurate timing is required."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ============================================================
# Weights & Biases
# ============================================================

def initialize_wandb(
    cfg: dict[str, Any],
    seed: int,
    output_dir: Path,
):
    """Initialize W&B only when training.wandb is true."""

    training_cfg = cfg["training"]
    enabled = training_cfg.get("wandb", False)

    if not isinstance(enabled, bool):
        raise ValueError(
            "training.wandb must be a YAML boolean: true or false."
        )

    if not enabled:
        print("[W&B] Disabled.", flush=True)
        return None

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B is enabled but not installed. "
            "Install it using: python3 -m pip install wandb"
        ) from exc

    project = training_cfg.get("wandb_project", "flow_policy")
    entity = training_cfg.get("wandb_entity")
    run_name = training_cfg.get("wandb_run_name")

    if not run_name:
        experiment = Path(cfg["output"]["directory"]).name
        run_name = f"{experiment}_seed_{seed}"

    mode = training_cfg.get("wandb_mode", "online")

    if mode not in ("online", "offline", "disabled"):
        raise ValueError(
            "training.wandb_mode must be online, offline, or disabled."
        )

    run = wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        dir=str(output_dir),
        config={
            **cfg,
            "seed": seed,
        },
        mode=mode,
    )

    if run is None:
        raise RuntimeError("W&B initialization returned no run.")

    print(
        f"[W&B] Initialized: {run_name} (mode={mode})",
        flush=True,
    )

    return run


# ============================================================
# Training utilities
# ============================================================

def next_batch(iterator, loader):
    """Retrieve the next batch, restarting the loader when exhausted."""

    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        batch = next(iterator)

    return batch, iterator


def prepare_training_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
    force_dreaming: bool,
) -> dict[str, Any]:
    """Move model inputs and optional masks to the training device."""

    inputs = [
        batch[key].to(device, non_blocking=True)
        for key in ("state", "left", "right", "action")
    ]

    future_ft = None
    if force_dreaming:
        future_ft = batch["future_ft"].to(
            device,
            non_blocking=True,
        )

    action_mask = None
    if "action_valid" in batch:
        action_mask = batch["action_valid"].to(
            device,
            non_blocking=True,
        )

    force_mask = None
    if "force_valid" in batch:
        force_mask = batch["force_valid"].to(
            device,
            non_blocking=True,
        )

    return {
        "inputs": inputs,
        "future_ft": future_ft,
        "action_mask": action_mask,
        "force_mask": force_mask,
        "batch_size": int(inputs[0].shape[0]),
    }


def save_checkpoint(
    model: FlowPolicy,
    root: Path,
    step: int,
) -> None:
    """Save a numbered checkpoint using the existing model format."""

    path = (
        root
        / "checkpoints"
        / f"{step:06d}"
        / "pretrained_model"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)

    print(f"[Checkpoint] Saved: {path}", flush=True)


def save_last_checkpoint(
    model: FlowPolicy,
    root: Path,
) -> None:
    """Save the latest model using the existing checkpoint convention."""

    path = root / "checkpoints" / "last" / "pretrained_model"

    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)

    print(f"[Checkpoint] Saved: {path}", flush=True)


def log_training_metrics(
    *,
    step: int,
    total_steps: int,
    total_loss: torch.Tensor,
    flow_loss: torch.Tensor,
    force_loss: torch.Tensor,
    grad_norm: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    samples_per_second: float,
    elapsed_seconds: float,
    wandb_run,
) -> None:
    """Print training metrics and optionally send them to W&B."""

    metrics = {
        "train/loss": float(total_loss.detach().item()),
        "train/flow_loss": float(flow_loss.detach().item()),
        "train/force_loss": float(force_loss.detach().item()),
        "train/grad_norm": float(grad_norm.detach().item()),
        "train/learning_rate": float(
            optimizer.param_groups[0]["lr"]
        ),
        "train/samples_per_second": float(samples_per_second),
        "train/elapsed_seconds": float(elapsed_seconds),
    }

    print(
        f"step={step}/{total_steps} "
        f"loss={metrics['train/loss']:.6f} "
        f"flow={metrics['train/flow_loss']:.6f} "
        f"force={metrics['train/force_loss']:.6f} "
        f"grad={metrics['train/grad_norm']:.4f} "
        f"speed={samples_per_second:.2f} samples/s",
        flush=True,
    )

    if wandb_run is not None:
        wandb_run.log(metrics, step=step)


# ============================================================
# Training
# ============================================================

def train(args: argparse.Namespace) -> None:
    """Train FlowPolicy with model-owned MEAN_STD normalization."""

    cfg = read_config(args.config)

    training_cfg = cfg["training"]
    policy_config = FlowConfig(**cfg["policy"])

    steps = int(
        args.max_steps
        if args.max_steps is not None
        else training_cfg["steps"]
    )

    batch_size = int(training_cfg.get("batch_size", 16))
    num_workers = int(training_cfg.get("num_workers", 2))
    learning_rate = float(training_cfg.get("lr", 1e-4))
    lambda_force = float(training_cfg.get("lambda_force", 0.05))
    grad_clip_norm = float(training_cfg.get("grad_clip_norm", 1.0))

    checkpoint_every = int(
        training_cfg.get("checkpoint_every_steps", 5000)
    )

    log_every = int(
        training_cfg.get("log_every_steps", 100)
    )

    if steps <= 0:
        raise ValueError("training.steps must be positive.")

    if batch_size <= 0:
        raise ValueError("training.batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("training.num_workers cannot be negative.")

    if learning_rate <= 0:
        raise ValueError("training.lr must be positive.")

    if grad_clip_norm <= 0:
        raise ValueError("training.grad_clip_norm must be positive.")

    if checkpoint_every <= 0:
        raise ValueError(
            "training.checkpoint_every_steps must be positive."
        )

    if log_every <= 0:
        raise ValueError("training.log_every_steps must be positive.")

    device = resolve_device(training_cfg.get("device", "cuda"))

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = dataset_from_config(cfg, policy_config)

    if len(dataset) == 0:
        raise ValueError("Training dataset is empty.")

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    root = (
        Path(cfg["output"]["directory"])
        / f"seed_{args.seed}"
    )

    if root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{root} already exists; use --overwrite."
            )

        shutil.rmtree(root)

    root.mkdir(parents=True, exist_ok=True)

    # Preserve the exact configuration used for this run.
    shutil.copy2(args.config, root / "training_config.yaml")

    # --------------------------------------------------------
    # Model-owned normalization
    # --------------------------------------------------------

    model = FlowPolicy(policy_config)

    stats = fit_training_stats(model, dataset)

    write_stats(
        root / "training_normalization_stats.json",
        stats,
    )

    model = model.to(device)
    model.train()

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    # --------------------------------------------------------
    # W&B
    # --------------------------------------------------------

    wandb_run = initialize_wandb(
        cfg=cfg,
        seed=args.seed,
        output_dir=root,
    )

    print(
        f"[Training] device={device} "
        f"dataset_size={len(dataset)} "
        f"batch_size={batch_size} "
        f"steps={steps} "
        f"force_dreaming={policy_config.force_dreaming}",
        flush=True,
    )

    iterator = iter(loader)

    training_start = time.perf_counter()
    logging_start = training_start
    interval_samples = 0

    # --------------------------------------------------------
    # Main training loop
    # --------------------------------------------------------

    try:
        for step in range(1, steps + 1):

            batch, iterator = next_batch(iterator, loader)

            prepared = prepare_training_batch(
                batch,
                device,
                policy_config.force_dreaming,
            )

            interval_samples += prepared["batch_size"]

            optimizer.zero_grad(set_to_none=True)

            total_loss, flow_loss, force_loss = model(
                *prepared["inputs"],
                future_ft=prepared["future_ft"],
                force_weight=lambda_force,
                action_mask=prepared["action_mask"],
                force_mask=prepared["force_mask"],
            )

            if not torch.isfinite(total_loss).all():
                raise RuntimeError(
                    f"Nonfinite training loss at step {step}."
                )

            total_loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                grad_clip_norm,
                error_if_nonfinite=True,
            )

            optimizer.step()

            # ------------------------------------------------
            # Logging
            # ------------------------------------------------

            should_log = (
                step == 1
                or step % log_every == 0
                or step == steps
            )

            if should_log:
                synchronize_device(device)

                now = time.perf_counter()
                interval_seconds = max(
                    now - logging_start,
                    1e-9,
                )

                samples_per_second = (
                    interval_samples / interval_seconds
                )

                elapsed_seconds = now - training_start

                log_training_metrics(
                    step=step,
                    total_steps=steps,
                    total_loss=total_loss,
                    flow_loss=flow_loss,
                    force_loss=force_loss,
                    grad_norm=grad_norm,
                    optimizer=optimizer,
                    samples_per_second=samples_per_second,
                    elapsed_seconds=elapsed_seconds,
                    wandb_run=wandb_run,
                )

                logging_start = time.perf_counter()
                interval_samples = 0

            # ------------------------------------------------
            # Checkpointing
            # ------------------------------------------------

            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(model, root, step)

        # ----------------------------------------------------
        # Final checkpoint
        # ----------------------------------------------------

        save_last_checkpoint(model, root)

        total_time = time.perf_counter() - training_start

        print(
            f"[Training] Completed {steps} steps "
            f"in {total_time:.2f} seconds. "
            f"Output: {root}",
            flush=True,
        )

        if wandb_run is not None:
            wandb_run.summary["completed_steps"] = steps
            wandb_run.summary["training_seconds"] = total_time

    finally:
        if wandb_run is not None:
            wandb_run.finish()


# ============================================================
# Deterministic-noise evaluation
# ============================================================

# ============================================================
# Deterministic-noise evaluation and visualization
# ============================================================


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate FlowPolicy and generate publication-ready figures.

    Evaluation includes:
      - Deterministic-noise action prediction
      - Action prediction error
      - Sampling uncertainty
      - Joint-angle reconstruction
      - Joint-angle reconstruction error
      - Future F/T prediction for force-dreaming models

    All figures are generated by evaluate_figures.py
    and evaluation_plots.py.
    """

    from .evaluate_figures import (
        evaluate_with_figures,
    )

    evaluate_with_figures(args)

# ============================================================
# Command-line interface
# ============================================================

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="flow_runner",
        description=(
            "FlowPolicy training and deterministic-noise evaluation."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # --------------------------------------------------------
    # Train command
    # --------------------------------------------------------

    train_parser = subparsers.add_parser(
        "train",
        help="Train a FlowPolicy model.",
    )

    train_parser.add_argument(
        "--config",
        required=True,
        help="Path to the training YAML configuration.",
    )

    train_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )

    train_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override training.steps from YAML.",
    )

    train_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing seed output directory.",
    )

    train_parser.set_defaults(func=train)

    # --------------------------------------------------------
    # Evaluate command
    # --------------------------------------------------------

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate FlowPolicy checkpoints.",
    )

    evaluate_parser.add_argument(
        "--config",
        required=True,
        help="Path to the evaluation YAML configuration.",
    )

    evaluate_parser.set_defaults(func=evaluate)

    # --------------------------------------------------------
    # Dispatch
    # --------------------------------------------------------

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()