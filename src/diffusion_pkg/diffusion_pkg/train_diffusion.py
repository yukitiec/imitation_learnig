"""LeRobot Diffusion Policy (Temporal U-Net + DDIM) launcher with checkpoint recovery.

Handles both:
  * Baseline Diffusion Policy (6-D ``observation.state`` = ``q_robot``)
  * Force-Conditioned Diffusion Policy (12-D ``observation.state`` = ``[q_robot, ft]``)

LeRobot owns creation of ``output_dir`` (it refuses to launch if ``output_dir``
already exists). Training logs and pending manifests therefore live beside
``output_dir`` until training succeeds, after which they are moved inside and
a best-effort training-loss ``checkpoints/best`` symlink is selected without
ever invalidating a completed run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import atomic_symlink, load_yaml, write_json
from .image_features import resolve_image_mode, validate_dataset_images

DEFAULT_DOWN_DIMS: tuple[int, ...] = (512, 1024, 2048)
WEIGHT_FILES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)
STEP_PATTERN = re.compile(
    r"\b(?:step|steps|update|updates)\s*[:=]\s*(\d+(?:\.\d+)?)([KM]?)\b",
    re.IGNORECASE,
)
LOSS_PATTERN = re.compile(
    r"\b(?:train[/_]loss|loss)\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
ALLOWED_STATE_DIMS: frozenset[int] = frozenset({6, 12})


@dataclass(frozen=True)
class ResolvedTraining:
    """Validated Diffusion Policy training specification passed to ``lerobot-train``."""

    dataset_repo_id: str
    dataset_root: Path
    output_dir: Path
    seed: int
    steps: int
    horizon: int
    n_obs_steps: int
    n_action_steps: int
    num_inference_steps: int
    noise_scheduler_type: str
    down_dims: tuple[int, ...]
    image_mode: str
    image_features: tuple[str, ...]
    state_dim: int
    action_dim: int


def cli_flag(name: str, value: Any) -> str:
    """Format a ``--key=value`` argument compatible with LeRobot's Draccus CLI."""
    formatted = str(value).lower() if isinstance(value, bool) else value
    return f"--{name}={formatted}"


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"'{key}' must be a YAML mapping")
    return value


def positive_int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{section}.{key} must be a positive integer, got bool")
    try:
        parsed = int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{section}.{key} must be a positive integer") from exc
    if parsed < 1:
        raise ValueError(f"{section}.{key} must be positive, got {parsed}")
    return parsed


def parse_down_dims(policy: dict[str, Any]) -> tuple[int, ...]:
    """Validate Temporal U-Net channel schedule ``policy.down_dims``."""
    raw = policy.get("down_dims", DEFAULT_DOWN_DIMS)
    if not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError("policy.down_dims must be a nonempty list of positive integers")
    if any(isinstance(value, bool) for value in raw):
        raise ValueError("policy.down_dims entries must be integers, not booleans")
    dims = tuple(int(value) for value in raw)
    if any(value < 1 for value in dims):
        raise ValueError(f"policy.down_dims entries must be positive, got {dims}")
    return dims


def downsampling_factor(down_dims: tuple[int, ...]) -> int:
    """Return the temporal U-Net downsampling multiple ``2 ** len(down_dims)``."""
    return 2 ** len(down_dims)


def validate_policy_shape(
    *,
    horizon: int,
    n_obs_steps: int,
    n_action_steps: int,
    down_dims: tuple[int, ...],
) -> None:
    """Verify Temporal U-Net divisibility and observation/execution horizon bounds.

    Diffusion Policy predicts ``horizon`` steps starting at ``t - n_obs_steps + 1``
    and executes ``n_action_steps`` starting at ``t``, so:
      1. ``horizon`` must be divisible by ``2 ** len(down_dims)``.
      2. ``n_obs_steps <= horizon`` and ``n_action_steps <= horizon - n_obs_steps + 1``.
    """
    factor = downsampling_factor(down_dims)
    if horizon % factor != 0:
        raise ValueError(
            f"policy.horizon={horizon} must be divisible by {factor} "
            f"(2 ** len(down_dims) for down_dims={list(down_dims)})"
        )
    max_action_steps = horizon - n_obs_steps + 1
    if n_obs_steps > horizon or n_action_steps > max_action_steps:
        raise ValueError(
            f"Invalid window for horizon={horizon}: n_obs_steps={n_obs_steps}, "
            f"n_action_steps={n_action_steps} (max executable={max_action_steps})"
        )


def _validate_state_and_action_schema(dataset_root: Path) -> tuple[int, int]:
    """Verify LeRobot ``meta/info.json`` declares 6-D/12-D state and 6-D action."""
    info_path = dataset_root / "meta" / "info.json"
    metadata = json.loads(info_path.read_text(encoding="utf-8"))
    features = metadata.get("features", {})

    state_shape = features.get("observation.state", {}).get("shape")
    action_shape = features.get("action", {}).get("shape")
    if (
        not isinstance(state_shape, list)
        or len(state_shape) != 1
        or int(state_shape[0]) not in ALLOWED_STATE_DIMS
    ):
        raise ValueError(
            f"Diffusion dataset must expose 6-D or 12-D observation.state; got {state_shape}"
        )
    if action_shape != [6]:
        raise ValueError(
            f"Diffusion dataset must expose 6-D velocity action; got {action_shape}"
        )
    return int(state_shape[0]), int(action_shape[0])


def resolve(
    config_path: str,
    seed: int,
    max_steps: int | None,
) -> tuple[dict[str, Any], ResolvedTraining]:
    """Load and validate a Diffusion Policy YAML config and its target dataset."""
    if isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a nonnegative integer, got {seed!r}")

    config = load_yaml(config_path)
    dataset = require_mapping(config, "dataset")
    policy = require_mapping(config, "policy")
    training = require_mapping(config, "training")
    output = require_mapping(config, "output")

    dataset_root = Path(dataset["root"]).expanduser().resolve()
    if not (dataset_root / "meta" / "info.json").is_file():
        raise FileNotFoundError(dataset_root / "meta" / "info.json")

    image_mode = resolve_image_mode(dataset)
    if policy.get("shared_image_encoder", True) is not True:
        raise ValueError(
            "policy.shared_image_encoder must be true (LeRobot Diffusion uses a shared RGB encoder)"
        )

    image_info = validate_dataset_images(
        dataset_root, expected_mode=image_mode, shared_encoder=True
    )
    state_dim, action_dim = _validate_state_and_action_schema(dataset_root)

    horizon = positive_int(policy, "horizon", "policy")
    n_obs_steps = positive_int(policy, "n_obs_steps", "policy")
    n_action_steps = positive_int(policy, "n_action_steps", "policy")
    num_inference_steps = positive_int(policy, "num_inference_steps", "policy")
    down_dims = parse_down_dims(policy)
    validate_policy_shape(
        horizon=horizon,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        down_dims=down_dims,
    )

    scheduler = str(policy.get("noise_scheduler_type", "DDIM")).strip().upper()
    if scheduler not in ("DDIM", "DDPM"):
        raise ValueError(
            f"policy.noise_scheduler_type must be DDIM or DDPM, got {scheduler!r}"
        )

    steps = positive_int(
        {"steps": max_steps if max_steps is not None else training.get("steps")},
        "steps",
        "training",
    )
    output_dir = Path(output["directory"]).expanduser().resolve() / f"seed_{seed}"

    resolved = ResolvedTraining(
        dataset_repo_id=str(dataset["repo_id"]),
        dataset_root=dataset_root,
        output_dir=output_dir,
        seed=int(seed),
        steps=steps,
        horizon=horizon,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        num_inference_steps=num_inference_steps,
        noise_scheduler_type=scheduler,
        down_dims=down_dims,
        image_mode=image_mode,
        image_features=tuple(image_info["image_features"]),
        state_dim=state_dim,
        action_dim=action_dim,
    )
    return config, resolved


def build_command(config: dict[str, Any], resolved: ResolvedTraining) -> list[str]:
    """Assemble the ``lerobot-train`` CLI command for Diffusion Policy."""
    training = config["training"]
    output = config["output"]

    wandb_enabled = bool(training.get("wandb", False))
    command = [
        "lerobot-train",
        cli_flag("dataset.repo_id", resolved.dataset_repo_id),
        cli_flag("dataset.root", resolved.dataset_root),
        cli_flag("policy.type", "diffusion"),
        cli_flag("policy.device", training.get("device", "cuda")),
        cli_flag("policy.push_to_hub", False),
        cli_flag("policy.horizon", resolved.horizon),
        cli_flag("policy.n_obs_steps", resolved.n_obs_steps),
        cli_flag("policy.n_action_steps", resolved.n_action_steps),
        cli_flag("policy.num_inference_steps", resolved.num_inference_steps),
        cli_flag("policy.noise_scheduler_type", resolved.noise_scheduler_type),
        cli_flag("batch_size", positive_int(training, "batch_size", "training")),
        cli_flag("steps", resolved.steps),
        cli_flag("log_freq", positive_int(training, "log_every_steps", "training")),
        cli_flag("save_freq", positive_int(training, "checkpoint_every_steps", "training")),
        cli_flag("output_dir", resolved.output_dir),
        cli_flag(
            "job_name",
            f"{output.get('job_name', 'ur5e_diffusion')}_seed_{resolved.seed}",
        ),
        cli_flag("seed", resolved.seed),
        cli_flag("wandb.enable", wandb_enabled),
    ]

    wandb_project = training.get("wandb_project")
    if wandb_enabled and isinstance(wandb_project, str) and wandb_project.strip():
        command.append(cli_flag("wandb.project", wandb_project.strip()))

    if resolved.down_dims != DEFAULT_DOWN_DIMS:
        formatted_dims = "[" + ",".join(str(dim) for dim in resolved.down_dims) + "]"
        command.append(cli_flag("policy.down_dims", formatted_dims))

    # Surface a clear note if optimizer keys are uncommented in YAML, since
    # LeRobot Diffusion uses its internal optimizer preset unless forwarded.
    ignored_opt_keys = [
        key
        for key in ("learning_rate", "weight_decay", "max_grad_norm")
        if key in training
    ]
    if ignored_opt_keys:
        print(
            "[train_diffusion] Note: training keys "
            f"{ignored_opt_keys} are not forwarded to lerobot-train "
            "(LeRobot Diffusion uses its built-in optimizer schedule).",
            flush=True,
        )
    return command


def prepare_output(path: Path, *, overwrite: bool, dry_run: bool) -> None:
    """Validate seed output path before launch without creating ``output_dir``.

    ``--overwrite`` is confined to a ``seed_<N>`` directory and never removes a
    symlink or runs before preflight validation succeeds.
    """
    if not re.fullmatch(r"seed_\d+", path.name) or path.is_symlink():
        raise ValueError(f"Unsafe output path: {path}")
    if not path.exists():
        return
    if dry_run:
        print(f"Dry run: preserving {path}", flush=True)
        return
    if not overwrite:
        raise FileExistsError(f"Output exists: {path}; pass --overwrite")
    if not path.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {path}")
    shutil.rmtree(path)


def run_and_capture_training(command: list[str], output_dir: Path) -> Path:
    """Run ``lerobot-train``, teeing output to a sibling log moved inside on success."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    sibling_log = output_dir.parent / f"{output_dir.name}_lerobot_training.log"

    with sibling_log.open("w", encoding="utf-8") as logfile:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                logfile.write(line)
            exit_code = process.wait()

    if exit_code != 0:
        raise RuntimeError(
            f"lerobot-train failed with exit code {exit_code}; see {sibling_log}"
        )
    if not output_dir.is_dir():
        raise RuntimeError(f"LeRobot did not create output directory: {output_dir}")

    final_log = output_dir / "lerobot_training.log"
    shutil.move(str(sibling_log), str(final_log))
    return final_log


def parse_training_losses(log_path: Path) -> dict[int, float]:
    """Extract ``{step: train_loss}`` pairs from LeRobot console logs."""
    if not log_path.is_file():
        return {}

    losses: dict[int, float] = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        lowered = line.lower()
        if any(term in lowered for term in ("eval/loss", "validation_loss", "val/loss")):
            continue
        step_match = STEP_PATTERN.search(line)
        loss_match = LOSS_PATTERN.search(line)
        if not (step_match and loss_match):
            continue

        scale = {"": 1, "K": 1_000, "M": 1_000_000}[step_match.group(2).upper()]
        scaled_step = float(step_match.group(1)) * scale
        loss_val = float(loss_match.group(1))
        if math.isfinite(scaled_step) and scaled_step.is_integer() and math.isfinite(loss_val):
            losses[int(scaled_step)] = loss_val
    return losses


def find_saved_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """Return sorted ``(step, pretrained_model_dir)`` pairs for numbered checkpoints."""
    base = output_dir / "checkpoints"
    if not base.is_dir():
        return []

    found: list[tuple[int, Path]] = []
    for folder in base.iterdir():
        match = re.fullmatch(r"(?:checkpoint[_-]|step[_-])?(\d+)", folder.name, re.I)
        if not match or folder.is_symlink() or not folder.is_dir():
            continue
        pretrained = folder / "pretrained_model"
        if pretrained.is_dir() and any((pretrained / name).is_file() for name in WEIGHT_FILES):
            found.append((int(match.group(1)), pretrained))
    return sorted(found, key=lambda entry: entry[0])


def _validate_best_checkpoint_cfg(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["training"].get("best_checkpoint", {})
    if not isinstance(settings, dict):
        raise ValueError("training.best_checkpoint must be a YAML mapping")
    enabled = settings.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.best_checkpoint.enabled must be boolean")
    if enabled and (
        settings.get("metric") != "train_loss"
        or settings.get("selection_mode") != "min"
    ):
        raise ValueError(
            "best_checkpoint only supports metric='train_loss' and selection_mode='min'"
        )
    return settings


def select_best_checkpoint(
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any] | None:
    """Best-effort training-log proxy checkpoint selection (never a validation claim)."""
    settings = _validate_best_checkpoint_cfg(config)
    if not settings.get("enabled", False):
        return None

    losses = parse_training_losses(output_dir / "lerobot_training.log")
    saved = find_saved_checkpoints(output_dir)
    interval = positive_int(config["training"], "log_every_steps", "training")

    candidates: list[dict[str, Any]] = []
    for checkpoint_step, pretrained_path in saved:
        eligible = [step for step in losses if 0 <= checkpoint_step - step <= interval]
        if eligible:
            loss_step = max(eligible)
            candidates.append(
                {
                    "checkpoint_step": checkpoint_step,
                    "loss_step": loss_step,
                    "score": losses[loss_step],
                    "path": str(pretrained_path),
                }
            )

    report: dict[str, Any] = {
        "metric": "train_loss",
        "selection_mode": "min",
        "logged_loss_count": len(losses),
        "saved_checkpoint_count": len(saved),
        "candidates": candidates,
        "warning": "Training-log proxy, not validation-best.",
    }
    if not candidates:
        report.update(
            status="unavailable",
            reason="No step-aligned saved checkpoint/loss pairs found",
        )
        write_json(output_dir / "best_checkpoint.json", report)
        print(
            "[Best Diffusion] unavailable; saved training checkpoints preserved",
            flush=True,
        )
        return report

    winner = min(candidates, key=lambda entry: entry["score"])
    best_link = output_dir / "checkpoints" / "best"
    atomic_symlink(best_link, os.path.relpath(winner["path"], best_link.parent))

    report.update(status="selected", winner=winner)
    write_json(output_dir / "best_checkpoint.json", report)
    print(
        f"[Best Diffusion] step={winner['checkpoint_step']} loss={winner['score']:.6f}",
        flush=True,
    )
    return report


def train(
    config_path: str,
    seed: int,
    dry_run: bool,
    overwrite: bool,
    max_steps: int | None,
    select_best_only: bool = False,
) -> None:
    """Validate configuration, launch ``lerobot-train``, and select best checkpoint."""
    config, resolved = resolve(config_path, seed, max_steps)
    selection = _validate_best_checkpoint_cfg(config)

    if select_best_only:
        if not resolved.output_dir.is_dir():
            raise FileNotFoundError(resolved.output_dir)
        report = select_best_checkpoint(config, resolved.output_dir)
        print(
            "[Best Diffusion]",
            report.get("status") if report else "disabled",
            flush=True,
        )
        return

    command = build_command(config, resolved)
    print(
        f"Diffusion preflight: state_dim={resolved.state_dim}, "
        f"action_dim={resolved.action_dim}, image_mode={resolved.image_mode}, "
        f"features={list(resolved.image_features)}, "
        f"horizon_multiple={downsampling_factor(resolved.down_dims)}",
        flush=True,
    )
    print("Executing:", shlex.join(command), flush=True)

    if dry_run:
        prepare_output(resolved.output_dir, overwrite=overwrite, dry_run=True)
        return

    # LeRobot validates that output_dir does not exist; never mkdir it here.
    prepare_output(resolved.output_dir, overwrite=overwrite, dry_run=False)

    manifest = {
        "config": str(Path(config_path).expanduser().resolve()),
        "dataset_root": str(resolved.dataset_root),
        "output_dir": str(resolved.output_dir),
        "seed": resolved.seed,
        "steps": resolved.steps,
        "state_dim": resolved.state_dim,
        "action_dim": resolved.action_dim,
        "image_mode": resolved.image_mode,
        "image_features": list(resolved.image_features),
        "command": command,
        "best_checkpoint": selection,
    }
    resolved.output_dir.parent.mkdir(parents=True, exist_ok=True)
    pending_manifest = resolved.output_dir.parent / f"seed_{seed}_training_manifest.json"
    write_json(pending_manifest, manifest)

    run_and_capture_training(command, resolved.output_dir)
    shutil.move(
        str(pending_manifest), str(resolved.output_dir / "training_manifest.json")
    )

    # Best-checkpoint parsing must never invalidate successfully trained weights.
    select_best_checkpoint(config, resolved.output_dir)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for baseline and force-conditioned Diffusion Policy training."""
    parser = argparse.ArgumentParser(
        prog="diffusion_runner train",
        description="Train baseline or force-conditioned Diffusion Policy via lerobot-train",
    )
    parser.add_argument("--config", required=True, help="Path to train_*diffusion.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--select-best-only",
        action="store_true",
        help="Recover best checkpoint selection from logs without retraining",
    )
    args = parser.parse_args(argv)

    if args.select_best_only and (
        args.overwrite or args.dry_run or args.max_steps is not None
    ):
        parser.error(
            "--select-best-only cannot be combined with --overwrite, --dry-run, or --max-steps"
        )

    train(
        config_path=args.config,
        seed=args.seed,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        max_steps=args.max_steps,
        select_best_only=args.select_best_only,
    )


if __name__ == "__main__":
    main()