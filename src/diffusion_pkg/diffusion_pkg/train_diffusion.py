"""LeRobot Diffusion Policy launcher with optional training-loss checkpoint selection.

The installed ``lerobot-train`` owns optimization. This wrapper records its
console output and, after successful training, selects among saved checkpoints
using step-aligned training losses when those are available in the log.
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

from .common import load_yaml, write_json
from .image_features import validate_dataset_images

DEFAULT_DOWN_DIMS = (512, 1024, 2048)
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")


@dataclass(frozen=True)
class ResolvedTraining:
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


def cli_flag(name: str, value: Any) -> str:
    if isinstance(value, bool):
        value = "true" if value else "false"
    return f"--{name}={value}"


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a YAML mapping")
    return value


def positive_int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{section}.{key} must be a positive integer")
    try:
        parsed = int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{section}.{key} must be a positive integer") from exc
    if parsed < 1:
        raise ValueError(f"{section}.{key} must be positive")
    return parsed


def parse_down_dims(policy: dict[str, Any]) -> tuple[int, ...]:
    raw = policy.get("down_dims", DEFAULT_DOWN_DIMS)
    if not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError("policy.down_dims must be a nonempty list")
    dims = tuple(int(value) for value in raw)
    if any(value < 1 for value in dims):
        raise ValueError("policy.down_dims entries must be positive")
    return dims


def downsampling_factor(down_dims: tuple[int, ...]) -> int:
    return 2 ** len(down_dims)


def validate_policy_shape(*, horizon: int, n_obs_steps: int,
                          n_action_steps: int, down_dims: tuple[int, ...]) -> None:
    factor = downsampling_factor(down_dims)
    if horizon % factor:
        raise ValueError(f"policy.horizon={horizon} must be divisible by {factor}")
    if n_obs_steps > horizon or n_action_steps > horizon - n_obs_steps + 1:
        raise ValueError("Invalid observation/action window for policy.horizon")


def resolve(config_path: str, seed: int, max_steps: int | None
            ) -> tuple[dict[str, Any], ResolvedTraining]:
    config = load_yaml(config_path)
    dataset = require_mapping(config, "dataset")
    policy = require_mapping(config, "policy")
    training = require_mapping(config, "training")
    output = require_mapping(config, "output")
    root = Path(dataset["root"]).expanduser().resolve()
    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(root / "meta" / "info.json")

    processing = dataset.get("image_processing", {})
    if not isinstance(processing, dict):
        raise ValueError("dataset.image_processing must be a mapping")
    mode = str(processing.get("method", "none")).lower() if processing.get("enabled", False) else "none"
    if mode not in ("none", "dis"):
        raise ValueError("Supported image modes: none, dis")
    if policy.get("shared_image_encoder", True) is not True:
        raise ValueError("This configuration requires a shared image encoder")
    info = validate_dataset_images(root, expected_mode=mode, shared_encoder=True)

    horizon = positive_int(policy, "horizon", "policy")
    n_obs = positive_int(policy, "n_obs_steps", "policy")
    n_action = positive_int(policy, "n_action_steps", "policy")
    down_dims = parse_down_dims(policy)
    validate_policy_shape(horizon=horizon, n_obs_steps=n_obs,
                          n_action_steps=n_action, down_dims=down_dims)
    scheduler = str(policy.get("noise_scheduler_type", "DDIM")).upper()
    if scheduler not in ("DDIM", "DDPM"):
        raise ValueError("noise_scheduler_type must be DDIM or DDPM")
    steps = positive_int({"steps": max_steps if max_steps is not None else training.get("steps")},
                         "steps", "training")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    out = Path(output["directory"]).expanduser().resolve() / f"seed_{seed}"
    return config, ResolvedTraining(
        str(dataset["repo_id"]), root, out, seed, steps, horizon, n_obs, n_action,
        positive_int(policy, "num_inference_steps", "policy"), scheduler,
        down_dims, mode, tuple(info["image_features"]),
    )


def build_command(config: dict[str, Any], resolved: ResolvedTraining) -> list[str]:
    training = config["training"]
    output = config["output"]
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
        cli_flag("job_name", f"{output.get('job_name', 'ur5e_diffusion')}_seed_{resolved.seed}"),
        cli_flag("seed", resolved.seed),
        cli_flag("wandb.enable", training.get("wandb", False)),
    ]
    if resolved.down_dims != DEFAULT_DOWN_DIMS:
        command.append(cli_flag("policy.down_dims", "[" + ",".join(map(str, resolved.down_dims)) + "]"))
    return command


def prepare_output(path: Path, *, overwrite: bool, dry_run: bool) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked output: {path}")
    if not path.exists():
        return
    if dry_run:
        print(f"Dry run: preserving {path}")
        return
    if not overwrite:
        raise FileExistsError(f"Output exists: {path}; pass --overwrite")
    if not re.fullmatch(r"seed_\d+", path.name):
        raise ValueError(f"Unsafe output path: {path}")
    shutil.rmtree(path)


def run_and_capture_training(
    command: list[str],
    output_dir: Path,
) -> Path:
    """
    Stream LeRobot training output to the terminal and a UTF-8 log.

    LeRobot must create its own output directory when resume=False.
    Therefore, store the temporary log in the parent directory.
    """

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_log = output_dir.parent / (
        f"{output_dir.name}_lerobot_training.log"
    )

    with temporary_log.open("w", encoding="utf-8") as logfile:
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

            code = process.wait()

    if code != 0:
        raise RuntimeError(
            f"lerobot-train failed with exit code {code}; "
            f"see {temporary_log}"
        )

    if not output_dir.is_dir():
        raise RuntimeError(
            "LeRobot training completed without creating "
            f"the output directory: {output_dir}"
        )

    final_log = output_dir / "lerobot_training.log"

    shutil.move(
        str(temporary_log),
        str(final_log),
    )

    return final_log


def parse_training_losses(log_path: Path) -> dict[int, float]:
    """Parse step-aligned training losses; reject nonfinite and eval-only lines.

    Console formats vary by LeRobot version. Unsupported formats deliberately
    produce no scores rather than an invented best checkpoint.
    """
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    step_pattern = re.compile(r"\b(?:step|steps|update|updates)\s*[:=]\s*(\d+)", re.I)
    loss_pattern = re.compile(r"\b(?:train[/_]loss|loss)\s*[:=]\s*" + number, re.I)
    losses: dict[int, float] = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "eval/loss" in line.lower() or "validation_loss" in line.lower():
            continue
        step = step_pattern.search(line)
        loss = loss_pattern.search(line)
        if step and loss:
            value = float(loss.group(1))
            if math.isfinite(value):
                losses[int(step.group(1))] = value
    return losses


def find_saved_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """Find numbered checkpoint folders containing loadable policy weights."""
    found = []
    for directory in output_dir.rglob("pretrained_model"):
        if directory.is_symlink() or not directory.is_dir():
            continue
        if not any((directory / filename).is_file() for filename in WEIGHT_FILES):
            continue
        # A numeric ancestor identifies a numbered checkpoint.
        step = next((int(parent.name) for parent in directory.parents
                     if parent.name.isdecimal()), None)
        if step is not None:
            found.append((step, directory))
    return sorted(found, key=lambda entry: entry[0])


def select_best_checkpoint(config: dict[str, Any], output_dir: Path) -> dict[str, Any] | None:
    """Select the saved checkpoint with the smallest nearby logged train loss."""
    settings = config["training"].get("best_checkpoint", {})
    if not isinstance(settings, dict):
        raise ValueError("training.best_checkpoint must be a mapping")
    if not settings.get("enabled", False):
        return None
    if settings.get("metric") != "train_loss" or settings.get("selection_mode") != "min":
        raise ValueError("Only metric=train_loss and selection_mode=min are supported")
    losses = parse_training_losses(output_dir / "lerobot_training.log")
    if not losses:
        raise RuntimeError("No step-aligned train losses found in LeRobot console log; "
                           "best checkpoint not selected. Inspect lerobot_training.log")
    log_interval = positive_int(config["training"], "log_every_steps", "training")
    candidates = []
    for checkpoint_step, path in find_saved_checkpoints(output_dir):
        eligible = [step for step in losses if 0 <= checkpoint_step - step <= log_interval]
        if eligible:
            loss_step = max(eligible)
            candidates.append({"checkpoint_step": checkpoint_step, "loss_step": loss_step,
                               "score": losses[loss_step], "path": str(path)})
    if not candidates:
        raise RuntimeError("No numbered checkpoint matched logged losses; best not selected")
    winner = min(candidates, key=lambda entry: entry["score"])
    best = output_dir / "checkpoints" / "best"
    best.parent.mkdir(parents=True, exist_ok=True)
    if best.is_symlink() or best.is_file():
        best.unlink()
    elif best.exists():
        raise FileExistsError(f"Refusing to replace directory {best}")
    best.symlink_to(os.path.relpath(winner["path"], best.parent), target_is_directory=True)
    report = {"metric": "train_loss", "selection_mode": "min", "winner": winner,
              "candidates": candidates,
              "note": "Training log score near checkpoint, not validation loss or exact checkpoint-step loss."}
    write_json(output_dir / "best_checkpoint.json", report)
    print(f"[Best] checkpoint step={winner['checkpoint_step']} loss={winner['score']:.6f}", flush=True)
    return report


def train(config_path: str, seed: int, dry_run: bool, overwrite: bool,
          max_steps: int | None) -> None:
    config, resolved = resolve(config_path, seed, max_steps)
    selection = config["training"].get("best_checkpoint", {})
    if not isinstance(selection, dict):
        raise ValueError("training.best_checkpoint must be a mapping")
    if selection.get("enabled", False) and (
        selection.get("metric") != "train_loss" or selection.get("selection_mode") != "min"
    ):
        raise ValueError("best_checkpoint requires metric=train_loss and selection_mode=min")
    prepare_output(resolved.output_dir, overwrite=overwrite, dry_run=dry_run)
    command = build_command(config, resolved)
    print(f"Diffusion preflight: image_mode={resolved.image_mode}, "
          f"features={list(resolved.image_features)}, "
          f"horizon_multiple={downsampling_factor(resolved.down_dims)}", flush=True)
    print("Executing:", shlex.join(command), flush=True)
    if dry_run:
        return
    manifest = {"config": str(Path(config_path).expanduser().resolve()),
                "dataset_root": str(resolved.dataset_root), "output_dir": str(resolved.output_dir),
                "seed": seed, "steps": resolved.steps, "image_mode": resolved.image_mode,
                "image_features": list(resolved.image_features), "command": command,
                "best_checkpoint": selection}
    write_json(resolved.output_dir.parent / f"seed_{seed}_training_manifest.json", manifest)
    run_and_capture_training(command, resolved.output_dir)
    select_best_checkpoint(config, resolved.output_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_runner train")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    train(args.config, args.seed, args.dry_run, args.overwrite, args.max_steps)


if __name__ == "__main__":
    main()
