from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import load_yaml, write_json

DEFAULT_DOWN_DIMS = (512, 1024, 2048)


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


def cli_flag(name: str, value: Any) -> str:
    if isinstance(value, bool):
        encoded = "true" if value else "false"
    else:
        encoded = str(value)
    return f"--{name}={encoded}"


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


def parse_down_dims(policy: dict[str, Any]) -> tuple[int, ...]:
    raw = policy.get("down_dims", list(DEFAULT_DOWN_DIMS))
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("policy.down_dims must be a non-empty integer list")
    result = tuple(int(value) for value in raw)
    if any(value < 1 for value in result):
        raise ValueError("Every policy.down_dims entry must be positive")
    return result


def downsampling_factor(down_dims: tuple[int, ...]) -> int:
    # The pinned LeRobot DiffusionConfig requires horizon divisibility by
    # 2 ** len(down_dims). For the default 3 U-Net levels this is 8.
    return 2 ** len(down_dims)


def validate_policy_shape(
    *,
    horizon: int,
    n_obs_steps: int,
    n_action_steps: int,
    down_dims: tuple[int, ...],
) -> None:
    factor = downsampling_factor(down_dims)
    if horizon % factor != 0:
        lower = max(factor, (horizon // factor) * factor)
        upper = lower if lower == horizon else lower + factor
        raise ValueError(
            "Invalid Diffusion Policy horizon. "
            f"policy.horizon={horizon} must be divisible by {factor} because "
            f"policy.down_dims={down_dims} has {len(down_dims)} levels. "
            f"Use horizon={upper} (recommended) or {lower}."
        )
    if n_obs_steps > horizon:
        raise ValueError("policy.n_obs_steps cannot exceed policy.horizon")
    if n_action_steps > horizon - n_obs_steps + 1:
        raise ValueError(
            "policy.n_action_steps exceeds the action window available after "
            "the observation offset"
        )


def resolve(
    config_path: str,
    seed: int,
    max_steps: int | None,
) -> tuple[dict[str, Any], ResolvedTraining]:
    config = load_yaml(config_path)
    dataset = require_mapping(config, "dataset")
    policy = require_mapping(config, "policy")
    training = require_mapping(config, "training")
    output = require_mapping(config, "output")

    root = Path(dataset["root"]).expanduser().resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(info_path)

    horizon = positive_int(policy, "horizon", "policy")
    n_obs_steps = positive_int(policy, "n_obs_steps", "policy")
    n_action_steps = positive_int(policy, "n_action_steps", "policy")
    num_inference_steps = positive_int(
        policy, "num_inference_steps", "policy"
    )
    down_dims = parse_down_dims(policy)
    validate_policy_shape(
        horizon=horizon,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        down_dims=down_dims,
    )

    scheduler = str(policy.get("noise_scheduler_type", "DDIM")).upper()
    if scheduler not in {"DDIM", "DDPM"}:
        raise ValueError("policy.noise_scheduler_type must be DDIM or DDPM")

    steps = int(max_steps) if max_steps is not None else positive_int(
        training, "steps", "training"
    )
    if steps < 1:
        raise ValueError("--max-steps must be positive")
    if seed < 0:
        raise ValueError("--seed must be non-negative")

    output_root = Path(output["directory"]).expanduser().resolve()
    output_dir = output_root / f"seed_{seed}"
    return config, ResolvedTraining(
        dataset_repo_id=str(dataset["repo_id"]),
        dataset_root=root,
        output_dir=output_dir,
        seed=seed,
        steps=steps,
        horizon=horizon,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        num_inference_steps=num_inference_steps,
        noise_scheduler_type=scheduler,
        down_dims=down_dims,
    )


def build_command(
    config: dict[str, Any], resolved: ResolvedTraining
) -> list[str]:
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
        cli_flag(
            "log_freq", positive_int(training, "log_every_steps", "training")
        ),
        cli_flag(
            "save_freq",
            positive_int(training, "checkpoint_every_steps", "training"),
        ),
        cli_flag("output_dir", resolved.output_dir),
        cli_flag(
            "job_name",
            f"{output.get('job_name', 'ur5e_diffusion')}_seed_{resolved.seed}",
        ),
        cli_flag("seed", resolved.seed),
        cli_flag("wandb.enable", bool(training.get("wandb", False))),
    ]
    # Do not pass down_dims when defaults are used. This avoids Draccus list
    # encoding differences while validation still mirrors the pinned default.
    if resolved.down_dims != DEFAULT_DOWN_DIMS:
        command.append(
            cli_flag(
                "policy.down_dims",
                "[" + ",".join(str(v) for v in resolved.down_dims) + "]",
            )
        )
    return command


def prepare_output(path: Path, *, overwrite: bool, dry_run: bool) -> None:
    if not path.exists():
        return
    if dry_run:
        print(f"Dry run: preserving existing output {path}")
        return
    if not overwrite:
        raise FileExistsError(f"Output exists: {path}; pass --overwrite")
    if path.is_symlink():
        raise ValueError(f"Refusing to remove symlinked output: {path}")
    shutil.rmtree(path)


def train(
    config_path: str,
    seed: int,
    dry_run: bool,
    overwrite: bool,
    max_steps: int | None,
) -> None:
    config, resolved = resolve(config_path, seed, max_steps)
    prepare_output(resolved.output_dir, overwrite=overwrite, dry_run=dry_run)
    command = build_command(config, resolved)
    factor = downsampling_factor(resolved.down_dims)
    manifest = {
        "config": str(Path(config_path).expanduser().resolve()),
        "dataset_repo_id": resolved.dataset_repo_id,
        "dataset_root": str(resolved.dataset_root),
        "output_dir": str(resolved.output_dir),
        "seed": resolved.seed,
        "steps": resolved.steps,
        "policy": {
            "horizon": resolved.horizon,
            "n_obs_steps": resolved.n_obs_steps,
            "n_action_steps": resolved.n_action_steps,
            "num_inference_steps": resolved.num_inference_steps,
            "noise_scheduler_type": resolved.noise_scheduler_type,
            "down_dims": list(resolved.down_dims),
            "required_horizon_multiple": factor,
        },
        "command": command,
    }
    manifest_path = (
        resolved.output_dir.parent
        / f"seed_{resolved.seed}_training_manifest.json"
    )
    write_json(manifest_path, manifest)
    print(
        f"Diffusion shape preflight: horizon={resolved.horizon}, "
        f"downsampling_factor={factor}, down_dims={resolved.down_dims}"
    )
    print("Executing:", shlex.join(command), flush=True)
    if not dry_run:
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                "LeRobot Diffusion Policy training failed. "
                f"Command exited with status {error.returncode}."
            ) from error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_runner train")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    train(
        args.config,
        args.seed,
        args.dry_run,
        args.overwrite,
        args.max_steps,
    )


if __name__ == "__main__":
    main()
