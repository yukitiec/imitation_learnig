from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import torch

from .common import load_yaml, write_json
from .optflow import resolve_image_processing

SUPPORTED_PRECISIONS = {"fp32", "fp16", "bf16"}


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise KeyError(f"Missing required setting: {section}.{key}")
    return mapping[key]


def bool_flag(value: bool) -> str:
    return "true" if value else "false"


def cli_flag(name: str, value: Any) -> str:
    if isinstance(value, bool):
        value = bool_flag(value)
    return f"--{name}={value}"


def resolve_training_dataset(dataset_config: dict[str, Any]) -> tuple[str, Path]:
    """Resolve the train-only LeRobot dataset repository ID and local root."""
    if "splits" in dataset_config:
        splits = require(dataset_config, "splits", "dataset")
        train_split = require(splits, "train", "dataset.splits")
        repo_id = str(require(train_split, "repo_id", "dataset.splits.train"))
        root = Path(require(train_split, "output_root", "dataset.splits.train"))
    else:
        repo_id = str(require(dataset_config, "repo_id", "dataset"))
        root = Path(require(dataset_config, "root", "dataset"))

    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Training dataset does not exist: {root}. Convert the train split first."
        )
    if not (root / "meta").is_dir():
        raise FileNotFoundError(
            f"LeRobot metadata directory is missing: {root / 'meta'}"
        )
    return repo_id, root


def load_resolved_configuration(
    config_path: str,
    seed_override: int | None,
) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    config = load_yaml(path)

    # Keep train_act.yaml unchanged. If its sibling dataset.yaml defines
    # episode-level splits, the train split is authoritative.
    dataset_path = path.with_name("dataset.yaml")
    if dataset_path.is_file():
        dataset_document = load_yaml(dataset_path)
        split_dataset = dataset_document.get("dataset", {})
        if "splits" in split_dataset:
            config["dataset"] = split_dataset

    dataset_config = require(config, "dataset", "root")
    policy_config = require(config, "policy", "root")
    training_config = require(config, "training", "root")
    output_config = require(config, "output", "root")

    if str(policy_config.get("type", "act")) != "act":
        raise ValueError("policy.type must be 'act'")

    repo_id, dataset_root = resolve_training_dataset(dataset_config)
    mode, _ = resolve_image_processing(dataset_config)
    info_path = dataset_root / "meta" / "info.json"
    import json
    metadata = json.loads(info_path.read_text())
    features = metadata.get("features", {})
    expected = {"observation.images.left", "observation.images.right"}
    if mode == "dis":
        expected |= {"observation.images.left_flow", "observation.images.right_flow"}
    if not expected.issubset(features) or (mode == "none" and
        any(k.endswith("_flow") for k in features)):
        raise ValueError("Converted LeRobot image features do not match dataset.yaml image_processing")
    seed = int(training_config.get("seed", 0) if seed_override is None else seed_override)
    if seed < 0:
        raise ValueError("seed must be non-negative")

    positive_values = {
        "training.batch_size": int(require(training_config, "batch_size", "training")),
        "training.steps": int(require(training_config, "steps", "training")),
        "training.log_every_steps": int(
            require(training_config, "log_every_steps", "training")
        ),
        "training.checkpoint_every_steps": int(
            require(training_config, "checkpoint_every_steps", "training")
        ),
        "policy.chunk_size": int(require(policy_config, "chunk_size", "policy")),
        "policy.execution_horizon": int(
            require(policy_config, "execution_horizon", "policy")
        ),
    }
    for name, value in positive_values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if positive_values["policy.execution_horizon"] > positive_values["policy.chunk_size"]:
        raise ValueError("policy.execution_horizon cannot exceed policy.chunk_size")

    device = str(training_config.get("device", "cuda"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested, but torch.cuda.is_available() is false")

    precision = str(training_config.get("precision", "fp32")).lower()
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"training.precision must be one of {sorted(SUPPORTED_PRECISIONS)}"
        )

    output_root = Path(require(output_config, "directory", "output")).expanduser().resolve()

    # LeRobot ACT defaults policy.push_to_hub=True. Local training must
    # explicitly disable it unless a model repository ID is supplied.
    push_to_hub = bool(output_config.get("push_to_hub", False))
    policy_repo_id = output_config.get("policy_repo_id")
    if push_to_hub and not policy_repo_id:
        raise ValueError(
            "output.push_to_hub is true, but output.policy_repo_id is missing"
        )

    return {
        "config_path": path,
        "repo_id": repo_id,
        "dataset_root": dataset_root,
        "policy": policy_config,
        "training": training_config,
        "output": output_config,
        "output_root": output_root,
        "seed": seed,
        "device": device,
        "precision": precision,
        "push_to_hub": push_to_hub,
        "policy_repo_id": policy_repo_id,
        "validated": positive_values,
    }


def build_command(resolved: dict[str, Any], output_dir: Path) -> list[str]:
    policy = resolved["policy"]
    training = resolved["training"]
    output = resolved["output"]

    command = [
        "lerobot-train",
        cli_flag("dataset.repo_id", resolved["repo_id"]),
        cli_flag("dataset.root", resolved["dataset_root"]),
        cli_flag("policy.type", "act"),
        cli_flag("policy.chunk_size", int(policy["chunk_size"])),
        cli_flag("policy.n_action_steps", int(policy["execution_horizon"])),
        cli_flag("policy.device", resolved["device"]),
        cli_flag("policy.push_to_hub", resolved["push_to_hub"]),
        cli_flag("batch_size", int(training["batch_size"])),
        cli_flag("steps", int(training["steps"])),
        cli_flag("log_freq", int(training["log_every_steps"])),
        cli_flag("save_freq", int(training["checkpoint_every_steps"])),
        cli_flag("output_dir", output_dir),
        cli_flag(
            "job_name",
            f"{output.get('job_name', 'ur5e_act')}_seed_{resolved['seed']}",
        ),
        cli_flag("seed", resolved["seed"]),
        cli_flag("wandb.enable", bool(training.get("wandb", False))),
    ]

    if resolved["push_to_hub"]:
        command.append(cli_flag("policy.repo_id", resolved["policy_repo_id"]))
        if "private" in output:
            command.append(cli_flag("policy.private", bool(output["private"])))

    # ACTConfig in the pinned LeRobot checkout accepts policy.use_amp but not
    # policy.dtype. Map fp16/bf16 requests to AMP and let PyTorch choose the
    # supported AMP dtype internally. Do not forward policy.dtype.
    command.append(cli_flag("policy.use_amp", resolved["precision"] != "fp32"))
    return command


def ensure_safe_seed_path(output_dir: Path, output_root: Path) -> None:
    resolved_output = output_dir.resolve()
    resolved_root = output_root.resolve()
    if resolved_output == resolved_root or resolved_root not in resolved_output.parents:
        raise ValueError(
            f"Unsafe run path {resolved_output}; expected a child of {resolved_root}"
        )
    if not resolved_output.name.startswith("seed_"):
        raise ValueError(f"Run directory must be named seed_N: {resolved_output}")
    suffix = resolved_output.name.removeprefix("seed_")
    if not suffix.isdigit():
        raise ValueError(f"Run directory must end in a numeric seed: {resolved_output}")
    if output_dir.is_symlink():
        raise ValueError(f"Refusing to operate on symlinked run directory: {output_dir}")


def remove_existing_run(output_dir: Path, output_root: Path) -> None:
    ensure_safe_seed_path(output_dir, output_root)
    if not output_dir.exists():
        return
    print(f"Removing existing training output: {output_dir}", flush=True)
    shutil.rmtree(output_dir)


def remove_pending_manifest(manifest: Path, output_root: Path) -> None:
    resolved_manifest = manifest.resolve()
    resolved_root = output_root.resolve()
    if resolved_root not in resolved_manifest.parents:
        raise ValueError(f"Unsafe manifest path: {resolved_manifest}")
    if manifest.is_symlink():
        raise ValueError(f"Refusing to remove symlinked manifest: {manifest}")
    manifest.unlink(missing_ok=True)


def build_manifest(
    resolved: dict[str, Any], output_dir: Path, command: list[str]
) -> dict[str, Any]:
    return {
        "config_path": str(resolved["config_path"]),
        "seed": resolved["seed"],
        "training_dataset_repo_id": resolved["repo_id"],
        "training_dataset_root": str(resolved["dataset_root"]),
        "output_directory": str(output_dir),
        "device": resolved["device"],
        "requested_precision": resolved["precision"],
        "effective_precision": (
            "fp32" if resolved["precision"] == "fp32" else "LeRobot ACT AMP"
        ),
        "push_to_hub": resolved["push_to_hub"],
        "policy_repo_id": resolved["policy_repo_id"],
        "command": command,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def train(
    config_path: str,
    seed_override: int | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> None:
    resolved = load_resolved_configuration(config_path, seed_override)
    output_root: Path = resolved["output_root"]
    output_dir = output_root / f"seed_{resolved['seed']}"
    pending_manifest = output_root / f"seed_{resolved['seed']}_training_manifest.json"

    ensure_safe_seed_path(output_dir, output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if output_dir.exists():
        if overwrite:
            remove_existing_run(output_dir, output_root)
        elif output_dir.is_dir() and not any(output_dir.iterdir()):
            output_dir.rmdir()
        else:
            raise FileExistsError(
                f"Training output already exists: {output_dir}. "
                "Use --overwrite only when you intend to restart this seed."
            )

    # A pending manifest is diagnostic metadata, not a completed run. Replace
    # it automatically so failed attempts do not require manual cleanup.
    remove_pending_manifest(pending_manifest, output_root)

    command = build_command(resolved, output_dir)
    manifest = build_manifest(resolved, output_dir, command)
    write_json(pending_manifest, manifest)

    print("Executing:", shlex.join(command), flush=True)
    if dry_run:
        print(f"Dry run only. Manifest: {pending_manifest}", flush=True)
        return

    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"LeRobot training failed with exit status {completed.returncode}. "
            f"Manifest retained at {pending_manifest}"
        )

    if not output_dir.is_dir():
        raise RuntimeError(
            f"LeRobot exited successfully but did not create: {output_dir}"
        )

    final_manifest = output_dir / "training_manifest.json"
    shutil.move(str(pending_manifest), str(final_manifest))
    print(f"Training completed. Manifest: {final_manifest}", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Train ACT on the train-only LeRobot dataset split."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete only the selected seed_N run before starting.",
    )
    arguments = parser.parse_args(argv)
    train(
        arguments.config,
        arguments.seed,
        arguments.dry_run,
        arguments.overwrite,
    )


if __name__ == "__main__":
    main()
