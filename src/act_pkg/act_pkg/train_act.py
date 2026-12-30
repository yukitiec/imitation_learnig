"""ACT training launcher with dataset-feature validation and best-checkpoint selection.

Wraps ``lerobot-train`` with:
  1. Strict validation of YAML configuration, dataset splits, and camera/optical-flow
     feature parity (2 RGB inputs vs. 2 RGB + 2 DIS optical-flow inputs).
  2. Safe per-seed output directory management and training manifest generation.
  3. Live log streaming plus optional post-training best-checkpoint selection.

Note:
    Force ACT (``touch_pkg.train_force_act``) delegates directly to this module
    and relies on its public helpers and resolved-configuration schema.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import torch

from .best_checkpoint import select_best
from .common import load_yaml, write_json
from .optflow import flow_feature_names, resolve_image_processing

SUPPORTED_PRECISIONS: frozenset[str] = frozenset({"fp32", "fp16", "bf16"})

# Expected LeRobot dataset feature keys for 2-camera RGB vs. 2-RGB + 2-DIS flow.
BASE_RGB_FEATURES: frozenset[str] = frozenset(
    {
        "observation.images.left",
        "observation.images.right",
    }
)
DIS_FLOW_FEATURES: frozenset[str] = frozenset(flow_feature_names())


def require(mapping: dict[str, Any], key: str, section: str) -> Any:
    """Retrieve a mandatory key from a config mapping or raise a clear KeyError."""
    if key not in mapping:
        raise KeyError(f"Missing required setting: {section}.{key}")
    return mapping[key]


def bool_flag(value: bool) -> str:
    """Format a Python boolean as the lowercase literal expected by LeRobot CLI."""
    return "true" if value else "false"


def cli_flag(name: str, value: Any) -> str:
    """Format a ``--name=value`` CLI flag for ``lerobot-train``."""
    formatted = bool_flag(value) if isinstance(value, bool) else value
    return f"--{name}={formatted}"


def resolve_training_dataset(dataset_config: dict[str, Any]) -> tuple[str, Path]:
    """Resolve the LeRobot training split's ``(repo_id, dataset_root)`` pair.

    Supports both split-based dataset configs (``dataset.splits.train``) and
    single-dataset configs (``dataset.repo_id`` / ``dataset.root``).
    """
    if "splits" in dataset_config:
        splits = require(dataset_config, "splits", "dataset")
        train_split = require(splits, "train", "dataset.splits")
        repo_id = str(require(train_split, "repo_id", "dataset.splits.train"))
        root = Path(require(train_split, "output_root", "dataset.splits.train"))
    else:
        repo_id = str(require(dataset_config, "repo_id", "dataset"))
        root = Path(require(dataset_config, "root", "dataset"))

    resolved_root = root.expanduser().resolve()
    info_path = resolved_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot dataset metadata not found: {info_path}")
    return repo_id, resolved_root


def _apply_sibling_dataset_splits(
    config: dict[str, Any],
    config_path: Path,
) -> dict[str, Any]:
    """Inherit split and image-processing settings from a sibling ``dataset.yaml``.

    Preserves the original split precedence rule so ``train_act.yaml`` stays
    synchronized with ``dataset.yaml``, while allowing materialized Touch/Force
    configs (which set ``dataset.force_specific: true``) to keep their own
    force-augmented dataset section untouched.
    """
    if config.get("dataset", {}).get("force_specific", False):
        return config

    sibling_path = config_path.with_name("dataset.yaml")
    if not sibling_path.is_file():
        return config

    sibling_dataset = load_yaml(sibling_path).get("dataset", {})
    if "splits" in sibling_dataset:
        config["dataset"] = sibling_dataset
    return config


def _validate_dataset_image_features(
    dataset_root: Path,
    dataset_config: dict[str, Any],
) -> None:
    """Ensure on-disk LeRobot image features match ``dataset.image_processing``.

    Prevents silent training mismatches such as:
      * Training with ``image_processing.enabled: false`` on a 4-stream dataset
        that still contains ``*_flow`` videos (which LeRobot ACT would ingest).
      * Training with ``method: dis`` on a 2-camera dataset missing optical flow.
    """
    mode, _ = resolve_image_processing(dataset_config)
    info_path = dataset_root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = set(info.get("features", {}).keys())

    expected_features = set(BASE_RGB_FEATURES)
    if mode == "dis":
        expected_features |= DIS_FLOW_FEATURES

    missing = sorted(expected_features - features)
    unexpected_flow = (
        sorted(key for key in features if key.endswith("_flow"))
        if mode == "none"
        else []
    )

    if missing or unexpected_flow:
        raise ValueError(
            f"Image features in {info_path} mismatch image_processing mode '{mode}'. "
            f"Missing required keys: {missing}; unexpected flow keys: {unexpected_flow}"
        )


def _validate_positive_integers(
    training: dict[str, Any],
    policy: dict[str, Any],
) -> None:
    """Validate strictly positive integer hyperparameters and horizon bounds."""
    checks = (
        (training, "batch_size", "training"),
        (training, "steps", "training"),
        (training, "log_every_steps", "training"),
        (training, "checkpoint_every_steps", "training"),
        (policy, "chunk_size", "policy"),
        (policy, "execution_horizon", "policy"),
    )
    for section_map, key, section_name in checks:
        value = int(require(section_map, key, section_name))
        if value < 1:
            raise ValueError(f"{section_name}.{key} must be positive, got {value}")

    chunk_size = int(policy["chunk_size"])
    execution_horizon = int(policy["execution_horizon"])
    if execution_horizon > chunk_size:
        raise ValueError(
            f"policy.execution_horizon ({execution_horizon}) exceeds "
            f"policy.chunk_size ({chunk_size})"
        )


def _validate_best_checkpoint_config(training: dict[str, Any]) -> dict[str, Any]:
    """Validate optional post-training best-checkpoint selection settings."""
    best = training.get("best_checkpoint", {"enabled": False})
    if not isinstance(best, dict):
        raise ValueError("training.best_checkpoint must be a mapping")

    if best.get("enabled", False):
        if best.get("metric") != "train_loss" or best.get("selection_mode") != "min":
            raise ValueError(
                "Best checkpoint selection supports metric='train_loss' and "
                "selection_mode='min'"
            )
    return best


def load_resolved_configuration(
    config_path: str,
    seed_override: int | None,
    *,
    check_device: bool = True,
) -> dict[str, Any]:
    """Load, merge, and validate the ACT training configuration."""
    resolved_path = Path(config_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Training config not found: {resolved_path}")

    config = _apply_sibling_dataset_splits(load_yaml(resolved_path), resolved_path)

    dataset = require(config, "dataset", "root")
    policy = require(config, "policy", "root")
    training = require(config, "training", "root")
    output = require(config, "output", "root")

    if str(policy.get("type", "act")) != "act":
        raise ValueError(f"policy.type must be 'act', got {policy.get('type')!r}")

    repo_id, dataset_root = resolve_training_dataset(dataset)
    _validate_dataset_image_features(dataset_root, dataset)

    seed = int(training.get("seed", 0) if seed_override is None else seed_override)
    if seed < 0:
        raise ValueError(f"training.seed must be nonnegative, got {seed}")

    _validate_positive_integers(training, policy)

    device = str(training.get("device", "cuda"))
    if check_device and device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device '{device}' requested, but CUDA is unavailable")

    precision = str(training.get("precision", "fp32")).lower()
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"Invalid training.precision '{precision}'; "
            f"expected one of {sorted(SUPPORTED_PRECISIONS)}"
        )

    push_to_hub = bool(output.get("push_to_hub", False))
    policy_repo_id = output.get("policy_repo_id")
    if push_to_hub and not policy_repo_id:
        raise ValueError("output.policy_repo_id is required when output.push_to_hub=true")

    best = _validate_best_checkpoint_config(training)
    output_root = Path(require(output, "directory", "output")).expanduser().resolve()

    return {
        "config_path": resolved_path,
        "repo_id": repo_id,
        "dataset_root": dataset_root,
        "policy": policy,
        "training": training,
        "output": output,
        "output_root": output_root,
        "seed": seed,
        "device": device,
        "precision": precision,
        "push_to_hub": push_to_hub,
        "policy_repo_id": policy_repo_id,
        "best": best,
    }


def build_command(resolved: dict[str, Any], output_dir: Path) -> list[str]:
    """Assemble the ``lerobot-train`` command from a validated configuration.

    Note on preprocessing & precision:
      * Input/output normalization statistics are automatically loaded by
        LeRobot ACT from ``dataset_root/meta/`` (no separate CLI flag needed).
      * LeRobot ACT exposes a boolean ``--policy.use_amp`` flag rather than an
        explicit dtype flag; both ``fp16`` and ``bf16`` enable AMP.
    """
    policy = resolved["policy"]
    training = resolved["training"]
    output = resolved["output"]
    job_prefix = output.get("job_name", "ur5e_act")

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
        cli_flag("job_name", f"{job_prefix}_seed_{resolved['seed']}"),
        cli_flag("seed", resolved["seed"]),
        cli_flag("wandb.enable", bool(training.get("wandb", False))),
        cli_flag("policy.use_amp", resolved["precision"] != "fp32"),
    ]

    if resolved["push_to_hub"]:
        command.append(cli_flag("policy.repo_id", resolved["policy_repo_id"]))
        if "private" in output:
            command.append(cli_flag("policy.private", bool(output["private"])))

    return command


def ensure_safe_seed_path(output_dir: Path, output_root: Path) -> None:
    """Guard against accidental deletion outside ``output_root/seed_<N>``."""
    if output_dir.is_symlink() or output_dir.parent.resolve() != output_root.resolve():
        raise ValueError(f"Unsafe run path: {output_dir}")
    if not output_dir.name.startswith("seed_") or not output_dir.name[5:].isdigit():
        raise ValueError(f"Invalid seed directory name: {output_dir}")


def remove_existing_run(output_dir: Path, output_root: Path) -> None:
    """Safely delete an existing ``seed_<N>`` directory when ``--overwrite`` is set."""
    ensure_safe_seed_path(output_dir, output_root)
    if output_dir.exists():
        shutil.rmtree(output_dir)


def remove_pending_manifest(manifest: Path, output_root: Path) -> None:
    """Safely remove a stale sibling manifest left behind by an interrupted run."""
    if manifest.is_symlink() or manifest.parent.resolve() != output_root.resolve():
        raise ValueError(f"Unsafe manifest path: {manifest}")
    manifest.unlink(missing_ok=True)


def build_manifest(
    resolved: dict[str, Any],
    output_dir: Path,
    command: list[str],
) -> dict[str, Any]:
    """Create a reproducible provenance manifest for a training run."""
    requested_precision = resolved["precision"]
    effective_precision = (
        "fp32" if requested_precision == "fp32" else "LeRobot ACT AMP"
    )
    return {
        "config_path": str(resolved["config_path"]),
        "seed": resolved["seed"],
        "training_dataset_repo_id": resolved["repo_id"],
        "training_dataset_root": str(resolved["dataset_root"]),
        "output_directory": str(output_dir),
        "device": resolved["device"],
        "requested_precision": requested_precision,
        "effective_precision": effective_precision,
        "push_to_hub": resolved["push_to_hub"],
        "policy_repo_id": resolved["policy_repo_id"],
        "best_checkpoint": resolved["best"],
        "command": command,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }


def run_and_capture(command: list[str], output_dir: Path) -> None:
    """Execute ``lerobot-train``, streaming output to stdout and a sibling log file.

    LeRobot refuses to launch if ``output_dir`` already exists when ``resume=False``.
    Therefore, logs are initially written to a sibling file (which also survives
    failed runs for debugging) and moved inside ``output_dir`` once training succeeds.
    """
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
            f"LeRobot training failed with exit code {exit_code}; see {sibling_log}"
        )
    if not output_dir.is_dir():
        raise RuntimeError(f"LeRobot did not create output directory: {output_dir}")

    shutil.move(str(sibling_log), str(output_dir / "lerobot_training.log"))


def _prepare_output_directory(
    output_dir: Path,
    output_root: Path,
    overwrite: bool,
) -> None:
    """Ensure ``output_dir`` does not exist prior to launching ``lerobot-train``."""
    output_root.mkdir(parents=True, exist_ok=True)
    if not output_dir.exists():
        return

    if overwrite:
        remove_existing_run(output_dir, output_root)
    elif output_dir.is_dir() and not any(output_dir.iterdir()):
        output_dir.rmdir()
    else:
        raise FileExistsError(
            f"{output_dir} already exists; pass --overwrite to replace"
        )


def train(
    config_path: str,
    seed_override: int | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
    select_best_only: bool = False,
) -> None:
    """Run ACT training (or post-hoc best-checkpoint selection) for one seed."""
    resolved = load_resolved_configuration(
        config_path,
        seed_override,
        check_device=not select_best_only,
    )
    output_root: Path = resolved["output_root"]
    seed: int = resolved["seed"]
    output_dir = output_root / f"seed_{seed}"
    pending_manifest = output_root / f"seed_{seed}_training_manifest.json"

    ensure_safe_seed_path(output_dir, output_root)
    log_every = int(resolved["training"]["log_every_steps"])
    best_enabled = bool(resolved["best"].get("enabled", False))

    if select_best_only:
        if not output_dir.is_dir():
            raise FileNotFoundError(f"Completed run directory not found: {output_dir}")
        report = select_best(output_dir, log_every, best_enabled)
        print("[Best ACT]", report.get("status") if report else "disabled")
        return

    command = build_command(resolved, output_dir)
    print("Executing:", shlex.join(command), flush=True)
    if dry_run:
        return  # Dry run must not mutate disk.

    _prepare_output_directory(output_dir, output_root, overwrite=overwrite)
    remove_pending_manifest(pending_manifest, output_root)

    # Write manifest as a sibling first so output_dir stays absent for LeRobot.
    write_json(pending_manifest, build_manifest(resolved, output_dir, command))
    run_and_capture(command, output_dir)

    # Finalize manifest inside output_dir before running optional best selection.
    shutil.move(str(pending_manifest), str(output_dir / "training_manifest.json"))

    report = select_best(output_dir, log_every, best_enabled)
    if report and report.get("status") == "selected":
        winner = report["winner"]
        print(f"[Best ACT] step={winner['step']} loss={winner['loss']:.6f}")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ACT training."""
    parser = argparse.ArgumentParser(
        description="Train ACT on the LeRobot training split"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to train_act.yaml configuration file",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Override training.seed from the YAML config",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and print the lerobot-train command without running",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove an existing seed_<N> run directory before training",
    )
    parser.add_argument(
        "--select-best-only",
        action="store_true",
        help="Post-process an existing completed run without retraining",
    )
    args = parser.parse_args(argv)

    if args.select_best_only and (args.overwrite or args.dry_run):
        parser.error("--select-best-only cannot be combined with --overwrite or --dry-run")

    train(
        config_path=args.config,
        seed_override=args.seed,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        select_best_only=args.select_best_only,
    )


if __name__ == "__main__":
    main()