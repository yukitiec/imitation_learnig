"""Step 7 Force-Conditioned ACT launcher delegated to ``act_pkg.train_act``.

Validates the Step 7 F/T contract (``step7_force_act.yaml``) and the 12-D
force-conditioned LeRobot dataset (``q_robot [6] + calibrated_ft [6]``), then
materializes a temporary ACT YAML with ``dataset.force_specific=true`` so
``act_pkg.train_act`` does not overwrite the dataset section with a sibling
``dataset.yaml``. Supports ``--select-best-only`` without retraining.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .step7_config import load_yaml, validate_step7_config


def set_steps(document: dict[str, Any], value: int) -> None:
    """Override ``training.steps`` in a training config mapping."""
    training = document.get("training")
    if not isinstance(training, dict) or "steps" not in training:
        raise ValueError("train_force_act.yaml must contain training.steps")
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"--max-steps must be a positive integer, got {value!r}")
    training["steps"] = int(value)


def verify_force_dataset(config: dict[str, Any]) -> None:
    """Verify the converted LeRobot dataset exposes 12-D state and 6-D action features."""
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or "root" not in dataset:
        raise ValueError("train_force_act.yaml must define dataset.root")

    info_path = Path(dataset["root"]).expanduser().resolve() / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot dataset metadata not found: {info_path}")

    metadata = json.loads(info_path.read_text(encoding="utf-8"))
    features = metadata.get("features", {})

    state_shape = features.get("observation.state", {}).get("shape")
    if state_shape != [12]:
        raise ValueError(
            f"Force-conditioned ACT requires 12-D observation.state, got {state_shape}"
        )
    action_shape = features.get("action", {}).get("shape")
    if action_shape != [6]:
        raise ValueError(
            f"Force-conditioned ACT requires 6-D action, got {action_shape}"
        )


def materialize_act_config(
    force_config: dict[str, Any],
    seed: int,
    maximum_steps: int | None,
) -> tuple[Path, tempfile.TemporaryDirectory]:
    """Translate ``train_force_act.yaml`` into a temporary ``act_pkg`` YAML."""
    if isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a nonnegative integer, got {seed!r}")

    document = copy.deepcopy(force_config)
    if maximum_steps is not None:
        set_steps(document, maximum_steps)

    output = document.setdefault("output", {})
    policy = document.setdefault("policy", {})
    training = document.setdefault("training", {})
    dataset = document.get("dataset")
    if not all(isinstance(section, dict) for section in (output, policy, training, dataset)):
        raise ValueError("dataset, policy, training, and output must be YAML mappings")

    output.setdefault("directory", "/workspace/outputs/touch/step7_force_act")
    output.setdefault("job_name", "ur5e_batting_force_act")
    output.setdefault("push_to_hub", False)

    # Normalize legacy LeRobot naming (n_action_steps -> execution_horizon).
    if "n_action_steps" in policy:
        if (
            "execution_horizon" in policy
            and policy["execution_horizon"] != policy["n_action_steps"]
        ):
            raise ValueError("Conflicting policy.execution_horizon and policy.n_action_steps")
        policy["execution_horizon"] = policy.pop("n_action_steps")

    training["seed"] = int(seed)
    if "precision" not in training:
        use_amp = training.get("use_amp", True)
        if not isinstance(use_amp, bool):
            raise ValueError("training.use_amp must be boolean")
        training["precision"] = "fp16" if use_amp else "fp32"
    training.pop("use_amp", None)
    training.setdefault("wandb", False)
    training.setdefault(
        "best_checkpoint",
        {"enabled": True, "metric": "train_loss", "selection_mode": "min"},
    )

    # Prevent act_pkg.train_act from replacing dataset with a sibling dataset.yaml.
    dataset["force_specific"] = True

    temporary_dir = tempfile.TemporaryDirectory(prefix="touch_force_act_")
    materialized_path = Path(temporary_dir.name) / "train_act.yaml"
    materialized_path.write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    return materialized_path, temporary_dir


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Step 7 Force-Conditioned ACT training."""
    parser = argparse.ArgumentParser(
        prog="touch_runner train",
        description="Train Force-Conditioned ACT (Step 7) via act_pkg.train_act",
    )
    parser.add_argument("--config", required=True, help="Path to step7_force_act.yaml")
    parser.add_argument("--act-config", required=True, help="Path to train_force_act.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--select-best-only",
        action="store_true",
        help="Recover best checkpoint from a completed run without retraining",
    )
    args = parser.parse_args(argv)

    if args.select_best_only and (
        args.overwrite or args.dry_run or args.max_steps is not None
    ):
        parser.error(
            "--select-best-only cannot be combined with --overwrite, --dry-run, or --max-steps"
        )

    validate_step7_config(load_yaml(args.config))
    force_config = load_yaml(args.act_config)
    verify_force_dataset(force_config)

    materialized_path, temporary_dir = materialize_act_config(
        force_config, args.seed, args.max_steps
    )

    # Export Step 7 provenance metadata for downstream logging/auditing.
    os.environ.update(
        TOUCH_PKG_PHASE="4",
        TOUCH_PKG_STEP="7",
        TOUCH_PKG_STATE_LAYOUT="q_robot,fx,fy,fz,tx,ty,tz",
        TOUCH_PKG_NORMALIZATION_OWNER="lerobot_act",
    )

    from act_pkg.train_act import main as act_main

    delegated = ["--config", str(materialized_path), "--seed", str(args.seed)]
    if args.dry_run:
        delegated.append("--dry-run")
    if args.overwrite:
        delegated.append("--overwrite")
    if args.select_best_only:
        delegated.append("--select-best-only")

    try:
        act_main(delegated)
    finally:
        temporary_dir.cleanup()


if __name__ == "__main__":
    main()