from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any
import yaml
from .step7_config import load_yaml, validate_step7_config


def set_steps(document: dict[str, Any], value: int) -> None:
    training = document.get("training")
    if not isinstance(training, dict) or "steps" not in training:
        raise ValueError("train_force_act.yaml must contain training.steps")
    training["steps"] = value


def verify_force_dataset(config: dict[str, Any]) -> None:
    dataset = config.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("train_force_act.yaml must contain dataset mapping")
    root = Path(dataset.get("root", "")).expanduser().resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Force LeRobot dataset is missing: {info_path}")
    import json
    info = json.loads(info_path.read_text(encoding="utf-8"))
    shape = info.get("features", {}).get("observation.state", {}).get("shape")
    if shape != [12]:
        raise ValueError(f"Expected force observation.state [12], got {shape!r} in {info_path}")


def materialize_act_config(force_config: dict[str, Any], seed: int, maximum_steps: int | None) -> tuple[Path, tempfile.TemporaryDirectory[str]]:
    document = yaml.safe_load(yaml.safe_dump(force_config))
    if maximum_steps is not None:
        if maximum_steps < 1:
            raise ValueError("--max-steps must be positive")
        set_steps(document, maximum_steps)
        print(f"[touch_pkg] Smoke-test override: training.steps={maximum_steps}")
    output = document.setdefault("output", {})
    if not isinstance(output, dict):
        raise ValueError("output must be a mapping")
    output.setdefault("directory", "/workspace/outputs/touch/step7_force_act")
    output.setdefault("job_name", "ur5e_batting_force_act")
    output.setdefault("push_to_hub", False)

    policy = document.setdefault("policy", {})
    if "n_action_steps" in policy and "execution_horizon" not in policy:
        policy["execution_horizon"] = policy.pop("n_action_steps")

    training = document.setdefault("training", {})
    training.setdefault("seed", seed)
    training.setdefault("precision", "fp16" if training.pop("use_amp", True) else "fp32")
    training.setdefault("wandb", False)

    temporary = tempfile.TemporaryDirectory(prefix="touch_force_act_")
    path = Path(temporary.name) / "train_act.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path, temporary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="touch_runner train")
    parser.add_argument("--config", required=True, help="Step 7 force preprocessing config")
    parser.add_argument("--act-config", required=True, help="Force-specific training YAML")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    validate_step7_config(load_yaml(args.config))
    force_train = load_yaml(args.act_config)
    verify_force_dataset(force_train)
    materialized, temporary = materialize_act_config(force_train, args.seed, args.max_steps)

    os.environ.update(
        TOUCH_PKG_PHASE="4",
        TOUCH_PKG_STEP="7",
        TOUCH_PKG_STATE_LAYOUT="q_robot,fx,fy,fz,tx,ty,tz",
        TOUCH_PKG_NORMALIZATION_OWNER="lerobot_act",
    )
    from act_pkg.train_act import main as train_act_main
    delegated = ["--config", str(materialized), "--seed", str(args.seed)]
    if args.dry_run:
        delegated.append("--dry-run")
    if args.overwrite:
        delegated.append("--overwrite")
    try:
        train_act_main(delegated)
    finally:
        temporary.cleanup()


if __name__ == "__main__":
    main()
