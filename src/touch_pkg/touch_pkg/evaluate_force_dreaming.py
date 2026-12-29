"""Two-protocol action replay + wrench forecasting evaluation for Force-Dreaming ACT."""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from .evaluation_config import configure_act_evaluation
from .evaluation_wrench import VALID_WRENCH_MODES
from .step7_config import load_yaml, validate_step7_config


def _verify_auxiliary_head(checkpoint_path: str | Path) -> Path:
    ckpt = Path(checkpoint_path).expanduser().resolve()
    root = ckpt.parent if ckpt.name == "pretrained_model" else ckpt
    if not (root / "force_dream_head.pt").is_file():
        raise FileNotFoundError(f"Force-dreaming checkpoint lacks force_dream_head.pt: {root}")
    return root


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="touch_runner dream-evaluate")
    parser.add_argument("--config", required=True, help="Path to evaluate_force_dreaming.yaml")
    parser.add_argument(
        "--dataset-config",
        default="/workspace/src/touch_pkg/config/dataset_force_act.yaml",
        help="Path to dataset_force_act.yaml",
    )
    parser.add_argument(
        "--step7-config",
        default="/workspace/src/touch_pkg/config/step7_force_act.yaml",
        help="Path to step7_force_act.yaml",
    )
    parser.add_argument(
        "--wrench-mode",
        default="inference_chunked",
        choices=(*VALID_WRENCH_MODES, "all"),
        help=(
            "Wrench evaluation protocol: deployable 'inference_chunked' (default), "
            "'inference_one_step', diagnostic 'teacher_conditioned', or 'all'."
        ),
    )
    parser.add_argument(
        "--wrench-only",
        action="store_true",
        help="Run only wrench forecasting evaluation and plots",
    )
    parser.add_argument(
        "--skip-wrench",
        action="store_true",
        help="Run only two-protocol action/joint/EE evaluation",
    )
    args = parser.parse_args(argv)

    if args.wrench_only and args.skip_wrench:
        parser.error("--wrench-only and --skip-wrench are mutually exclusive")

    validate_step7_config(load_yaml(args.step7_config))
    evaluation = load_yaml(args.config)
    dataset = load_yaml(args.dataset_config)
    resolved = configure_act_evaluation(evaluation, dataset, force_dreaming=True)
    _verify_auxiliary_head(resolved["evaluation"]["checkpoints"][0])

    modes_to_run = (
        ("inference_chunked", "teacher_conditioned")
        if args.wrench_mode == "all"
        else (args.wrench_mode,)
    )

    if not args.skip_wrench:
        if not args.wrench_only:
            # Run wrench evaluation in an isolated subprocess so GPU tensors are freed
            # completely before starting two-protocol action evaluation.
            command = [
                sys.executable,
                "-m",
                "touch_pkg.runner",
                "dream-evaluate",
                "--config",
                args.config,
                "--dataset-config",
                args.dataset_config,
                "--step7-config",
                args.step7_config,
                "--wrench-mode",
                args.wrench_mode,
                "--wrench-only",
            ]
            subprocess.run(command, check=True)
        else:
            from .evaluation_wrench import run_wrench_diagnostic

            for mode in modes_to_run:
                out_path = run_wrench_diagnostic(resolved, dataset, wrench_mode=mode)
                print(f"[touch_pkg] Wrench evaluation ({mode}) written to: {out_path}", flush=True)

    if args.wrench_only:
        return

    with tempfile.TemporaryDirectory(prefix="touch_dream_evaluation_") as directory:
        yaml_path = Path(directory) / "evaluate_act.yaml"
        yaml_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
        from act_pkg.evaluate_act import evaluate

        evaluate(str(yaml_path))


if __name__ == "__main__":
    main()