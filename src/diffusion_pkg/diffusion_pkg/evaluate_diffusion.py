"""Top-level evaluation entrypoint for Baseline, Force-Conditioned, and Force-Dreaming DP."""
from __future__ import annotations

import argparse
import gc
import subprocess
import sys
from pathlib import Path

import torch

from .common import load_yaml, write_json
from .evaluate_diffusion_protocols import VALID_PROTOCOLS, run_two_protocols
from .evaluation_policy_adapter import resolve_pretrained_model


def evaluate(
    config_path: str | Path,
    *,
    protocols: tuple[str, ...] | None = None,
    noise_seeds: list[int] | None = None,
    skip_wrench: bool = False,
    wrench_mode: str | None = None,
) -> dict:
    doc = load_yaml(config_path)
    ev = doc["evaluation"]

    checkpoints = ev.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError(
            "evaluation.checkpoints must be a non-empty YAML list "
            "(check indentation of '- /workspace/...' under 'checkpoints:')."
        )

    summary = run_two_protocols(
        config_path,
        protocols=protocols,
        noise_seeds_override=noise_seeds,
    )

    # Optionally launch force-dreaming wrench evaluation in a clean subprocess so GPU
    # memory from the DDIM policy is completely released first.
    first_pretrained = resolve_pretrained_model(checkpoints[0])
    has_force_head = (first_pretrained.parent / "force_dream_head.pt").is_file()
    if has_force_head and bool(ev.get("evaluate_force_head", False)) and not skip_wrench:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        mode = wrench_mode or str(ev.get("wrench_mode", "chunked"))
        cmd = [
            sys.executable,
            "-m",
            "diffusion_pkg.runner",
            "wrench-evaluate",
            "--config",
            str(config_path),
            "--wrench-mode",
            mode,
        ]
        subprocess.run(cmd, check=True)
        out_root = Path(ev["output_directory"]).expanduser().resolve()
        summary["wrench_evaluation"] = {
            "wrench_mode": mode,
            "output_directory": str(out_root / f"wrench_{mode}"),
        }
        write_json(out_root / "summary.json", summary)

    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_runner evaluate")
    parser.add_argument("--config", required=True, help="Path to evaluation YAML")
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=VALID_PROTOCOLS,
        default=None,
        help="Optional subset of protocols (teacher_forced, chunked_replay)",
    )
    parser.add_argument(
        "--noise-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Override fixed DDIM noise seeds (e.g., --noise-seeds 0 1 2 3 4)",
    )
    parser.add_argument(
        "--skip-wrench",
        action="store_true",
        help="Skip auxiliary wrench evaluation even when evaluate_force_head=true",
    )
    parser.add_argument(
        "--wrench-mode",
        choices=("chunked", "one_step", "all"),
        default=None,
        help="Override wrench evaluation mode for Force-Dreaming checkpoints",
    )
    args = parser.parse_args(argv)
    evaluate(
        args.config,
        protocols=tuple(args.protocols) if args.protocols else None,
        noise_seeds=args.noise_seeds,
        skip_wrench=args.skip_wrench,
        wrench_mode=args.wrench_mode,
    )


if __name__ == "__main__":
    main()