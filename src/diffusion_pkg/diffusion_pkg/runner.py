"""Diffusion Policy CLI with lazy imports for ROS-independent training and evaluation."""
from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

COMMANDS: dict[str, str] = {
    "convert": "diffusion_pkg.dataset_converter",
    "force-convert": "diffusion_pkg.force_dataset_converter",
    "train": "diffusion_pkg.train_diffusion",
    "dream-train": "diffusion_pkg.train_force_dreaming",
    "evaluate": "diffusion_pkg.evaluate_diffusion",
    "wrench-evaluate": "diffusion_pkg.evaluate_force_dreaming_wrench",
    "compare": "act_pkg.evaluation_compare",
    "infer": "diffusion_pkg.inference_node",
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diffusion_runner")
    parser.add_argument("command", choices=tuple(COMMANDS))
    args, remainder = parser.parse_known_args(argv)
    if remainder[:1] == ["--"]:
        remainder = remainder[1:]

    module = importlib.import_module(COMMANDS[args.command])
    entrypoint = getattr(module, "main", None)
    if not callable(entrypoint):
        raise RuntimeError(f"{COMMANDS[args.command]} has no callable main()")
    entrypoint(list(remainder))


if __name__ == "__main__":
    main()