"""Touch CLI with lazy imports for ROS-independent training and evaluation."""
from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

# Lazy imports prevent ROS dependencies from loading inside the training Docker image.
COMMANDS: dict[str, str] = {
    "validate": "touch_pkg.dataset_validator",
    "prepare": "touch_pkg.prepare_force",
    "convert": "touch_pkg.dataset_converter",
    "train": "touch_pkg.train_force_act",
    "evaluate": "touch_pkg.evaluate_force_act",
    "dream-train": "touch_pkg.train_force_dreaming",
    "dream-evaluate": "touch_pkg.evaluate_force_dreaming",
    "compare": "act_pkg.evaluation_compare",
    "infer": "touch_pkg.inference_node",
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="touch_runner")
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