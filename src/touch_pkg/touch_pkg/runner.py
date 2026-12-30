"""Touch CLI entry point with lazy imports for ROS-independent training and evaluation.

Subcommands are imported lazily so training Docker images (which omit ROS 2
packages) can run dataset validation, force preparation, conversion, training,
and offline evaluation cleanly while ROS runtime images run ``infer``.
"""
from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Sequence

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

ROS_ONLY_COMMANDS: frozenset[str] = frozenset({"infer"})
ROS_DEPENDENCY_ROOTS: frozenset[str] = frozenset(
    {
        "rclpy",
        "cv_bridge",
        "cam_pkg",
        "sensor_msgs",
        "geometry_msgs",
        "std_msgs",
        "std_srvs",
    }
)


def load_handler(command: str) -> Callable[[Sequence[str] | None], None]:
    """Lazily import the module for ``command`` and return its ``main`` handler."""
    module_name = COMMANDS[command]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        missing_root = (error.name or "").split(".")[0]
        if command in ROS_ONLY_COMMANDS and missing_root in ROS_DEPENDENCY_ROOTS:
            raise RuntimeError(
                f"Command '{command}' requires the ROS runtime image "
                "(launch with 'python3 scripts/launch.py runtime -- ...'). "
                f"Missing dependency: {error.name}"
            ) from error
        raise

    entrypoint = getattr(module, "main", None)
    if not callable(entrypoint):
        raise RuntimeError(f"{module_name} does not expose a callable main()")
    return entrypoint


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the subcommand and forward all remaining arguments to its handler."""
    parser = argparse.ArgumentParser(
        prog="touch_runner",
        description=(
            "Force-conditioned and force-dreaming ACT dataset preparation, "
            "conversion, training, evaluation, and ROS inference."
        ),
    )
    parser.add_argument("command", choices=tuple(COMMANDS))
    args, remainder = parser.parse_known_args(argv)
    if remainder[:1] == ["--"]:
        remainder = remainder[1:]
    load_handler(args.command)(list(remainder))


if __name__ == "__main__":
    main()