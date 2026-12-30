"""Unified CLI entry point for ACT dataset conversion, training, evaluation, and runtime.

Subcommands are imported lazily so training Docker images (which omit ROS 2
packages) can execute ``convert``, ``train``, ``evaluate``, and ``compare``
cleanly, while ROS runtime images execute ``infer`` and ``filter``.
"""
from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Sequence

# Maps each CLI subcommand to the module exposing its ``main(argv)`` entry point.
COMMAND_MODULES: dict[str, str] = {
    "convert": "act_pkg.dataset_converter",
    "train": "act_pkg.train_act",
    "evaluate": "act_pkg.evaluate_act",
    "compare": "act_pkg.evaluation_compare",
    "infer": "act_pkg.inference_node",
    "filter": "act_pkg.filter_node",
}

# Commands that require the ROS 2 runtime environment.
ROS_ONLY_COMMANDS: frozenset[str] = frozenset({"infer", "filter"})

# Top-level ROS 2 packages whose absence indicates the wrong Docker image.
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
    module_name = COMMAND_MODULES[command]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        # Inspect the top-level package name so nested imports (e.g.,
        # 'sensor_msgs.msg') produce the same clear runtime-image error.
        missing_root = (error.name or "").split(".")[0]
        if command in ROS_ONLY_COMMANDS and missing_root in ROS_DEPENDENCY_ROOTS:
            raise RuntimeError(
                f"Command '{command}' requires the ROS runtime image "
                "(launch with 'python3 scripts/launch.py runtime -- ...'). "
                f"Missing dependency: {error.name}"
            ) from error
        raise

    handler = getattr(module, "main", None)
    if not callable(handler):
        raise RuntimeError(f"Module {module_name!r} does not expose a callable main()")
    return handler


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level subcommand parser (subcommand flags are forwarded)."""
    parser = argparse.ArgumentParser(
        prog="act_runner",
        description=(
            "ACT dataset conversion, training, two-protocol evaluation, "
            "cross-model comparison, ROS async inference, and command filtering."
        ),
    )
    parser.add_argument("command", choices=tuple(COMMAND_MODULES))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the subcommand and forward all remaining CLI flags to its handler."""
    parser = build_parser()
    arguments, remaining = parser.parse_known_args(argv)
    load_handler(arguments.command)(list(remaining))


if __name__ == "__main__":
    main()