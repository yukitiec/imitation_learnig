"""Diffusion Policy CLI entry point with lazy imports for ROS-independent workflows.

Subcommands are imported on demand so training Docker images (without ROS 2)
can run dataset conversion, training, force-dreaming fine-tuning, and offline
evaluation cleanly, while ROS runtime images execute ``infer``.
"""
from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Sequence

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
    """Lazily import the module for ``command`` and return its ``main`` entrypoint."""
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
    """Parse the diffusion subcommand and forward all remaining arguments."""
    parser = argparse.ArgumentParser(
        prog="diffusion_runner",
        description=(
            "Baseline, force-conditioned, and force-dreaming Diffusion Policy "
            "(Temporal U-Net + DDIM) dataset conversion, training, evaluation, and ROS inference."
        ),
    )
    parser.add_argument("command", choices=tuple(COMMANDS))
    args, remainder = parser.parse_known_args(argv)
    if remainder[:1] == ["--"]:
        remainder = remainder[1:]
    load_handler(args.command)(list(remainder))


if __name__ == "__main__":
    main()