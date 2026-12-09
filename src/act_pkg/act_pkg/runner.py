from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Sequence

# Store module names rather than importing every command at process startup.
# Training images intentionally do not contain ROS 2 Python packages such as
# rclpy, cv_bridge, or cam_pkg. Lazy importing allows convert/train/evaluate to
# run there while infer/filter remain available in the ROS runtime image.
COMMAND_MODULES: dict[str, str] = {
    "convert": "act_pkg.dataset_converter",
    "train": "act_pkg.train_act",
    "evaluate": "act_pkg.evaluate_act",
    "infer": "act_pkg.inference_node",
    "filter": "act_pkg.filter_node",
}


def load_handler(command: str) -> Callable[[Sequence[str] | None], None]:
    module_name = COMMAND_MODULES[command]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        # Give a targeted explanation only when the selected runtime command
        # needs ROS dependencies that are absent from the training image.
        if command in {"infer", "filter"} and error.name in {
            "rclpy",
            "cv_bridge",
            "cam_pkg",
            "sensor_msgs",
            "geometry_msgs",
            "std_msgs",
            "std_srvs",
        }:
            raise RuntimeError(
                f"The '{command}' command requires the ROS runtime image; "
                "launch with 'python3 scripts/launch.py runtime -- ...'. "
                f"Missing module: {error.name}"
            ) from error
        raise

    handler = getattr(module, "main", None)
    if not callable(handler):
        raise RuntimeError(f"{module_name} does not expose a callable main()")
    return handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="act_runner",
        description=(
            "ACT dataset conversion, training, evaluation, ROS inference, "
            "and command filtering."
        ),
    )
    parser.add_argument("command", choices=tuple(COMMAND_MODULES))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    arguments, remaining = parser.parse_known_args(argv)
    load_handler(arguments.command)(list(remaining))


if __name__ == "__main__":
    main()
