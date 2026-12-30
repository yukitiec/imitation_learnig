"""Baseline (6-D state) LeRobot dataset converter delegated to ``act_pkg``."""
from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Delegate baseline dataset conversion to ``act_pkg.dataset_converter``."""
    parser = argparse.ArgumentParser(
        prog="diffusion_runner convert",
        description="Convert baseline UR5e episodes to LeRobotDataset via act_pkg",
    )
    parser.add_argument("--config", required=True, help="Path to dataset.yaml")
    parser.add_argument(
        "--split", choices=("train", "validation", "all"), default="all"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from act_pkg.dataset_converter import main as act_convert

    delegated = ["--config", args.config, "--split", args.split]
    if args.overwrite:
        delegated.append("--overwrite")
    act_convert(delegated)


if __name__ == "__main__":
    main()