"""Force-conditioned (12-D state) LeRobot dataset converter delegated to ``touch_pkg``."""
from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Delegate 12-D force-conditioned dataset conversion to ``touch_pkg``."""
    parser = argparse.ArgumentParser(
        prog="diffusion_runner force-convert",
        description="Convert prepared 12-D force-conditioned episodes via touch_pkg",
    )
    parser.add_argument("--config", required=True, help="Path to dataset_force_act.yaml")
    parser.add_argument(
        "--split", choices=("train", "validation", "all"), default="all"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    from touch_pkg.dataset_converter import main as touch_convert

    delegated = ["--config", args.config, "--split", args.split]
    if args.overwrite:
        delegated.append("--overwrite")
    touch_convert(delegated)


if __name__ == "__main__":
    main()