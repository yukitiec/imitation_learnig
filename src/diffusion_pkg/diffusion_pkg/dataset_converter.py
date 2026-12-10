from __future__ import annotations

import argparse


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Reuse validated ACT-format LeRobot conversion"
    )
    p.add_argument("--config", required=True)
    p.add_argument(
        "--split", choices=("train", "validation", "all"), default="all"
    )
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    from act_pkg.dataset_converter import main as convert

    delegated = ["--config", a.config, "--split", a.split]
    if a.overwrite:
        delegated.append("--overwrite")
    convert(delegated)


if __name__ == "__main__":
    main()
