from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from .dataset_converter import main as convert_main
from .evaluate_act import main as evaluate_main
from .train_act import main as train_main

CommandHandler = Callable[[Sequence[str] | None], None]

COMMANDS: dict[str, CommandHandler] = {
    "convert": convert_main,
    "train": train_main,
    "evaluate": evaluate_main,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="act_runner",
        description="Run ACT dataset conversion, training, or offline evaluation.",
    )
    parser.add_argument(
        "command",
        choices=tuple(COMMANDS),
        help="Operation to run: convert, train, or evaluate.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    arguments, remaining = parser.parse_known_args(argv)
    handler = COMMANDS[arguments.command]
    handler(list(remaining))


if __name__ == "__main__":
    main()
