from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from .dataset_converter import main as convert_main
from .evaluate_act import main as evaluate_main
from .filter_node import main as filter_main
from .inference_node import main as infer_main
from .train_act import main as train_main

CommandHandler = Callable[[Sequence[str] | None], None]
COMMANDS: dict[str, CommandHandler] = {
    "convert": convert_main,
    "train": train_main,
    "evaluate": evaluate_main,
    "infer": infer_main,
    "filter": filter_main,
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="act_runner",
        description="ACT conversion, training, evaluation, inference, and command filtering.",
    )
    parser.add_argument("command", choices=tuple(COMMANDS))
    arguments, remaining = parser.parse_known_args(argv)
    COMMANDS[arguments.command](list(remaining))


if __name__ == "__main__":
    main()
