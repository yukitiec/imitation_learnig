from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    module: str
    help: str


COMMANDS: dict[str, Command] = {
    "validate": Command("touch_pkg.dataset_validator", "Validate raw force demonstrations."),
    "prepare": Command("touch_pkg.prepare_force", "Prepare calibrated force episodes."),
    "convert": Command("touch_pkg.dataset_converter", "Convert force episodes to LeRobotDataset."),
    "train": Command("touch_pkg.train_force_act", "Train force-conditioned ACT (Step 7)."),
    "evaluate": Command("touch_pkg.evaluate_force_act", "Evaluate ACT action predictions."),
    "dream-train": Command(
        "touch_pkg.train_force_dreaming",
        "Train force-dreaming ACT with future-wrench supervision (Step 8).",
    ),
}


def command_help() -> str:
    return "\n".join(f"  {name:<12} {command.help}" for name, command in COMMANDS.items())


def strip_separator(arguments: Sequence[str]) -> list[str]:
    result = list(arguments)
    return result[1:] if result[:1] == ["--"] else result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="touch_runner",
        description="touch_pkg command dispatcher",
        epilog="Commands:\n" + command_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=tuple(COMMANDS), help="Command to execute")
    args, remainder = parser.parse_known_args(argv)
    command = COMMANDS[args.command]
    try:
        module = importlib.import_module(command.module)
    except ImportError as error:
        raise RuntimeError(
            f"Could not import module for '{args.command}': {command.module}"
        ) from error
    entrypoint = getattr(module, "main", None)
    if not callable(entrypoint):
        raise RuntimeError(f"{command.module} does not expose a callable main(argv)")
    entrypoint(strip_separator(remainder))


if __name__ == "__main__":
    main()
