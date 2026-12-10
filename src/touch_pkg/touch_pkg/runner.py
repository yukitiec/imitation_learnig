from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

COMMANDS = {
    "validate": "touch_pkg.dataset_validator",
    "prepare": "touch_pkg.prepare_force",
    "convert": "touch_pkg.dataset_converter",
    "train": "touch_pkg.train_force_act",
    "evaluate": "touch_pkg.evaluate_force_act",
	"dream-train": "touch_pkg.train_force_dreaming",
}


def main(argv: Sequence[str] | None = None):
    p = argparse.ArgumentParser(prog="touch_runner")
    p.add_argument("command", choices=tuple(COMMANDS))
    a, r = p.parse_known_args(argv)
    r = r[1:] if r[:1] == ["--"] else r
    importlib.import_module(COMMANDS[a.command]).main(r)


if __name__ == "__main__":
    main()
