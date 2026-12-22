#!/usr/bin/env python3
"""Repair both Dockerfile parse errors without changing existing functionality.

The earlier patch introduced bare 'python3' commands following heredoc
terminators. Each must begin a new Dockerfile RUN instruction.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil


def fix(source: str) -> str:
    changes = {
        "PY_CHECK_DEPENDENCIES\n    python3 - <<'PY_CHECK_MPC'":
            "PY_CHECK_DEPENDENCIES\nRUN python3 - <<'PY_CHECK_MPC'",
        "PY_CHECK_DEPENDENCIES\n    python3 - <<'PY'":
            "PY_CHECK_DEPENDENCIES\nRUN python3 - <<'PY'",
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise ValueError(f'Expected one malformed block, found {source.count(old)}: {old!r}')
        source = source.replace(old, new, 1)
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('dockerfile', type=Path, nargs='?', default=Path('docker/Dockerfile.runtime'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    original = args.dockerfile.read_text()
    updated = fix(original)
    if args.dry_run:
        print('Both malformed blocks found; no changes written.')
        return
    backup = args.dockerfile.with_name(args.dockerfile.name + '.before_parse_fix')
    if backup.exists():
        raise FileExistsError(f'Backup exists: {backup}')
    shutil.copy2(args.dockerfile, backup)
    args.dockerfile.write_text(updated)
    print(f'Fixed: {args.dockerfile}\nBackup: {backup}')


if __name__ == '__main__':
    main()
