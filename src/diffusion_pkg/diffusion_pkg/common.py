"""Shared YAML, atomic JSON, and atomic symlink utilities for ``diffusion_pkg``."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and verify its root is a non-empty mapping."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    value = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if value is None:
        raise ValueError(f"Configuration file is empty: {resolved}")
    if not isinstance(value, dict):
        raise ValueError(
            f"YAML root must be a mapping: {resolved}; got {type(value).__name__}"
        )
    return value


def write_json(path: str | Path, value: Any) -> None:
    """Atomically write pretty-printed UTF-8 JSON to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, indent=2) + "\n"

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(serialized)
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def atomic_symlink(link_path: Path, target_rel: str) -> None:
    """Atomically point ``link_path`` at ``target_rel`` without a missing-link window.

    Refuses to overwrite an existing regular file or non-symlink directory so
    checkpoint folders can never be accidentally destroyed.
    """
    if link_path.exists() and not link_path.is_symlink():
        raise FileExistsError(f"Refusing to replace non-symlink path: {link_path}")

    pending = link_path.with_name(f"{link_path.name}_pending")
    if pending.is_symlink():
        pending.unlink()
    elif pending.exists():
        raise FileExistsError(f"Unexpected non-symlink at pending path: {pending}")

    pending.symlink_to(target_rel, target_is_directory=True)
    os.replace(pending, link_path)