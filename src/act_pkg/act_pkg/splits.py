"""Episode range parsing, selection, and split-disjointness validation.

Ensures raw UR5e episodes (``episode_XXXXXX``) are deterministically mapped to
non-overlapping dataset splits (e.g., ``train`` and ``validation``) with zero
train/validation leakage.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_EPISODE_PATTERN = re.compile(r"^episode_(\d+)$")


def _parse_int(value: Any, context: str) -> int:
    """Convert ``value`` to ``int`` while rejecting booleans."""
    if isinstance(value, bool):
        raise TypeError(f"{context} must be an integer, got bool ({value!r})")
    return int(value)


def normalize_ranges(ranges: Iterable[Iterable[int]]) -> list[tuple[int, int]]:
    """Validate and normalize inclusive ``[first, last]`` episode ranges."""
    normalized: list[tuple[int, int]] = []
    for entry in ranges:
        pair = list(entry)
        if len(pair) != 2:
            raise ValueError(
                f"Each episode range must contain [first, last], got {pair}"
            )
        first = _parse_int(pair[0], "Range start")
        last = _parse_int(pair[1], "Range end")
        if first < 0 or last < first:
            raise ValueError(f"Invalid inclusive episode range: [{first}, {last}]")
        normalized.append((first, last))

    if not normalized:
        raise ValueError("At least one episode range is required")
    return normalized


def expand_ranges(ranges: Iterable[Iterable[int]]) -> set[int]:
    """Expand inclusive ``[first, last]`` ranges into a set of episode indices."""
    indices: set[int] = set()
    for first, last in normalize_ranges(ranges):
        indices.update(range(first, last + 1))
    return indices


def episode_number(path: Path) -> int:
    """Parse the numeric index from an ``episode_<N>`` directory path."""
    match = _EPISODE_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Episode directory must match episode_XXXXXX: {path}")
    return int(match.group(1))


def select_episode_directories(
    raw_root: Path,
    episode_glob: str,
    ranges: Iterable[Iterable[int]],
) -> list[Path]:
    """Return sorted episode directories under ``raw_root`` matching ``ranges``.

    Raises:
        FileNotFoundError: If ``raw_root`` does not exist or any requested
            episode index is missing.
        ValueError: If two directories resolve to the same episode number.
    """
    root = Path(raw_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Raw episode root directory not found: {root}")

    requested = expand_ranges(ranges)
    available: dict[int, Path] = {}
    for path in sorted(root.glob(episode_glob)):
        if not path.is_dir():
            continue
        number = episode_number(path)
        if number in available:
            raise ValueError(
                f"Duplicate raw directories for episode {number}: "
                f"{available[number].name} and {path.name}"
            )
        available[number] = path

    missing = sorted(requested - available.keys())
    if missing:
        raise FileNotFoundError(
            f"Requested raw episode numbers are missing under {root}: {missing}"
        )
    return [available[index] for index in sorted(requested)]


def validate_disjoint_splits(splits: Mapping[str, Any]) -> None:
    """Verify that no episode index appears in more than one dataset split."""
    if not isinstance(splits, Mapping) or not splits:
        raise ValueError("dataset.splits must be a non-empty mapping")

    occupied: dict[int, str] = {}
    for split_name, split_cfg in splits.items():
        if not isinstance(split_cfg, Mapping) or "ranges" not in split_cfg:
            raise ValueError(f"Split '{split_name}' must define a 'ranges' list")
        for index in expand_ranges(split_cfg["ranges"]):
            if index in occupied:
                raise ValueError(
                    f"Episode {index} appears in both "
                    f"'{occupied[index]}' and '{split_name}'"
                )
            occupied[index] = split_name