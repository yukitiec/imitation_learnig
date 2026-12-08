from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

_EPISODE_PATTERN = re.compile(r"^episode_(\d+)$")


def normalize_ranges(ranges: Iterable[Iterable[int]]) -> list[tuple[int, int]]:
    normalized: list[tuple[int, int]] = []
    for value in ranges:
        pair = list(value)
        if len(pair) != 2:
            raise ValueError(f"Each episode range must contain [first, last], got {pair}")
        first, last = map(int, pair)
        if first < 0 or last < first:
            raise ValueError(f"Invalid inclusive episode range: [{first}, {last}]")
        normalized.append((first, last))
    if not normalized:
        raise ValueError("At least one episode range is required")
    return normalized


def expand_ranges(ranges: Iterable[Iterable[int]]) -> set[int]:
    indices: set[int] = set()
    for first, last in normalize_ranges(ranges):
        indices.update(range(first, last + 1))
    return indices


def episode_number(path: Path) -> int:
    match = _EPISODE_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Episode directory must match episode_XXXXXX: {path}")
    return int(match.group(1))


def select_episode_directories(raw_root: Path, episode_glob: str, ranges) -> list[Path]:
    requested = expand_ranges(ranges)
    available: dict[int, Path] = {}
    for path in raw_root.glob(episode_glob):
        if path.is_dir():
            available[episode_number(path)] = path
    missing = sorted(requested - available.keys())
    if missing:
        raise FileNotFoundError(f"Requested raw episode numbers are missing: {missing}")
    return [available[index] for index in sorted(requested)]


def validate_disjoint_splits(splits: dict) -> None:
    occupied: dict[int, str] = {}
    for split_name, split_cfg in splits.items():
        for index in expand_ranges(split_cfg["ranges"]):
            if index in occupied:
                raise ValueError(
                    f"Episode {index} appears in both '{occupied[index]}' and '{split_name}'"
                )
            occupied[index] = split_name
