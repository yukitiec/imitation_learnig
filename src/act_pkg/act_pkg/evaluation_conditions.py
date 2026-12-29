"""Explicit episode-to-condition and 12-subsetting mapping for the 24-episode protocol.

Condition layout (episodes 101..124):
  - C1 (101..108): Seen positions (a, b, c, d), darker lighting (gain=10)
  - C2 (109..116): Unseen positions (e, f, g, h), normal lighting (gain=18)
  - C3 (117..124): Unseen positions (e, f, g, h), darker lighting (gain=10)

Each of the 12 (condition, position) subsettings must contain exactly 2 episodes.
"""
from __future__ import annotations

import csv
from pathlib import Path

RAW_EPISODE_IDS: tuple[int, ...] = tuple(range(101, 125))

CONDITION_SPECS: tuple[tuple[str, range, str], ...] = (
    ("C1_seen_positions_dark", range(101, 109), "abcd"),
    ("C2_unseen_positions_normal", range(109, 117), "efgh"),
    ("C3_unseen_positions_dark", range(117, 125), "efgh"),
)

CONDITION_ORDER: tuple[str, ...] = tuple(name for name, _, _ in CONDITION_SPECS)

ALL_SUBSETTINGS: tuple[str, ...] = tuple(
    f"{cond}_{pos}" for cond, _, positions in CONDITION_SPECS for pos in positions
)


def condition_for_episode(episode_id: int) -> str:
    """Return the canonical condition name for a validation episode index."""
    for name, id_range, _ in CONDITION_SPECS:
        if episode_id in id_range:
            return name
    raise ValueError(f"Unexpected validation episode index: {episode_id} (expected 101..124)")


# Backward-compatible export alias.
condition = condition_for_episode


def subsetting_for_episode(episode_id: int, positions: dict[int, str]) -> str:
    """Return the ``<condition>_<position>`` subsetting label for an episode."""
    return f"{condition_for_episode(episode_id)}_{positions[episode_id]}"


def load_positions(path: Path) -> dict[int, str]:
    """Load and strictly validate the explicit episode-to-position CSV mapping."""
    positions: dict[int, str] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            episode_id = int(row["idx_episode"])
            pos = row["position"].strip().lower()
            if episode_id in positions or len(pos) != 1 or pos not in "abcdefgh":
                raise ValueError(f"Invalid or duplicate episode position row: {row}")
            positions[episode_id] = pos

    if set(positions) != set(RAW_EPISODE_IDS):
        raise ValueError("Position map must contain episodes 101 through 124 exactly")

    for cond_name, id_range, expected_letters in CONDITION_SPECS:
        for letter in expected_letters:
            count = sum(positions[ep] == letter for ep in id_range)
            if count != 2:
                raise ValueError(
                    f"{cond_name}: position '{letter}' must appear exactly 2 times (found {count})"
                )
    return positions