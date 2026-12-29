"""Validated metadata helpers for the 24 held-out UR5e batting evaluation episodes.

Episode layout (raw IDs 101..124):
  - 101..108: ``seen_dark``     (positions a, b, c, d; 2 trials each; gain = 10)
  - 109..116: ``unseen_normal`` (positions e, f, g, h; 2 trials each; gain = 18)
  - 117..124: ``unseen_dark``   (positions e, f, g, h; 2 trials each; gain = 10)
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

EVALUATION_EPISODES: tuple[int, ...] = tuple(range(101, 125))
EPISODES: set[int] = set(EVALUATION_EPISODES)

CONDITIONS: tuple[str, ...] = ("seen_dark", "unseen_normal", "unseen_dark")
CONDITION_LAYOUT: tuple[tuple[str, int, str], ...] = (
    ("seen_dark", 101, "abcd"),
    ("unseen_normal", 109, "efgh"),
    ("unseen_dark", 117, "efgh"),
)
SUBSETTINGS: tuple[str, ...] = tuple(
    f"{cond_name}_{pos}"
    for cond_name, _, positions in CONDITION_LAYOUT
    for pos in positions
)

EPISODE_COLUMNS: tuple[str, ...] = (
    "idx_episode",
    "episode",
    "episode_index",
    "episode_id",
    "episode_number",
)
POSITION_COLUMNS: tuple[str, ...] = ("position", "position_label")
HIT_COLUMNS: tuple[str, ...] = (
    "hit_frame_index",
    "image_frame_index",
    "hitting_frame",
    "hit_frame",
    "frame_index",
)


def _read_episode_column(
    path: str | Path,
    episode_columns: tuple[str, ...],
    value_columns: tuple[str, ...],
) -> dict[int, str]:
    """Read a validated ``episode -> value`` mapping covering episodes 101..124."""
    csv_path = Path(path).expanduser()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        episode_col = next((col for col in episode_columns if col in fields), None)
        value_col = next((col for col in value_columns if col in fields), None)
        if episode_col is None or value_col is None:
            raise ValueError(
                f"{csv_path}: expected episode column in {episode_columns} and "
                f"value column in {value_columns}; got {fields}"
            )

        result: dict[int, str] = {}
        for row in reader:
            if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
                continue
            episode_id = int(row[episode_col])
            if episode_id in result:
                raise ValueError(f"{csv_path}: duplicate episode {episode_id}")
            result[episode_id] = row[value_col].strip()

    if set(result) != EPISODES:
        missing = sorted(EPISODES - set(result))
        extra = sorted(set(result) - EPISODES)
        raise ValueError(
            f"{csv_path}: expected episodes 101-124; missing={missing}, extra={extra}"
        )
    return result


def read_mapping(path: str | Path) -> dict[int, str]:
    """Load and verify the episode-to-position assignment (2 trials per sub-setting)."""
    raw_map = _read_episode_column(path, EPISODE_COLUMNS, POSITION_COLUMNS)
    mapping = {ep: pos.lower() for ep, pos in raw_map.items()}

    for cond_name, start_ep, allowed_positions in CONDITION_LAYOUT:
        counts = Counter(mapping[ep] for ep in range(start_ep, start_ep + 8))
        if set(counts) != set(allowed_positions) or any(
            count != 2 for count in counts.values()
        ):
            raise ValueError(
                f"Condition {cond_name!r} ({start_ep}..{start_ep + 7}): expected "
                f"exactly 2 trials for each of {allowed_positions!r}, got {dict(counts)}"
            )
    return mapping


def condition(episode: int) -> str:
    """Map raw episode ID (101..124) to its lighting/position evaluation condition."""
    if 101 <= episode <= 108:
        return "seen_dark"
    if 109 <= episode <= 116:
        return "unseen_normal"
    if 117 <= episode <= 124:
        return "unseen_dark"
    raise ValueError(f"Unexpected validation episode ID: {episode}")


def hit_frames(path: str | Path) -> dict[int, int]:
    """Load and verify the hitting image frame index for every validation episode."""
    raw_hits = _read_episode_column(path, EPISODE_COLUMNS, HIT_COLUMNS)
    hits = {ep: int(frame_idx) for ep, frame_idx in raw_hits.items()}
    if any(frame_idx < 0 for frame_idx in hits.values()):
        raise ValueError("Hitting frame indices must be non-negative")
    return hits