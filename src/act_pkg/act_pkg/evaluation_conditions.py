"""Explicit episode-to-position mapping; never infer position from order."""
from __future__ import annotations
import csv
from pathlib import Path
from .evaluation_metrics import condition


def load_positions(path: Path) -> dict[int, str]:
    positions = {}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            index, position = int(row['idx_episode']), row['position'].strip().lower()
            if index in positions or position not in 'abcdefgh' or len(position) != 1:
                raise ValueError(f'Invalid or duplicate episode position: {row}')
            positions[index] = position
    if set(positions) != set(range(101, 125)):
        raise ValueError('Position map must contain episodes 101 through 124 exactly')
    for group, ids, expected in [('C1', range(101,109), 'abcd'),
                                 ('C2', range(109,117), 'efgh'),
                                 ('C3', range(117,125), 'efgh')]:
        for p in expected:
            if sum(positions[i] == p for i in ids) != 2:
                raise ValueError(f'{group}: position {p} must have two episodes')
    return positions
