"""Validated raw episode metadata for the 24 held-out batting trials."""
from __future__ import annotations
import csv
from collections import Counter
from pathlib import Path

EPISODES = set(range(101, 125))
EPISODE_COLUMNS = ('idx_episode', 'episode', 'episode_index', 'episode_id', 'episode_number')
POSITION_COLUMNS = ('position', 'position_label')
HIT_COLUMNS = ('hit_frame_index', 'image_frame_index', 'hitting_frame', 'hit_frame', 'frame_index')

def _read(path, episode_columns, value_columns):
    path = Path(path).expanduser()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        ek = next((k for k in episode_columns if k in fields), None)
        vk = next((k for k in value_columns if k in fields), None)
        if ek is None or vk is None:
            raise ValueError(f'{path}: expected episode {episode_columns} and value {value_columns}; got {fields}')
        result = {}
        for row in reader:
            if not any((v or '').strip() for v in row.values() if isinstance(v, str)):
                continue
            episode = int(row[ek])
            if episode in result:
                raise ValueError(f'{path}: duplicate episode {episode}')
            result[episode] = row[vk].strip()
    if set(result) != EPISODES:
        raise ValueError(f'{path}: expected episodes 101-124; missing={sorted(EPISODES-set(result))}, extra={sorted(set(result)-EPISODES)}')
    return result

def read_mapping(path):
    result = {e: v.lower() for e, v in _read(path, EPISODE_COLUMNS, POSITION_COLUMNS).items()}
    for start, allowed in ((101, 'abcd'), (109, 'efgh'), (117, 'efgh')):
        counts = Counter(result[i] for i in range(start, start + 8))
        if set(counts) != set(allowed) or any(n != 2 for n in counts.values()):
            raise ValueError(f'Condition {start}: expected two trials for each of {allowed}, got {dict(counts)}')
    return result

def condition(episode):
    if 101 <= episode <= 108: return 'seen_dark'
    if 109 <= episode <= 116: return 'unseen_normal'
    if 117 <= episode <= 124: return 'unseen_dark'
    raise ValueError(f'Unexpected episode {episode}')

def hit_frames(path):
    result = {e: int(v) for e, v in _read(path, EPISODE_COLUMNS, HIT_COLUMNS).items()}
    if any(v < 0 for v in result.values()):
        raise ValueError('Hit frames must be nonnegative')
    return result
