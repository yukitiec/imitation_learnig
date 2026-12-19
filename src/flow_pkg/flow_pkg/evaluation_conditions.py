"""Validate 24 episodes and two observations per each of 12 subsettings."""
import csv
from collections import Counter
from pathlib import Path

def read_mapping(path):
    with Path(path).open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty episode position mapping')
    result={}
    for r in rows:
        i=int(r['episode']);p=r['position'].lower().strip()
        if i in result:raise ValueError(f'Duplicate episode {i}')
        result[i]=p
    if set(result)!=set(range(101,125)):raise ValueError('Mapping must contain exactly episodes 101-124')
    for start,allowed in ((101,'abcd'),(109,'efgh'),(117,'efgh')):
        counts=Counter(result[i] for i in range(start,start+8))
        if set(counts)!=set(allowed) or any(v!=2 for v in counts.values()):
            raise ValueError(f'Condition {start}: expected exactly two episodes per position')
    return result

def condition(episode):
    if 101<=episode<=108:return 'seen_dark'
    if 109<=episode<=116:return 'unseen_normal'
    if 117<=episode<=124:return 'unseen_dark'
    raise ValueError(f'Unexpected episode {episode}')

def hit_frames(path):
    with Path(path).open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty hit-frame CSV')
    fields=rows[0]
    ek=next((k for k in ('episode','episode_index','episode_id') if k in fields),None)
    fk=next((k for k in ('image_frame_index','hitting_frame','hit_frame','frame_index') if k in fields),None)
    if not ek or not fk:raise ValueError(f'Unrecognized hit CSV columns: {list(fields)}')
    result={}
    for row in rows:
        e=int(row[ek]);f=int(row[fk])
        if e in result:raise ValueError(f'Duplicate hit frame {e}')
        result[e]=f
    if not set(range(101,125)).issubset(result):raise ValueError('Missing validation hit frames')
    return result
