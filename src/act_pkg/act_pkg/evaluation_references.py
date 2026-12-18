"""Independent reference choices for imitation, reconstruction and acceleration."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np

SOURCES = ('q_robot', 'q_gello')

@dataclass(frozen=True)
class ReferenceSettings:
    action_prediction: str = 'q_gello'
    joint_angle_reconstruction: str = 'q_robot'
    acceleration: str = 'q_gello'

    @classmethod
    def from_mapping(cls, mapping: dict | None) -> 'ReferenceSettings':
        mapping = mapping or {}
        if not isinstance(mapping, dict):
            raise ValueError('evaluation.references must be a mapping')
        unknown = set(mapping) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f'Unknown reference settings: {sorted(unknown)}')
        result = cls(**mapping)
        for name in cls.__dataclass_fields__:
            if getattr(result, name) not in SOURCES:
                raise ValueError(f'{name} must be one of {SOURCES}')
        return result


def read_joint_sources(episode: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    with (episode/'data.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 3:
        raise ValueError(f'Insufficient frames: {episode}')
    times = np.asarray([float(row['time']) for row in rows], dtype=float)
    frames = np.asarray([int(row['frame_index']) for row in rows], dtype=int)
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError(f'Invalid timestamps: {episode}')
    if not np.array_equal(frames, np.arange(len(rows))):
        raise ValueError(f'Noncontiguous frame indices: {episode}')
    sources = {}
    for source in SOURCES:
        try:
            values = np.asarray([[float(row[f'{source}_{j}']) for j in range(6)]
                                 for row in rows], dtype=float)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'Missing or invalid {source} in {episode}') from exc
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite {source}: {episode}')
        sources[source] = values
    return times, frames, sources


def reference_kinematics(sources: dict[str, np.ndarray], times: np.ndarray,
                         settings: ReferenceSettings, finite_difference,
                         lowpass_zero_phase, lowpass_hz: float | None) -> dict[str, np.ndarray]:
    result = {}
    for label, source in (('action', settings.action_prediction),
                          ('acceleration', settings.acceleration)):
        velocity = np.asarray(finite_difference(sources[source], times), dtype=float)
        if lowpass_hz is not None:
            velocity = np.asarray(lowpass_zero_phase(velocity, float(lowpass_hz),
                              1.0/np.median(np.diff(times))), dtype=float)
        result[f'{label}_velocity'] = velocity
    result['acceleration'] = np.asarray(finite_difference(result['acceleration_velocity'], times), dtype=float)
    return result
