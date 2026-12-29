"""Reference trajectory loading and kinematics differentiation for offline evaluation."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

JOINT_SOURCES = ("q_robot", "q_gello")
WRENCH_COLUMNS = ("fx", "fy", "fz", "tx", "ty", "tz")


@dataclass(frozen=True)
class ReferenceSettings:
    """Independent ground-truth reference choices for velocity, angle, and acceleration."""

    action_prediction: str = "q_gello"
    joint_angle_reconstruction: str = "q_robot"
    acceleration: str = "q_gello"

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, str] | None) -> ReferenceSettings:
        data = dict(mapping or {})
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown reference settings: {sorted(unknown)}")
        settings = cls(**data)
        for field_name in cls.__dataclass_fields__:
            value = getattr(settings, field_name)
            if value not in JOINT_SOURCES:
                raise ValueError(
                    f"references.{field_name} must be one of {JOINT_SOURCES}, got {value!r}"
                )
        return settings


def read_joint_sources(
    episode_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Read timestamps, contiguous frame indices, and both joint sources from ``data.csv``."""
    csv_path = episode_dir / "data.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 3:
        raise ValueError(f"Episode has fewer than 3 frames: {episode_dir}")

    times = np.asarray([float(row["time"]) for row in rows], dtype=np.float64)
    frames = np.asarray([int(row["frame_index"]) for row in rows], dtype=np.int64)

    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0.0):
        raise ValueError(f"Non-increasing or non-finite timestamps in {episode_dir}")
    if not np.array_equal(frames, np.arange(len(rows), dtype=np.int64)):
        raise ValueError(f"Non-contiguous frame_index sequence in {episode_dir}")

    sources: dict[str, np.ndarray] = {}
    for source_name in JOINT_SOURCES:
        try:
            values = np.asarray(
                [[float(row[f"{source_name}_{j}"]) for j in range(6)] for row in rows],
                dtype=np.float64,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Missing or invalid {source_name} columns in {episode_dir}") from error
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {source_name} entries in {episode_dir}")
        sources[source_name] = values

    return times, frames, sources


def read_optional_wrench(episode_dir: Path) -> np.ndarray | None:
    """Read 6D end-effector wrench ``[fx, fy, fz, tx, ty, tz]`` if present in ``data.csv``."""
    csv_path = episode_dir / "data.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            return None
        column_lookup = {name.lower(): name for name in reader.fieldnames}
        # Support either fx..tz or f_ee_0..5 / wrench_0..5 naming conventions.
        if all(col in column_lookup for col in WRENCH_COLUMNS):
            keys = [column_lookup[col] for col in WRENCH_COLUMNS]
        elif all(f"wrench_{j}" in column_lookup for j in range(6)):
            keys = [column_lookup[f"wrench_{j}"] for j in range(6)]
        else:
            return None
        rows = list(reader)

    wrench = np.asarray(
        [[float(row[key]) for key in keys] for row in rows],
        dtype=np.float64,
    )
    if not np.isfinite(wrench).all():
        raise ValueError(f"Non-finite wrench entries in {episode_dir}")
    return wrench


def reference_kinematics(
    sources: dict[str, np.ndarray],
    times: np.ndarray,
    settings: ReferenceSettings,
    finite_difference: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lowpass_zero_phase: Callable[[np.ndarray, float, float], np.ndarray],
    lowpass_hz: float | None,
) -> dict[str, np.ndarray]:
    """Compute reference velocities and accelerations from configured joint sources."""
    sample_rate_hz = 1.0 / float(np.median(np.diff(times)))
    result: dict[str, np.ndarray] = {}

    for label, source_name in (
        ("action", settings.action_prediction),
        ("acceleration", settings.acceleration),
    ):
        velocity = np.asarray(finite_difference(sources[source_name], times), dtype=np.float64)
        if lowpass_hz is not None:
            velocity = np.asarray(
                lowpass_zero_phase(velocity, float(lowpass_hz), sample_rate_hz),
                dtype=np.float64,
            )
        result[f"{label}_velocity"] = velocity

    result["acceleration"] = np.asarray(
        finite_difference(result["acceleration_velocity"], times),
        dtype=np.float64,
    )
    return result