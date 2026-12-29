"""Reference trajectory selection, numerical differentiation, and integration.

Convention shared across ACT, Touch, Diffusion, and Flow evaluation:
  - ``action_prediction`` (default ``q_gello``): velocity supervision reference.
  - ``joint_angle_reconstruction`` (default ``q_robot``): initial state and
    ground-truth joint trajectory for integrated angle and UR5e FK pose errors.
  - ``acceleration`` (default ``q_gello``): low-pass filtered velocity reference
    before second-order differentiation.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import butter, sosfiltfilt

VALID_SOURCES: tuple[str, ...] = ("q_gello", "q_robot")
NUM_JOINTS = 6


@dataclass(frozen=True)
class References:
    """Which raw trajectory stream serves as reference for each metric group."""

    action_prediction: str = "q_gello"
    joint_angle_reconstruction: str = "q_robot"
    acceleration: str = "q_gello"

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> References:
        refs = cls(**(raw or {}))
        for field_name, source_name in vars(refs).items():
            if source_name not in VALID_SOURCES:
                raise ValueError(
                    f"Reference {field_name!r} must be one of {VALID_SOURCES}, "
                    f"got {source_name!r}"
                )
        return refs


def raw_trajectories(
    root: str | Path,
    episode: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load monotonically increasing timestamps and 6-DoF ``q_robot`` / ``q_gello``."""
    csv_path = Path(root) / f"episode_{episode:06d}" / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Raw episode CSV not found: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 3:
        raise ValueError(f"Insufficient rows ({len(rows)} < 3) in {csv_path}")

    header = rows[0]
    time_col = next((col for col in ("elapsed_time", "time") if col in header), None)
    if time_col is None:
        raise ValueError(f"Missing 'elapsed_time' or 'time' column in {csv_path}")

    times = np.array([float(row[time_col]) for row in rows], dtype=np.float64)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0.0):
        raise ValueError(f"Non-finite or non-increasing timestamps in {csv_path}")

    sources: dict[str, np.ndarray] = {}
    for name in ("q_robot", "q_gello"):
        cols = [f"{name}_{idx}" for idx in range(NUM_JOINTS)]
        if not all(col in header for col in cols):
            raise ValueError(f"Missing {name} joint columns in {csv_path}")
        values = np.array(
            [[float(row[col]) for col in cols] for row in rows],
            dtype=np.float64,
        )
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in {name} for {csv_path}")
        sources[name] = values

    return times, sources


def derivative(values: ArrayLike, times: ArrayLike) -> np.ndarray:
    """Compute second-order central numerical time derivative along axis 0."""
    return np.gradient(
        np.asarray(values, dtype=np.float64),
        np.asarray(times, dtype=np.float64),
        axis=0,
        edge_order=2,
    )


def filtered_velocity(
    joints: ArrayLike,
    times: ArrayLike,
    cutoff_hz: float | None,
) -> np.ndarray:
    """Differentiate joint angles and optionally apply a zero-phase Butterworth LPF."""
    t_arr = np.asarray(times, dtype=np.float64)
    vel = derivative(joints, t_arr)
    if cutoff_hz is None or float(cutoff_hz) <= 0.0:
        return vel

    sample_rate_hz = 1.0 / float(np.median(np.diff(t_arr)))
    cutoff = float(cutoff_hz)
    if cutoff >= sample_rate_hz / 2.0:
        raise ValueError(
            f"Low-pass cutoff ({cutoff} Hz) must be below Nyquist ({sample_rate_hz / 2.0:.2f} Hz)"
        )
    if len(vel) < 16:
        raise ValueError(
            f"Too few frames ({len(vel)}) for zero-phase Butterworth filtering"
        )

    sos = butter(2, cutoff, btype="lowpass", fs=sample_rate_hz, output="sos")
    return sosfiltfilt(sos, vel, axis=0)


def integrate(
    initial: ArrayLike,
    velocity: ArrayLike,
    times: ArrayLike,
) -> np.ndarray:
    """Reconstruct joint angles via trapezoidal integration from ``initial``."""
    q0 = np.asarray(initial, dtype=np.float64).reshape(NUM_JOINTS)
    vel = np.asarray(velocity, dtype=np.float64)
    t_arr = np.asarray(times, dtype=np.float64)

    reconstructed = np.empty_like(vel, dtype=np.float64)
    reconstructed[0] = q0
    dt = np.diff(t_arr)[:, None]
    reconstructed[1:] = q0 + np.cumsum(0.5 * (vel[1:] + vel[:-1]) * dt, axis=0)
    return reconstructed