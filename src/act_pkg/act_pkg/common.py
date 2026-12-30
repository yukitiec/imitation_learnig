"""Shared utilities for UR5e imitation learning pipelines.

Provides YAML/JSON I/O, deterministic seeding, and signal-processing helpers
used during dataset conversion (joint-angle differentiation and zero-phase
low-pass filtering). Optional heavy dependencies (PyTorch, SciPy) are imported
lazily so lightweight tooling and ROS nodes can import this module cleanly.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Canonical UR5e joint ordering shared across dataset conversion, training,
# evaluation, and ROS runtime nodes.
JOINT_NAMES: list[str] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and ensure its root document is a mapping."""
    resolved_path = Path(path)
    with resolved_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {resolved_path}")
    return data


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and (if installed) PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        # PyTorch is intentionally optional in lightweight utility/ROS containers.
        pass


def write_json(path: str | Path, obj: Any) -> None:
    """Serialize ``obj`` to pretty-printed, key-sorted JSON, creating parents."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, sort_keys=True)


def wrap_delta(x: np.ndarray) -> np.ndarray:
    """Wrap angular differences (in radians) into the principal interval (-pi, pi]."""
    return np.arctan2(np.sin(x), np.cos(x))


def finite_difference(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Estimate angular velocity dq/dt from joint angles and timestamps.

    Uses forward/backward differences at the endpoints and centered differences
    at interior frames. Every angle difference is passed through ``wrap_delta``
    so joint wrap-around across +/-pi does not create artificial velocity spikes.

    Args:
        q: Joint positions in radians with shape ``(T,)`` or ``(T, D, ...)``.
        t: Strictly increasing, finite timestamps in seconds with shape ``(T,)``.

    Returns:
        Array of angular velocities (rad/s) with the same shape as ``q`` in
        ``float64`` precision.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)

    if t_arr.ndim != 1:
        raise ValueError(f"Timestamps must be a 1-D array, got shape {t_arr.shape}")
    if len(t_arr) < 3:
        raise ValueError("At least three frames are required")
    if q_arr.shape[0] != len(t_arr):
        raise ValueError(
            f"Frame count mismatch: q has {q_arr.shape[0]} frames, t has {len(t_arr)}"
        )
    if np.any(~np.isfinite(t_arr)) or np.any(np.diff(t_arr) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing")

    velocity = np.empty_like(q_arr, dtype=np.float64)

    # First-order endpoint differences.
    velocity[0] = wrap_delta(q_arr[1] - q_arr[0]) / (t_arr[1] - t_arr[0])
    velocity[-1] = wrap_delta(q_arr[-1] - q_arr[-2]) / (t_arr[-1] - t_arr[-2])

    # Second-order centered differences for interior frames.
    # Reshape dt to broadcast across arbitrary trailing joint dimensions.
    dt_central = t_arr[2:] - t_arr[:-2]
    broadcast_shape = (len(dt_central),) + (1,) * (q_arr.ndim - 1)
    velocity[1:-1] = (
        wrap_delta(q_arr[2:] - q_arr[:-2]) / dt_central.reshape(broadcast_shape)
    )
    return velocity


def lowpass_zero_phase(
    x: np.ndarray,
    cutoff_hz: float,
    sample_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter along axis 0 (time).

    Zero-phase filtering (``sosfiltfilt``) removes high-frequency differentiation
    noise without introducing time lag into action targets. Setting
    ``cutoff_hz <= 0`` disables filtering and returns ``x`` unchanged.

    Args:
        x: Time-series signal with time along axis 0.
        cutoff_hz: Cutoff frequency in Hz (``<= 0`` disables filtering).
        sample_hz: Sampling frequency in Hz (must be positive).
        order: Butterworth filter order (default: 4).
    """
    if cutoff_hz <= 0:
        return x
    if sample_hz <= 0:
        raise ValueError(f"sample_hz must be positive, got {sample_hz}")

    nyquist = sample_hz / 2.0
    if not 0.0 < cutoff_hz < nyquist:
        raise ValueError(
            f"action_lowpass_hz ({cutoff_hz} Hz) must lie strictly between "
            f"0 and Nyquist ({nyquist} Hz)"
        )

    from scipy.signal import butter, sosfiltfilt

    sos = butter(order, cutoff_hz / nyquist, btype="low", output="sos")
    return sosfiltfilt(sos, x, axis=0)