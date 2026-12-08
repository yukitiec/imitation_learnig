from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def wrap_delta(x: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(x), np.cos(x))


def finite_difference(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(t) < 3:
        raise ValueError("At least three frames are required")
    if np.any(~np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing")
    out = np.empty_like(q, dtype=np.float64)
    out[0] = wrap_delta(q[1] - q[0]) / (t[1] - t[0])
    out[-1] = wrap_delta(q[-1] - q[-2]) / (t[-1] - t[-2])
    dt = t[2:] - t[:-2, None] if False else None
    for i in range(1, len(t) - 1):
        out[i] = wrap_delta(q[i + 1] - q[i - 1]) / (t[i + 1] - t[i - 1])
    return out


def lowpass_zero_phase(
    x: np.ndarray, cutoff_hz: float, sample_hz: float, order: int = 4
) -> np.ndarray:
    if cutoff_hz <= 0:
        return x
    from scipy.signal import butter, sosfiltfilt

    nyquist = sample_hz / 2
    if not 0 < cutoff_hz < nyquist:
        raise ValueError("action_lowpass_hz must lie between 0 and Nyquist")
    return sosfiltfilt(
        butter(order, cutoff_hz / nyquist, btype="low", output="sos"), x, axis=0
    )
