"""Reproducible, bounded candidate warm-up poses. Planning only, no actuation.

The candidate list must be checked against joint limits, racket/environment
collision geometry and the physical workspace before any moveJ execution.
"""
import numpy as np


def plan_warmup(initial, range_deg=10.0, duration_sec=20.0, seed=42, steps=20):
    center = np.asarray(initial, dtype=float)
    if center.shape != (6,) or not np.isfinite(center).all():
        raise ValueError('initial must contain six finite joint angles')
    if not 10 <= duration_sec <= 30 or not 0 < range_deg <= 10 or steps < 2:
        raise ValueError('Warm-up requires 10-30 seconds and range (0,10] degrees')
    rng = np.random.default_rng(seed)
    radius = np.deg2rad(range_deg)
    candidates = [center.copy()]
    for _ in range(steps):
        candidates.append(center + rng.uniform(-radius, radius, size=6))
    candidates.append(center.copy())
    return np.asarray(candidates)
