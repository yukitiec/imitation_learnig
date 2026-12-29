"""Wrench error metrics with explicit physical units, impact windows, and peak timing.

Implements Metrics 5 and 6:
  - Metric 5 (Overall): Q1, median (Q2), Q3, Q4 (max), min, MAE, RMSE across all frames.
  - Metric 6 (Impact +/- 0.5 s): Same error distribution inside |t - t_hit| <= 0.5 s,
    plus peak force/torque magnitude difference and peak timing offset from impact.
"""

from __future__ import annotations

from typing import Any

import numpy as np

WRENCH_AXIS_LABELS: tuple[str, ...] = ("Fx [N]", "Fy [N]", "Fz [N]", "Tx [Nm]", "Ty [Nm]", "Tz [Nm]")


def summarize(values: np.ndarray | list[float]) -> dict[str, float | int]:
    """Compute complete boxplot quantiles and error statistics for a 1D metric array."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Cannot summarize empty or non-finite metric array")
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "q1": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),
        "q3": float(np.quantile(arr, 0.75)),
        "q4": float(arr.max()),
        "max": float(arr.max()),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "mae": float(np.mean(np.abs(arr))),
        "rmse": float(np.sqrt(np.mean(arr * arr))),
    }


def evaluate_wrench(
    times: np.ndarray,
    predicted: np.ndarray,
    measured: np.ndarray,
    hit_time: float,
    window: float = 0.5,
) -> dict[str, Any]:
    """Evaluate 6D wrench prediction accuracy over overall and impact (+/- 0.5 s) windows."""
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    y = np.asarray(measured, dtype=np.float64)

    if p.shape != y.shape or p.shape != (len(t), 6):
        raise ValueError(f"Expected wrench shape ({len(t)}, 6), got pred={p.shape}, true={y.shape}")
    if not np.isfinite(p).all() or not np.isfinite(y).all() or not np.all(np.diff(t) > 0.0):
        raise ValueError("Non-finite wrench values or non-increasing timestamps")

    impact_mask = np.abs(t - hit_time) <= float(window)
    results: dict[str, Any] = {}

    for window_name, mask in (
        ("overall", np.ones(len(t), dtype=bool)),
        ("impact_pm0p5s", impact_mask),
    ):
        if not np.any(mask):
            raise ValueError(f"No samples found inside wrench window '{window_name}'")
        delta = p[mask] - y[mask]
        results[window_name] = {
            "force_norm_error_N": summarize(np.linalg.norm(delta[:, :3], axis=1)),
            "torque_norm_error_Nm": summarize(np.linalg.norm(delta[:, 3:], axis=1)),
            "force_component_error_N": [summarize(delta[:, j]) for j in range(3)],
            "torque_component_error_Nm": [summarize(delta[:, j]) for j in range(3, 6)],
        }

    # Impact peak magnitude and peak timing differences relative to hit_time.
    impact_t = t[impact_mask]
    peaks: dict[str, dict[str, float | str]] = {}
    for name, section, units in (("force", slice(0, 3), "N"), ("torque", slice(3, 6), "Nm")):
        pred_norm = np.linalg.norm(p[impact_mask, section], axis=1)
        true_norm = np.linalg.norm(y[impact_mask, section], axis=1)
        idx_pred = int(np.argmax(pred_norm))
        idx_true = int(np.argmax(true_norm))
        t_pred = float(impact_t[idx_pred])
        t_true = float(impact_t[idx_true])

        peaks[name] = {
            "predicted_magnitude": float(pred_norm[idx_pred]),
            "measured_magnitude": float(true_norm[idx_true]),
            "signed_magnitude_error": float(pred_norm[idx_pred] - true_norm[idx_true]),
            "absolute_magnitude_error": float(abs(pred_norm[idx_pred] - true_norm[idx_true])),
            "predicted_time_s": t_pred,
            "measured_time_s": t_true,
            "predicted_offset_from_hit_s": t_pred - float(hit_time),
            "measured_offset_from_hit_s": t_true - float(hit_time),
            "signed_timing_error_s": t_pred - t_true,
            "absolute_timing_error_s": abs(t_pred - t_true),
            "units": units,
        }
    results["impact_peaks"] = peaks
    return results