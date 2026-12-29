"""Wrench forecasting metrics (Metrics 5 & 6) with explicit force/torque units."""
from __future__ import annotations

from typing import Any

import numpy as np

from .evaluation_streaming import summarize_quantiles

WRENCH_AXIS_LABELS: tuple[str, ...] = (
    "Fx [N]",
    "Fy [N]",
    "Fz [N]",
    "Tx [Nm]",
    "Ty [Nm]",
    "Tz [Nm]",
)


def summary(values: np.ndarray | list[float]) -> dict[str, float | int]:
    """Alias to full Q0-Q4 boxplot quantile summary."""
    return summarize_quantiles(values)


def wrench_metrics(
    times: np.ndarray,
    predicted: np.ndarray,
    target: np.ndarray,
    hit_time: float,
    window: float = 0.5,
) -> dict[str, Any]:
    """Evaluate 6D wrench prediction accuracy over overall and impact (+/- 0.5 s) windows."""
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)

    if p.shape != y.shape or p.shape != (len(t), 6):
        raise ValueError(f"Expected aligned [T, 6] wrench, got pred={p.shape}, target={y.shape}")
    if not np.isfinite(p).all() or not np.isfinite(y).all() or not np.all(np.diff(t) > 0.0):
        raise ValueError("Non-finite wrench values or non-increasing timestamps")

    impact_mask = np.abs(t - float(hit_time)) <= float(window)
    result: dict[str, Any] = {}

    for window_name, mask in (
        ("overall", np.ones(len(t), dtype=bool)),
        ("impact_pm0p5s", impact_mask),
    ):
        if not np.any(mask):
            raise ValueError(f"Empty wrench evaluation window '{window_name}'")
        delta = p[mask] - y[mask]
        result[window_name] = {
            "force_norm_error_N": summarize_quantiles(np.linalg.norm(delta[:, :3], axis=1)),
            "torque_norm_error_Nm": summarize_quantiles(np.linalg.norm(delta[:, 3:], axis=1)),
            "force_component_error_N": [summarize_quantiles(delta[:, j]) for j in range(3)],
            "torque_component_error_Nm": [summarize_quantiles(delta[:, j]) for j in range(3, 6)],
        }

    # Impact peak magnitude and timing differences relative to hit_time.
    impact_t = t[impact_mask]
    peaks: dict[str, dict[str, float | str]] = {}
    for channel, sl, units in (("force", slice(0, 3), "N"), ("torque", slice(3, 6), "Nm")):
        pred_norm = np.linalg.norm(p[impact_mask, sl], axis=1)
        true_norm = np.linalg.norm(y[impact_mask, sl], axis=1)
        idx_p = int(np.argmax(pred_norm))
        idx_y = int(np.argmax(true_norm))
        t_pred = float(impact_t[idx_p])
        t_true = float(impact_t[idx_y])

        peaks[channel] = {
            "predicted_magnitude": float(pred_norm[idx_p]),
            "measured_magnitude": float(true_norm[idx_y]),
            "signed_magnitude_error": float(pred_norm[idx_p] - true_norm[idx_y]),
            "absolute_magnitude_error": float(abs(pred_norm[idx_p] - true_norm[idx_y])),
            "predicted_time_s": t_pred,
            "measured_time_s": t_true,
            "predicted_offset_from_hit_s": t_pred - float(hit_time),
            "measured_offset_from_hit_s": t_true - float(hit_time),
            "signed_timing_error_s": t_pred - t_true,
            "absolute_timing_error_s": abs(t_pred - t_true),
            "units": units,
        }
    result["impact_peaks"] = peaks
    return result