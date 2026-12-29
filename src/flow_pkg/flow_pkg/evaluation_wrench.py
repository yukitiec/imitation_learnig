"""Physical wrench forecast metrics and impact-window peak diagnostics.

Only compares predictions sharing the exact same lead time (``t + 1``).
Force [N] and torque [Nm] are always summarized separately.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

AXES: tuple[str, ...] = ("fx", "fy", "fz", "tx", "ty", "tz")


def describe(values: ArrayLike) -> dict[str, int | float]:
    """Compute quantile, mean, MAE, and RMSE summary statistics for wrench errors."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Cannot summarize empty or non-finite wrench errors")

    q1, median, q3 = np.quantile(arr, [0.25, 0.50, 0.75])
    return {
        "count": int(arr.size),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "q4_max": float(arr.max()),
        "mean": float(arr.mean()),
        "mae": float(np.abs(arr).mean()),
        "rmse": float(np.sqrt(np.mean(np.square(arr)))),
    }


def _summarize_window(error: np.ndarray) -> dict[str, Any]:
    """Summarize force norm [N], torque norm [Nm], and signed per-axis errors."""
    return {
        "force_norm_error_N": describe(np.linalg.norm(error[:, :3], axis=1)),
        "torque_norm_error_Nm": describe(np.linalg.norm(error[:, 3:], axis=1)),
        "components": {
            axis: describe(error[:, idx]) for idx, axis in enumerate(AXES)
        },
    }


def _impact_peak_diagnostics(
    window_times: np.ndarray,
    window_pred: np.ndarray,
    window_truth: np.ndarray,
) -> dict[str, dict[str, float | str]]:
    """Compare peak force/torque magnitude and peak timing within the impact window."""
    peaks: dict[str, dict[str, float | str]] = {}
    for label, axis_slice, unit in (
        ("force", slice(0, 3), "N"),
        ("torque", slice(3, 6), "Nm"),
    ):
        pred_norm = np.linalg.norm(window_pred[:, axis_slice], axis=1)
        truth_norm = np.linalg.norm(window_truth[:, axis_slice], axis=1)
        pred_peak_idx = int(pred_norm.argmax())
        truth_peak_idx = int(truth_norm.argmax())

        pred_mag = float(pred_norm[pred_peak_idx])
        truth_mag = float(truth_norm[truth_peak_idx])
        pred_time = float(window_times[pred_peak_idx])
        truth_time = float(window_times[truth_peak_idx])

        peaks[label] = {
            "predicted_magnitude": pred_mag,
            "measured_magnitude": truth_mag,
            "signed_magnitude_error": pred_mag - truth_mag,
            "absolute_magnitude_error": abs(pred_mag - truth_mag),
            "predicted_time_s": pred_time,
            "measured_time_s": truth_time,
            "signed_timing_error_s": pred_time - truth_time,
            "absolute_timing_error_s": abs(pred_time - truth_time),
            "unit": unit,
        }
    return peaks


def evaluate_wrench(
    times: ArrayLike,
    predicted: ArrayLike,
    measured: ArrayLike,
    hit_time: float,
    window: float = 0.5,
) -> dict[str, Any]:
    """Evaluate physical 6D wrench forecasts overall and within ``hit_time +- window``."""
    t_arr = np.asarray(times, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    truth = np.asarray(measured, dtype=np.float64)

    if t_arr.ndim != 1 or pred.shape != truth.shape or pred.shape != (len(t_arr), 6):
        raise ValueError(
            f"Expected times (T,) and wrench arrays (T, 6); got "
            f"times={t_arr.shape}, pred={pred.shape}, truth={truth.shape}"
        )
    if (
        len(t_arr) == 0
        or not np.isfinite(t_arr).all()
        or not np.isfinite(pred).all()
        or not np.isfinite(truth).all()
        or (len(t_arr) > 1 and np.any(np.diff(t_arr) <= 0.0))
    ):
        raise ValueError("Invalid or non-increasing wrench timestamps/series")

    full_error = pred - truth
    results: dict[str, Any] = {"overall": _summarize_window(full_error)}

    impact_mask = np.abs(t_arr - float(hit_time)) <= float(window)
    if np.any(impact_mask):
        results["impact_pm0p5s"] = _summarize_window(full_error[impact_mask])
        results["impact_peaks"] = _impact_peak_diagnostics(
            t_arr[impact_mask],
            pred[impact_mask],
            truth[impact_mask],
        )
    else:
        results["impact_pm0p5s"] = None
        results["impact_peaks"] = None
        results["note"] = "No replanning forecast within impact window"

    return results