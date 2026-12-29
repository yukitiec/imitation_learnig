"""Streaming accumulators, quantile summaries, and DDIM multi-seed diversity metrics."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


class Moments:
    """Running MAE, RMSE, and max-abs accumulator over fixed-width vectors."""

    def __init__(self, width: int = 6) -> None:
        self.width = int(width)
        self.n = 0
        self.abs = np.zeros(self.width, dtype=np.float64)
        self.sq = np.zeros(self.width, dtype=np.float64)
        self.maximum = np.zeros(self.width, dtype=np.float64)

    def update(self, values: np.ndarray | list[float]) -> None:
        x = np.asarray(values, dtype=np.float64).reshape(-1, self.width)
        if x.size == 0:
            return
        if not np.isfinite(x).all():
            raise ValueError("Non-finite values encountered in Moments.update()")
        self.n += int(x.shape[0])
        self.abs += np.abs(x).sum(axis=0)
        self.sq += (x * x).sum(axis=0)
        self.maximum = np.maximum(self.maximum, np.abs(x).max(axis=0))

    def result(self) -> dict[str, Any]:
        if self.n == 0:
            raise ValueError("Cannot compute Moments.result() on empty accumulator")
        return {
            "count": self.n,
            "mae": (self.abs / self.n).tolist(),
            "rmse": np.sqrt(self.sq / self.n).tolist(),
            "maximum": self.maximum.tolist(),
        }


class CSVWriter:
    """Lazy-header streaming CSV writer."""

    def __init__(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.path = target
        self._file = target.open("w", newline="", encoding="utf-8")
        self._writer: csv.DictWriter[str] | None = None

    def append(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row))
            self._writer.writeheader()
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> CSVWriter:
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()


def summarize_quantiles(values: np.ndarray | list[float]) -> dict[str, float | int]:
    """Compute complete boxplot statistics (Q0/min, Q1, Q2/median, Q3, Q4/max, MAE, RMSE)."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Cannot summarize empty or non-finite metric array")
    max_val = float(arr.max())
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "q1": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),
        "q3": float(np.quantile(arr, 0.75)),
        "q4": max_val,
        "max": max_val,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "mae": float(np.mean(np.abs(arr))),
        "rmse": float(np.sqrt(np.mean(arr * arr))),
    }


def compute_sample_diversity(
    samples: np.ndarray,
    target: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute per-frame multi-seed DDIM accuracy and diversity metrics.

    Args:
        samples: Predicted actions across K fixed noise seeds, shape ``(K, T, 6)``.
        target: Reference action velocities, shape ``(T, 6)``.

    Returns:
        Dictionary of per-frame 1D arrays of shape ``(T,)`` (and per-joint std ``(T, 6)``):
          - ``mean_prediction``: ``(T, 6)`` sample-averaged action velocity.
          - ``mean_prediction_err_l2``: L2 error of the sample-averaged prediction.
          - ``mean_sample_err_l2``: Mean over K seeds of per-seed L2 action error.
          - ``best_of_k_err_l2``: Minimum over K seeds of per-seed L2 action error.
          - ``prediction_std_per_joint``: ``(T, 6)`` sample std across K seeds.
          - ``prediction_std_l2``: ``(T,)`` L2 norm of per-joint sample std.
          - ``pairwise_sample_distance``: ``(T,)`` mean pairwise L2 distance across K seeds.
    """
    arr = np.asarray(samples, dtype=np.float64)
    ref = np.asarray(target, dtype=np.float64)
    if arr.ndim != 3 or ref.ndim != 2 or arr.shape[1:] != ref.shape:
        raise ValueError(
            f"Shape mismatch: expected samples (K, T, 6) and target (T, 6), "
            f"got samples={arr.shape}, target={ref.shape}"
        )

    num_seeds, num_frames, dof = arr.shape
    mean_pred = arr.mean(axis=0)  # (T, 6)
    per_seed_err_l2 = np.linalg.norm(arr - ref[None, :, :], axis=2)  # (K, T)

    mean_pred_err_l2 = np.linalg.norm(mean_pred - ref, axis=1)
    mean_sample_err_l2 = per_seed_err_l2.mean(axis=0)
    best_of_k_err_l2 = per_seed_err_l2.min(axis=0)

    if num_seeds > 1:
        std_per_joint = arr.std(axis=0, ddof=1)  # (T, 6)
        std_l2 = np.linalg.norm(std_per_joint, axis=1)
        # Pairwise L2 distances across all K*(K-1)/2 seed pairs per frame.
        diff = arr[:, None, :, :] - arr[None, :, :, :]  # (K, K, T, 6)
        pair_dists = np.linalg.norm(diff, axis=3)       # (K, K, T)
        tri_i, tri_j = np.triu_indices(num_seeds, k=1)
        pairwise_dist = pair_dists[tri_i, tri_j, :].mean(axis=0)
    else:
        std_per_joint = np.zeros((num_frames, dof), dtype=np.float64)
        std_l2 = np.zeros(num_frames, dtype=np.float64)
        pairwise_dist = np.zeros(num_frames, dtype=np.float64)

    return {
        "mean_prediction": mean_pred,
        "mean_prediction_err_l2": mean_pred_err_l2,
        "mean_sample_err_l2": mean_sample_err_l2,
        "best_of_k_err_l2": best_of_k_err_l2,
        "prediction_std_per_joint": std_per_joint,
        "prediction_std_l2": std_l2,
        "pairwise_sample_distance": pairwise_dist,
    }