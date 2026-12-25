"""Robust weighted image-space ball-flight fits (no 3-D reconstruction).

Parabolic mode uses only the latest ``window`` samples. Conic mode retains
ALL samples since the last ``clear()`` and fits a weighted implicit conic
once enough observations exist. Before that, conic mode uses the same
rolling-window parabolic fallback. Returned model keys remain compatible
with adjust_target.closest_point().
"""
from collections import deque

import numpy as np


class FlightPredictor:
    def __init__(self, mode='parabolic', window=10):
        if mode not in ('parabolic', 'conic'):
            raise ValueError('mode must be parabolic or conic')
        if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 4:
            raise ValueError('window must be an integer >= 4')
        self.mode = mode
        self.window = int(window)
        # Conic observations are deliberately unbounded until clear().
        self.samples = deque(maxlen=self.window if mode == 'parabolic' else None)

    def clear(self):
        """Start a new flight, discarding previous trajectory observations."""
        self.samples.clear()

    def add(self, stamp_ns, x, y):
        """Append a finite, strictly time-increasing pixel observation."""
        point = np.asarray([x, y], dtype=float)
        stamp = int(stamp_ns)
        if stamp <= 0 or not np.isfinite(point).all():
            return
        if self.samples and stamp <= self.samples[-1][0]:
            return
        self.samples.append((stamp, point))

    @staticmethod
    def _normalized(data):
        xy = np.stack([point for _, point in data])
        origin = xy.mean(axis=0)
        scale = np.maximum(xy.std(axis=0), 1.0)
        x, y = ((xy - origin) / scale).T
        weights = np.geomspace(0.35, 1.0, len(data))
        return xy, origin, scale, x, y, weights

    def _parabolic(self, data):
        if len(data) < 4:
            return None
        xy, origin, scale, x, y, weights = self._normalized(data)
        design = np.column_stack([x*x, x, np.ones_like(x)])
        if np.linalg.matrix_rank(design) < 3:
            return None
        w = weights.copy()
        for _ in range(5):
            coefficients = np.linalg.lstsq(
                design * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None
            )[0]
            residual = y - design @ coefficients
            robust = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 0.05)
            w = weights / np.maximum(1.0, np.abs(residual) / (1.345 * robust))
        if not np.isfinite(coefficients).all():
            return None
        return {
            'kind': 'parabolic', 'coefficients': coefficients.tolist(),
            'origin': origin.tolist(), 'scale': scale.tolist(),
            'samples': len(data), 'range_u': [float(xy[:, 0].min()), float(xy[:, 0].max())],
            'points': xy.tolist(),
        }

    def _conic(self, data):
        if len(data) < max(6, self.window):
            return None
        xy, origin, scale, x, y, weights = self._normalized(data)
        design = np.column_stack([x*x, x*y, y*y, x, y, np.ones_like(x)])
        if np.linalg.matrix_rank(design) < 5:
            return None
        # full_matrices=False is safe here because len(data) >= 6.
        _, _, vt = np.linalg.svd(design * np.sqrt(weights[:, None]), full_matrices=False)
        coefficients = vt[-1]
        if not np.isfinite(coefficients).all() or np.linalg.norm(coefficients) < 1e-10:
            return None
        return {
            'kind': 'conic', 'coefficients': coefficients.tolist(),
            'origin': origin.tolist(), 'scale': scale.tolist(),
            'samples': len(data), 'range_u': [float(xy[:, 0].min()), float(xy[:, 0].max())],
            'points': xy.tolist(),
        }

    def fit(self):
        if len(self.samples) < 4:
            return None
        if self.mode == 'parabolic':
            return self._parabolic(list(self.samples)[-self.window:])
        # Conic uses the full history; only its fallback uses the latest window.
        if len(self.samples) >= max(6, self.window):
            return self._conic(list(self.samples))
        return self._parabolic(list(self.samples)[-self.window:])
