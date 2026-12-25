"""Robust weighted image-space ball flight fits (no 3-D reconstruction)."""
from collections import deque
import numpy as np


class FlightPredictor:
    def __init__(self, mode='parabolic', window=10):
        if mode not in ('parabolic', 'conic') or int(window) < 4:
            raise ValueError('mode must be parabolic/conic; window >= 4')
        self.mode, self.window = mode, int(window)
        self.samples = deque(maxlen=max(self.window, 12))

    def clear(self):
        self.samples.clear()

    def add(self, stamp_ns, x, y):
        p = np.asarray([x, y], float)
        if not np.isfinite(p).all():
            return
        if self.samples and stamp_ns <= self.samples[-1][0]:
            return
        self.samples.append((int(stamp_ns), p))

    def fit(self):
        data = list(self.samples)[-self.window:]
        if len(data) < 4:
            return None
        xy = np.stack([v for _, v in data]); u, v = xy.T
        # Center/scale improve conditioning of image-space polynomials.
        mu = xy.mean(axis=0); scale = np.maximum(xy.std(axis=0), 1.0)
        x, y = ((xy - mu) / scale).T
        weights = np.geomspace(0.35, 1.0, len(data))
        if self.mode == 'conic' and len(data) >= max(6, self.window):
            design = np.column_stack([x*x, x*y, y*y, x, y, np.ones_like(x)])
            if np.linalg.matrix_rank(design) < 5:
                return None
            _, _, vt = np.linalg.svd(design * np.sqrt(weights[:, None]), full_matrices=False)
            coef = vt[-1]
            if np.linalg.norm(coef) < 1e-10:
                return None
            return {'kind':'conic', 'coefficients':coef.tolist(), 'origin':mu.tolist(),
                    'scale':scale.tolist(), 'samples':len(data), 'range_u': [float(u.min()),float(u.max())],
                    'points':xy.tolist()}
        # Iteratively reweighted LS: y = A*x^2 + B*x + C.
        design = np.column_stack([x*x, x, np.ones_like(x)])
        if np.linalg.matrix_rank(design) < 3:
            return None
        w = weights.copy()
        for _ in range(5):
            coef = np.linalg.lstsq(design * np.sqrt(w[:, None]), y*np.sqrt(w), rcond=None)[0]
            residual = y-design@coef
            robust = max(1.4826*np.median(np.abs(residual-np.median(residual))), .05)
            w = weights / np.maximum(1.0, np.abs(residual)/(1.345*robust))
        # User equation a*u^2+b*u+c+v=0 implies a=-A after normalization.
        return {'kind':'parabolic','coefficients':coef.tolist(), 'origin':mu.tolist(),
                'scale':scale.tolist(), 'samples':len(data), 'range_u':[float(u.min()),float(u.max())],
                'points':xy.tolist()}
