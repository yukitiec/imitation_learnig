"""Closest point on a fitted image-space ball trajectory to the current racket pixel."""
from __future__ import annotations

import numpy as np


def _sampling_bounds(
    lo: float,
    hi: float,
    racket_u: float,
    max_extrapolation_px: float,
    image_width: int | None,
) -> tuple[float, float]:
    """Build horizontal sampling bounds that reach toward the racket without unbounded extrapolation.

    Previously, sampling stopped at `lo - 40` / `hi + 40`, which clipped approaching
    ball trajectories too close to the ball and caused time-to-target to fall below
    `time_min_to_target`. Extending toward `racket_u` (capped by `max_extrapolation_px`)
    lets the intercept lie near the racket while upstream arrival checks still enforce
    forward motion and time bounds.
    """
    base_margin = min(40.0, max(5.0, (hi - lo) * 0.2))
    u_min = lo - base_margin
    u_max = hi + base_margin

    if racket_u < u_min:
        u_min = max(lo - max_extrapolation_px, racket_u - base_margin)
    elif racket_u > u_max:
        u_max = min(hi + max_extrapolation_px, racket_u + base_margin)

    if image_width is not None and image_width > 1:
        u_min = max(0.0, u_min)
        u_max = min(float(image_width - 1), u_max)

    return u_min, u_max


def closest_point(
    model: dict | None,
    racket,
    image_shape: tuple[int, int] | None = None,
    count: int = 240,
    max_extrapolation_px: float = 400.0,
) -> list[float] | None:
    """Return [u, v] on the fitted trajectory curve closest to `racket`, or None."""
    if not model:
        return None

    origin = np.asarray(model["origin"], dtype=float)
    scale = np.asarray(model["scale"], dtype=float)
    r = np.asarray(racket, dtype=float)
    if (
        origin.shape != (2,)
        or scale.shape != (2,)
        or r.shape != (2,)
        or not np.isfinite(origin).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0.0)
        or not np.isfinite(r).all()
    ):
        return None

    lo, hi = map(float, model["range_u"])
    if not np.isfinite([lo, hi]).all() or hi < lo:
        return None

    image_width = int(image_shape[0]) if image_shape else None
    u_min, u_max = _sampling_bounds(lo, hi, float(r[0]), max_extrapolation_px, image_width)
    if u_max <= u_min:
        return None

    if model["kind"] == "parabolic":
        a, b, c = map(float, model["coefficients"])
        us = np.linspace(u_min, u_max, max(32, int(count)))
        x = (us - origin[0]) / scale[0]
        vs = (a * x * x + b * x + c) * scale[1] + origin[1]
        pts = np.column_stack([us, vs])
    else:
        # Sample implicit conic via marching contours to avoid branch ambiguity.
        import cv2

        w, h = image_shape if image_shape else (1280, 1024)
        w, h = int(w), int(h)
        if w < 2 or h < 2 or w * h > 4_000_000:
            return None

        gx, gy = np.meshgrid(np.arange(w), np.arange(h))
        x = (gx - origin[0]) / scale[0]
        y = (gy - origin[1]) / scale[1]
        a, b, c, d, e, f = map(float, model["coefficients"])
        z = a * x * x + b * x * y + c * y * y + d * x + e * y + f
        mask = (z > 0.0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None

        valid_contours = [cnt.reshape(-1, 2) for cnt in contours if len(cnt) > 4]
        if not valid_contours:
            return None
        pts = np.concatenate(valid_contours, axis=0).astype(float)
        pts = pts[(pts[:, 0] >= u_min) & (pts[:, 0] <= u_max)]

    if len(pts) == 0:
        return None

    pts = pts[np.isfinite(pts).all(axis=1)]
    if image_shape:
        w, h = int(image_shape[0]), int(image_shape[1])
        pts = pts[(pts[:, 0] >= 0.0) & (pts[:, 0] < w) & (pts[:, 1] >= 0.0) & (pts[:, 1] < h)]

    if len(pts) == 0:
        return None

    nearest = pts[int(np.argmin(np.sum((pts - r) ** 2, axis=1)))]
    return [float(nearest[0]), float(nearest[1])]