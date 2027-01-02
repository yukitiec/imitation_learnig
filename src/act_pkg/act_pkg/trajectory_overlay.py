"""Modular IBVS-inspired ball-trajectory overlay for training, eval, and runtime.

Reuses the existing detection, Hungarian MOT, search-ROI, and flight-prediction
primitives from ``mpc_pkg.ibvs`` without requiring ROS2 (``rclpy`` / ``cv_bridge``)
or ArUco racket tracking, and without constraining the hitting point via
``adjust_target.py``.

Design goals:
- Reusable across dataset creation, online training, offline evaluation, and
  ROS deployment (single-camera and synchronized stereo processors).
- Uses ``search_roi.csv`` strictly to restrict ball detection (never overlaid).
- Runs detection/MOT/parabolic fitting at native camera resolution by default
  so existing cropped PNG templates, ``search_roi.csv``, and pixel thresholds
  stay valid, then projects boxes and sampled trajectory points to target size.
- Does not require real-time downward motion by default
  (``require_descending=False``); for parabolic fits, requires positive
  curvature (``a > 0`` in ``y = a*x^2 + b*x + c``, image y-axis downward) so
  the ball is projected to descend.
- Timing breakdown covers detection, MOT, trajectory fitting/sampling, resize,
  and drawing so real-time headroom vs. 60 Hz (16.67 ms/frame) can be measured.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Mapping, Sequence
import warnings

import cv2
import numpy as np
import yaml

from mpc_pkg.ibvs.association import BallMOT
from mpc_pkg.ibvs.search_roi import load_roi
from mpc_pkg.ibvs.template_matching import Detection, TemplateMatcher
from mpc_pkg.ibvs.trajectory_prediction import MultiTrackPredictor

CAMERAS: tuple[str, str] = ("cam1", "cam2")
VALID_RENDER_STYLES: tuple[str, ...] = ("points", "polyline", "both")
VALID_DETECTION_MODES: tuple[str, ...] = ("ROI_BASED", "HOLISTIC")
VALID_PREDICTION_MODES: tuple[str, ...] = ("parabolic", "conic")

_DEPRECATED_CONFIG_KEYS: Mapping[str, str] = {
    "draw_roi": "search ROI is used strictly for detection and is never overlaid",
    "roi_color_bgr": "search ROI is used strictly for detection and is never overlaid",
}

_BGRColor = tuple[int, int, int]
_ROI = tuple[int, int, int, int]
_ParabolicParams = tuple[np.ndarray, np.ndarray, tuple[float, float, float]]

_TRACK_PALETTE_BGR: tuple[_BGRColor, ...] = (
    (0, 255, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 200, 255),
    (180, 255, 0),
    (255, 140, 180),
)


def _empty_points() -> np.ndarray:
    return np.empty((0, 2), dtype=np.float64)


def _resolve_path(raw: str | Path, base_dir: Path | None) -> Path:
    path = Path(raw)
    if path.is_absolute() or base_dir is None:
        return path
    return (base_dir / path).resolve()


def _yaml_value(section: Mapping[str, Any], key: str, default: Any) -> Any:
    val = section.get(key)
    return default if val is None else val


def _as_bgr_tuple(value: Any, fallback: _BGRColor) -> _BGRColor:
    if value is None:
        return fallback
    seq = list(value)
    if len(seq) != 3:
        raise ValueError(f"Expected 3-element BGR color, got {value!r}")
    c0, c1, c2 = (int(max(0, min(255, round(float(c))))) for c in seq)
    return (c0, c1, c2)


def _as_int_point(pt: Sequence[float] | np.ndarray) -> tuple[int, int]:
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))


def _scale_color(bgr: _BGRColor, factor: float) -> _BGRColor:
    return (
        int(max(0, min(255, round(bgr[0] * factor)))),
        int(max(0, min(255, round(bgr[1] * factor)))),
        int(max(0, min(255, round(bgr[2] * factor)))),
    )


def _to_color_order(bgr: _BGRColor, color_order: Literal["bgr", "rgb"]) -> _BGRColor:
    return bgr if color_order == "bgr" else (bgr[2], bgr[1], bgr[0])


def _resize_frame(image: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    target_h, target_w = int(size_hw[0]), int(size_hw[1])
    if src_h == target_h and src_w == target_w:
        return image
    interp = cv2.INTER_AREA if (target_w < src_w or target_h < src_h) else cv2.INTER_LINEAR
    return cv2.resize(image, (target_w, target_h), interpolation=interp)


def _validate_origin_scale(model: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    origin = np.asarray(model.get("origin", []), dtype=np.float64)
    scale = np.asarray(model.get("scale", []), dtype=np.float64)
    if (
        origin.shape != (2,)
        or scale.shape != (2,)
        or not np.isfinite(origin).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0.0)
    ):
        return None
    return origin, scale


def _parabolic_params(model: Mapping[str, Any] | None) -> _ParabolicParams | None:
    """Extract validated ``(origin, scale, (a, b, c))`` for a parabolic fit.

    Because ``scale`` components are strictly positive, the sign of ``a`` in
    normalized coordinates equals its sign in pixel coordinates
    (``a_px = a * scale[1] / scale[0]**2``).
    """
    if not model or model.get("kind") != "parabolic":
        return None
    frame = _validate_origin_scale(model)
    coeffs = model.get("coefficients")
    if frame is None or coeffs is None or len(coeffs) != 3:
        return None
    a, b, c = map(float, coeffs)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return None
    return frame[0], frame[1], (a, b, c)


@dataclass
class IBVSOverlayConfig:
    """Configuration shared across overlay testing, dataset build, eval, and deploy."""

    # Source configs and paths (search ROI is used strictly for detection)
    ibvs_config_path: str | None = None
    template_root: str = "/workspace/src/mpc_pkg/ibvs/template"
    search_roi_file: str = "/workspace/src/mpc_pkg/config/search_roi.csv"
    allow_full_frame: bool = False

    # Template matching (mirrors ibvs_blend.yaml -> template_matching)
    use_cropped: bool = True
    theta_zncc: float = 0.72
    mode_detection: str = "HOLISTIC"
    scale_search: float = 3.0
    greedy: bool = True
    verify_interval: int = 15
    max_candidates: int = 10
    nms_iou: float = 0.35

    # Multi-object tracking (mirrors ibvs_blend.yaml -> mot)
    mot_enabled: bool = True
    mot_max_distance_px: float = 100.0
    mot_max_misses: int = 6
    mot_min_hits: int = 2
    mot_frame_past: int = 5
    mot_pixel_static_px: float = 10.0
    mot_max_tracks: int = 7

    # Trajectory prediction (mirrors ibvs_blend.yaml -> adaptive_target)
    trajectory_prediction: str = "parabolic"
    num_parabolic: int = 4
    min_fit_samples: int = 4
    max_fit_rmse_px: float = 50.0
    max_tracking_age_sec: float = 0.15
    max_missing_frames: int = 5
    require_positive_curvature: bool = True
    require_descending: bool = False
    min_downward_velocity_px_s: float = 0.0

    # Unrestricted trajectory sampling (no adjust_target / hitting-point limit)
    curve_samples: int = 150
    num_overlay_points: int = 24
    point_spacing_px: float | None = None
    max_extrapolation_px: float = 400.0
    forward_only: bool = True
    include_tail_px: float = 0.0
    min_motion_u_px_s: float = 15.0
    only_best_track: bool = False

    # Processing & rendering
    detect_on_native: bool = True
    draw_detections: bool = False
    draw_labels: bool = False
    render_style: str = "points"
    point_radius_px: int = 3
    line_thickness_px: int = 2
    trajectory_color_bgr: _BGRColor = (0, 255, 255)
    detection_color_bgr: _BGRColor = (0, 255, 0)
    unconfirmed_color_bgr: _BGRColor = (0, 165, 255)
    fade_future_points: bool = False
    color_by_track: bool = False
    inplace_overlay: bool = False

    def validate(self) -> None:
        if not (-1.0 <= self.theta_zncc <= 1.0):
            raise ValueError(f"theta_zncc must be in [-1, 1], got {self.theta_zncc}")
        if self.mode_detection.upper() not in VALID_DETECTION_MODES:
            raise ValueError(f"Invalid mode_detection: {self.mode_detection}")
        if self.trajectory_prediction not in VALID_PREDICTION_MODES:
            raise ValueError(
                f"trajectory_prediction must be one of {VALID_PREDICTION_MODES}, "
                f"got {self.trajectory_prediction}"
            )
        if self.render_style not in VALID_RENDER_STYLES:
            raise ValueError(
                f"render_style must be one of {VALID_RENDER_STYLES}, "
                f"got {self.render_style}"
            )
        if self.num_parabolic < 4 or self.min_fit_samples < 4:
            raise ValueError("num_parabolic and min_fit_samples must be >= 4")
        if (
            not math.isfinite(self.max_fit_rmse_px)
            or self.max_fit_rmse_px <= 0.0
            or not math.isfinite(self.max_tracking_age_sec)
            or self.max_tracking_age_sec <= 0.0
        ):
            raise ValueError("max_fit_rmse_px and max_tracking_age_sec must be finite and > 0")
        if self.max_missing_frames < 0:
            raise ValueError(f"max_missing_frames must be >= 0, got {self.max_missing_frames}")
        if (
            not math.isfinite(self.min_downward_velocity_px_s)
            or self.min_downward_velocity_px_s < 0.0
        ):
            raise ValueError(
                f"min_downward_velocity_px_s must be finite and >= 0, "
                f"got {self.min_downward_velocity_px_s}"
            )
        if self.max_candidates < 1 or not (0.0 < self.nms_iou <= 1.0):
            raise ValueError("max_candidates must be >= 1 and nms_iou in (0, 1]")
        if self.curve_samples < 2 or self.num_overlay_points < 0:
            raise ValueError("curve_samples must be >= 2 and num_overlay_points >= 0")
        if self.point_spacing_px is not None and (
            not math.isfinite(self.point_spacing_px) or self.point_spacing_px <= 0.0
        ):
            raise ValueError("point_spacing_px must be finite and positive when provided")
        if (
            not math.isfinite(self.max_extrapolation_px)
            or self.max_extrapolation_px <= 0.0
            or not math.isfinite(self.include_tail_px)
            or self.include_tail_px < 0.0
        ):
            raise ValueError(
                "max_extrapolation_px must be finite and > 0, and include_tail_px finite and >= 0"
            )
        if not math.isfinite(self.min_motion_u_px_s) or self.min_motion_u_px_s < 0.0:
            raise ValueError(
                f"min_motion_u_px_s must be finite and >= 0, got {self.min_motion_u_px_s}"
            )
        if self.point_radius_px < 1 or self.line_thickness_px < 1:
            raise ValueError("point_radius_px and line_thickness_px must be >= 1")
        if (
            not math.isfinite(self.mot_max_distance_px)
            or self.mot_max_distance_px <= 0.0
            or self.mot_max_tracks < 1
            or self.mot_max_misses < 0
            or self.mot_min_hits < 1
        ):
            raise ValueError("Invalid MOT track limits")

    def apply_ibvs_yaml(
        self, ibvs_cfg: Mapping[str, Any], base_dir: Path | None
    ) -> "IBVSOverlayConfig":
        """Merge runtime defaults from ``mpc_pkg/config/ibvs_blend.yaml``."""
        tm = ibvs_cfg.get("template_matching") or {}
        mot = ibvs_cfg.get("mot") or {}
        at = ibvs_cfg.get("adaptive_target") or {}
        dash = ibvs_cfg.get("blend_dashboard") or {}

        updated = replace(
            self,
            template_root=str(
                _resolve_path(_yaml_value(tm, "template_root", self.template_root), base_dir)
            ),
            search_roi_file=str(
                _resolve_path(_yaml_value(tm, "search_roi_file", self.search_roi_file), base_dir)
            ),
            use_cropped=bool(_yaml_value(tm, "use_cropped", self.use_cropped)),
            theta_zncc=float(_yaml_value(tm, "theta_zncc", self.theta_zncc)),
            mode_detection=str(_yaml_value(tm, "mode_detection", self.mode_detection)).upper(),
            scale_search=float(_yaml_value(tm, "scale_search", self.scale_search)),
            greedy=bool(_yaml_value(tm, "greedy", self.greedy)),
            verify_interval=int(_yaml_value(tm, "verify_interval", self.verify_interval)),
            mot_enabled=bool(_yaml_value(mot, "enabled", self.mot_enabled)),
            mot_max_distance_px=float(
                _yaml_value(mot, "max_distance_px", self.mot_max_distance_px)
            ),
            mot_max_misses=int(_yaml_value(mot, "max_misses", self.mot_max_misses)),
            mot_min_hits=int(_yaml_value(mot, "min_hits", self.mot_min_hits)),
            mot_frame_past=int(_yaml_value(mot, "frame_past_mot", self.mot_frame_past)),
            mot_pixel_static_px=float(
                _yaml_value(mot, "pixel_static_mot", self.mot_pixel_static_px)
            ),
            mot_max_tracks=int(_yaml_value(at, "max_tracks", self.mot_max_tracks)),
            trajectory_prediction=str(
                _yaml_value(at, "trajectory_prediction", self.trajectory_prediction)
            ).lower(),
            num_parabolic=int(_yaml_value(at, "num_parabolic", self.num_parabolic)),
            min_fit_samples=int(_yaml_value(at, "min_fit_samples", self.min_fit_samples)),
            max_fit_rmse_px=float(_yaml_value(at, "max_fit_rmse_px", self.max_fit_rmse_px)),
            max_tracking_age_sec=float(
                _yaml_value(at, "max_tracking_age_sec", self.max_tracking_age_sec)
            ),
            max_missing_frames=int(_yaml_value(at, "max_missing_frames", self.max_missing_frames)),
            require_positive_curvature=bool(
                _yaml_value(at, "require_positive_curvature", self.require_positive_curvature)
            ),
            require_descending=bool(
                _yaml_value(at, "require_descending", self.require_descending)
            ),
            min_downward_velocity_px_s=float(
                _yaml_value(at, "min_downward_velocity_px_s", self.min_downward_velocity_px_s)
            ),
            curve_samples=int(_yaml_value(dash, "curve_samples", self.curve_samples)),
            max_extrapolation_px=float(
                _yaml_value(dash, "max_extrapolation_px", self.max_extrapolation_px)
            ),
        )
        updated.validate()
        return updated

    def apply_overrides(
        self, mapping: Mapping[str, Any], base_dir: Path | None = None
    ) -> "IBVSOverlayConfig":
        """Apply overrides from a flat ``image_processing.ibvs`` mapping.

        Removed ROI-overlay keys (``draw_roi``, ``roi_color_bgr``) are ignored
        with a warning so existing ``dataset.yaml`` files continue to load.
        """
        if not mapping:
            return self

        kwargs: dict[str, Any] = {}
        path_keys = {"ibvs_config_path", "template_root", "search_roi_file"}
        color_keys: dict[str, _BGRColor] = {
            "trajectory_color_bgr": self.trajectory_color_bgr,
            "detection_color_bgr": self.detection_color_bgr,
            "unconfirmed_color_bgr": self.unconfirmed_color_bgr,
        }

        if mapping.get("ibvs_config") is not None:
            kwargs["ibvs_config_path"] = str(_resolve_path(mapping["ibvs_config"], base_dir))

        valid_fields = set(self.__dataclass_fields__)
        deprecated_keys: list[str] = []

        for key, value in mapping.items():
            if key == "ibvs_config":
                continue
            if key in _DEPRECATED_CONFIG_KEYS:
                deprecated_keys.append(key)
                continue
            if value is None:
                continue
            if key not in valid_fields:
                raise ValueError(f"Unknown IBVS overlay config key: {key}")
            if key in path_keys:
                kwargs[key] = str(_resolve_path(value, base_dir))
            elif key in color_keys:
                kwargs[key] = _as_bgr_tuple(value, color_keys[key])
            elif key == "mode_detection":
                kwargs[key] = str(value).upper()
            elif key in ("trajectory_prediction", "render_style"):
                kwargs[key] = str(value).lower()
            else:
                kwargs[key] = value

        if deprecated_keys:
            details = ", ".join(
                f"{k!r} ({_DEPRECATED_CONFIG_KEYS[k]})" for k in sorted(deprecated_keys)
            )
            warnings.warn(
                f"Ignoring deprecated IBVS overlay config key(s): {details}. "
                "Remove them from dataset.yaml to silence this warning.",
                UserWarning,
                stacklevel=2,
            )

        updated = replace(self, **kwargs)
        updated.validate()
        return updated

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any] | None = None,
        *,
        ibvs_config_path: str | Path | None = None,
        base_dir: Path | None = None,
    ) -> "IBVSOverlayConfig":
        """Construct config by layering ``ibvs_blend.yaml`` under ``image_processing.ibvs``.

        Precedence (lowest -> highest):
          1. Dataclass defaults
          2. ``ibvs_config_path`` (explicit arg or ``mapping["ibvs_config"]``)
          3. ``mapping`` overrides
        """
        cfg = cls()
        mapping = dict(mapping or {})
        explicit_ibvs = ibvs_config_path is not None

        resolved_ibvs = ibvs_config_path
        if resolved_ibvs is None and mapping.get("ibvs_config"):
            resolved_ibvs = _resolve_path(mapping["ibvs_config"], base_dir)
        elif resolved_ibvs is None and mapping.get("ibvs_config_path"):
            resolved_ibvs = _resolve_path(mapping["ibvs_config_path"], base_dir)

        if resolved_ibvs is not None:
            ibvs_path = Path(resolved_ibvs).resolve()
            if not ibvs_path.is_file():
                raise FileNotFoundError(f"IBVS config not found: {ibvs_path}")
            with ibvs_path.open(encoding="utf-8") as stream:
                ibvs_yaml = yaml.safe_load(stream) or {}
            cfg = cfg.apply_ibvs_yaml(ibvs_yaml, ibvs_path.parent)
            cfg = replace(cfg, ibvs_config_path=str(ibvs_path))
            if explicit_ibvs:
                mapping.pop("ibvs_config", None)
                mapping.pop("ibvs_config_path", None)

        return cfg.apply_overrides(mapping, base_dir=base_dir)

    @classmethod
    def from_ibvs_yaml(cls, ibvs_config_path: str | Path) -> "IBVSOverlayConfig":
        return cls.from_mapping({}, ibvs_config_path=ibvs_config_path)


@dataclass
class _TrackPrediction:
    """Internal per-track fit diagnostics and sampled trajectory in source pixels."""

    fit_kind: str | None = None
    fit_rmse_px: float | None = None
    fit_curvature_a: float | None = None
    velocity_px_s: tuple[float, float] | None = None
    trajectory_src: np.ndarray = field(default_factory=_empty_points)
    rejection_reason: str | None = None


@dataclass
class TrackOverlay:
    """Per-track detection, fit diagnostics, and sampled trajectory coordinates."""

    track_id: int
    bbox_src: tuple[float, float, float, float]
    center_src: tuple[float, float]
    bbox_out: tuple[float, float, float, float]
    center_out: tuple[float, float]
    score: float
    hits: int
    confirmed: bool
    fit_kind: str | None = None
    fit_rmse_px: float | None = None
    fit_curvature_a: float | None = None
    velocity_px_s: tuple[float, float] | None = None
    trajectory_src: np.ndarray = field(default_factory=_empty_points)
    trajectory_out: np.ndarray = field(default_factory=_empty_points)
    rejection_reason: str | None = None


@dataclass
class StageTiming:
    """Per-camera millisecond timing breakdown for one frame."""

    detect_ms: float = 0.0
    mot_ms: float = 0.0
    predict_ms: float = 0.0
    resize_ms: float = 0.0
    draw_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class TrajectoryOverlayResult:
    """Complete per-camera tracking and overlay output for one frame.

    ``roi_src`` records the detection search ROI metadata only and is never drawn.
    """

    camera: str
    stamp_ns: int
    src_size_hw: tuple[int, int]
    out_size_hw: tuple[int, int]
    roi_src: _ROI
    tracks: list[TrackOverlay]
    primary_track_id: int | None
    timing: StageTiming

    @property
    def num_valid_trajectories(self) -> int:
        return sum(1 for t in self.tracks if len(t.trajectory_out) > 0)

    @property
    def num_drawn_points(self) -> int:
        return sum(len(t.trajectory_out) for t in self.tracks)


def compute_parabolic_rmse(model: Mapping[str, Any] | None) -> float | None:
    """Return vertical parabolic fit RMSE in pixels, or None if unavailable.

    Matches ``AdaptiveTargetNode._compute_parabolic_rmse`` in ``adaptive_target_node.py``.
    """
    params = _parabolic_params(model)
    if params is None or model is None:
        return None
    points = np.asarray(model.get("points", []), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        return None
    origin, scale, (a, b, c) = params
    x = (points[:, 0] - origin[0]) / scale[0]
    predicted_y = (a * x * x + b * x + c) * scale[1] + origin[1]
    rmse = float(np.sqrt(np.mean((predicted_y - points[:, 1]) ** 2)))
    return rmse if math.isfinite(rmse) else None


def estimate_velocity_px_s(history: Sequence[tuple[int, np.ndarray]]) -> tuple[float, float] | None:
    """Estimate image-space velocity (vx, vy) [px/s] from recent track history."""
    if len(history) < 2:
        return None
    times = np.asarray([item[0] for item in history], dtype=np.float64)
    positions = np.stack([np.asarray(item[1], dtype=np.float64) for item in history])
    seconds = (times - times[-1]) * 1e-9
    if np.ptp(seconds) < 1e-4:
        return None
    design = np.column_stack([seconds, np.ones(len(seconds), dtype=np.float64)])
    velocity = np.linalg.lstsq(design, positions, rcond=None)[0][0]
    if not bool(np.isfinite(velocity).all()):
        return None
    return (float(velocity[0]), float(velocity[1]))


def resample_arc_length(
    points: np.ndarray,
    num_points: int,
    point_spacing_px: float | None = None,
) -> np.ndarray:
    """Resample an ordered 2D curve evenly by arc length."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        return pts
    deltas = np.diff(pts, axis=0)
    seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cum_len = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    total_len = float(cum_len[-1])
    if total_len < 1e-6:
        return pts[:1]

    if point_spacing_px is not None and point_spacing_px > 0.0:
        n_space = max(2, int(math.floor(total_len / point_spacing_px)) + 1)
        count = min(n_space, num_points) if num_points > 0 else n_space
        max_dist = min(total_len, (count - 1) * point_spacing_px)
        targets = np.linspace(0.0, max_dist, count)
    elif num_points <= 0:
        return pts
    elif num_points == 1:
        return pts[:1]
    else:
        targets = np.linspace(0.0, total_len, num_points)

    u_new = np.interp(targets, cum_len, pts[:, 0])
    v_new = np.interp(targets, cum_len, pts[:, 1])
    return np.column_stack([u_new, v_new])


def _clip_ordered_in_bounds(
    points: np.ndarray, width: int, height: int, *, stop_on_exit: bool
) -> np.ndarray:
    if len(points) == 0:
        return _empty_points()
    finite = np.isfinite(points).all(axis=1)
    in_bounds = (
        finite
        & (points[:, 0] >= 0.0)
        & (points[:, 0] < float(width))
        & (points[:, 1] >= 0.0)
        & (points[:, 1] < float(height))
    )
    if not stop_on_exit:
        return points[in_bounds]

    indices = np.flatnonzero(in_bounds)
    if len(indices) == 0:
        return _empty_points()
    first_in = int(indices[0])
    tail_out = np.flatnonzero(~in_bounds[first_in:])
    end = first_in + int(tail_out[0]) if len(tail_out) > 0 else len(points)
    return points[first_in:end]


def _directional_u_bounds(
    u_curr: float,
    direction: float,
    w_max: float,
    include_tail_px: float,
    max_extrapolation_px: float,
) -> tuple[float, float]:
    if direction > 0.0:
        return (
            max(0.0, u_curr - include_tail_px),
            min(w_max, u_curr + max_extrapolation_px),
        )
    return (
        min(w_max, u_curr + include_tail_px),
        max(0.0, u_curr - max_extrapolation_px),
    )


def _parabolic_u_range(
    origin: np.ndarray,
    scale: np.ndarray,
    coeffs: tuple[float, float, float],
    lo: float,
    hi: float,
    u_curr: float,
    vx: float,
    vy: float,
    w_max: float,
    *,
    max_extrapolation_px: float,
    forward_only: bool,
    include_tail_px: float,
    min_motion_u_px_s: float,
) -> tuple[float, float]:
    """Choose ordered horizontal sampling bounds ``(u_start, u_end)``.

    For nearly vertical motion (``abs(vx) < min_motion_u_px_s``) in forward-only
    mode, infers the forward horizontal march direction from ``dv/du * vy`` so
    ascending arcs continue over the apex into the projected descent without
    interleaving both arms of the parabola.
    """
    if abs(vx) >= min_motion_u_px_s and vx != 0.0:
        direction = 1.0 if vx > 0.0 else -1.0
        if forward_only:
            return _directional_u_bounds(
                u_curr, direction, w_max, include_tail_px, max_extrapolation_px
            )
        base_margin = min(40.0, max(5.0, (hi - lo) * 0.2))
        if direction > 0.0:
            return max(0.0, lo - base_margin), min(w_max, hi + max_extrapolation_px)
        return min(w_max, hi + base_margin), max(0.0, lo - max_extrapolation_px)

    if forward_only and abs(vy) > 1.0:
        a, b, _ = coeffs
        x_curr = (u_curr - origin[0]) / scale[0]
        dv_du = (2.0 * a * x_curr + b) * (scale[1] / scale[0])
        if math.isfinite(dv_du) and abs(dv_du) > 1e-2:
            direction = 1.0 if (dv_du * vy > 0.0) else -1.0
            return _directional_u_bounds(
                u_curr, direction, w_max, include_tail_px, max_extrapolation_px
            )

    pad = (
        min(40.0, max_extrapolation_px * 0.1)
        if forward_only
        else min(max_extrapolation_px * 0.25, 80.0)
    )
    return max(0.0, lo - pad), min(w_max, hi + pad)


def _sample_parabolic_curve(
    origin: np.ndarray,
    scale: np.ndarray,
    coeffs: tuple[float, float, float],
    lo: float,
    hi: float,
    u_curr: float,
    vx: float,
    vy: float,
    width: int,
    height: int,
    *,
    n_dense: int,
    max_extrapolation_px: float,
    forward_only: bool,
    include_tail_px: float,
    min_motion_u_px_s: float,
) -> np.ndarray:
    u_start, u_end = _parabolic_u_range(
        origin,
        scale,
        coeffs,
        lo,
        hi,
        u_curr,
        vx,
        vy,
        float(width - 1),
        max_extrapolation_px=max_extrapolation_px,
        forward_only=forward_only,
        include_tail_px=include_tail_px,
        min_motion_u_px_s=min_motion_u_px_s,
    )
    if abs(u_end - u_start) < 1e-6:
        return _empty_points()

    a, b, c = coeffs
    us = np.linspace(u_start, u_end, n_dense)
    x = (us - origin[0]) / scale[0]
    vs = (a * x * x + b * x + c) * scale[1] + origin[1]
    dense = np.column_stack([us, vs])
    return _clip_ordered_in_bounds(dense, width, height, stop_on_exit=forward_only)


def _sample_conic_curve(
    model: Mapping[str, Any],
    origin: np.ndarray,
    scale: np.ndarray,
    lo: float,
    hi: float,
    width: int,
    height: int,
    *,
    max_extrapolation_px: float,
    should_sort_u: bool,
) -> np.ndarray:
    """Implicit conic contour fallback (same marching-contour approach as adjust_target.py)."""
    if width * height > 4_000_000:
        return _empty_points()
    raw_coeffs = model.get("coefficients")
    if raw_coeffs is None or len(raw_coeffs) != 6:
        return _empty_points()
    coeffs = tuple(map(float, raw_coeffs))
    if not all(math.isfinite(val) for val in coeffs):
        return _empty_points()

    gx, gy = np.meshgrid(np.arange(width), np.arange(height))
    x = (gx - origin[0]) / scale[0]
    y = (gy - origin[1]) / scale[1]
    a, b, c, d, e, f = coeffs
    z = a * x * x + b * x * y + c * y * y + d * x + e * y + f
    mask = (z > 0.0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    valid_contours = [cnt.reshape(-1, 2) for cnt in contours if len(cnt) > 4]
    if not valid_contours:
        return _empty_points()
    dense = np.concatenate(valid_contours, axis=0).astype(np.float64)
    u_min = max(0.0, lo - max_extrapolation_px)
    u_max = min(float(width - 1), hi + max_extrapolation_px)
    dense = dense[(dense[:, 0] >= u_min) & (dense[:, 0] <= u_max)]
    dense = _clip_ordered_in_bounds(dense, width, height, stop_on_exit=False)
    if len(dense) > 1 and should_sort_u:
        dense = dense[np.argsort(dense[:, 0])]
    return dense


def sample_trajectory_points(
    model: Mapping[str, Any] | None,
    image_size_hw: tuple[int, int],
    *,
    current_pos: Sequence[float] | np.ndarray | None = None,
    velocity_px_s: tuple[float, float] | None = None,
    curve_samples: int = 150,
    num_overlay_points: int = 24,
    point_spacing_px: float | None = None,
    max_extrapolation_px: float = 400.0,
    forward_only: bool = True,
    include_tail_px: float = 0.0,
    min_motion_u_px_s: float = 15.0,
) -> np.ndarray:
    """Sample a fitted image-space flight curve without hitting-point constraints.

    Returns an ordered ``(N, 2)`` float64 array of ``[u, v]`` pixel coordinates
    in the source camera frame (``pts[0]`` nearest the current ball position when
    ``forward_only=True``).
    """
    if not model:
        return _empty_points()

    height, width = int(image_size_hw[0]), int(image_size_hw[1])
    if width < 2 or height < 2:
        return _empty_points()

    raw_range_u = model.get("range_u")
    if raw_range_u is None or len(raw_range_u) != 2:
        return _empty_points()
    lo, hi = map(float, raw_range_u)
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        return _empty_points()

    kind = model.get("kind", "parabolic")
    if kind == "parabolic":
        params = _parabolic_params(model)
        if params is None:
            return _empty_points()
        origin, scale, coeffs = params
    else:
        frame = _validate_origin_scale(model)
        if frame is None:
            return _empty_points()
        origin, scale = frame
        coeffs = None

    pts_hist = np.asarray(model.get("points", []), dtype=np.float64)
    has_hist = pts_hist.ndim == 2 and pts_hist.shape[1] == 2 and len(pts_hist) > 0

    if current_pos is not None:
        u_curr = float(current_pos[0])
    elif has_hist:
        u_curr = float(pts_hist[-1, 0])
    else:
        u_curr = hi

    if velocity_px_s is not None:
        vx, vy = velocity_px_s
    elif has_hist and len(pts_hist) >= 2:
        vx = float(pts_hist[-1, 0] - pts_hist[0, 0]) * 10.0
        vy = float(pts_hist[-1, 1] - pts_hist[0, 1]) * 10.0
    else:
        vx, vy = 0.0, 0.0

    if coeffs is not None:
        dense = _sample_parabolic_curve(
            origin,
            scale,
            coeffs,
            lo,
            hi,
            u_curr,
            vx,
            vy,
            width,
            height,
            n_dense=max(16, int(curve_samples)),
            max_extrapolation_px=max_extrapolation_px,
            forward_only=forward_only,
            include_tail_px=include_tail_px,
            min_motion_u_px_s=min_motion_u_px_s,
        )
    else:
        dense = _sample_conic_curve(
            model,
            origin,
            scale,
            lo,
            hi,
            width,
            height,
            max_extrapolation_px=max_extrapolation_px,
            should_sort_u=bool(num_overlay_points > 0 or point_spacing_px),
        )

    if len(dense) == 0:
        return _empty_points()
    return resample_arc_length(dense, num_overlay_points, point_spacing_px=point_spacing_px)


def _draw_track_trajectory(
    canvas: np.ndarray,
    track: TrackOverlay,
    cfg: IBVSOverlayConfig,
    *,
    color_order: Literal["bgr", "rgb"],
) -> None:
    pts = track.trajectory_out
    if len(pts) == 0:
        return
    base_bgr = (
        _TRACK_PALETTE_BGR[track.track_id % len(_TRACK_PALETTE_BGR)]
        if cfg.color_by_track
        else cfg.trajectory_color_bgr
    )
    if cfg.render_style in ("polyline", "both") and len(pts) >= 2:
        poly = np.round(pts).astype(np.int32).reshape((-1, 1, 2))
        line_bgr = _scale_color(base_bgr, 0.85 if cfg.render_style == "both" else 1.0)
        cv2.polylines(
            canvas,
            [poly],
            isClosed=False,
            color=_to_color_order(line_bgr, color_order),
            thickness=cfg.line_thickness_px,
            lineType=cv2.LINE_AA,
        )
    if cfg.render_style in ("points", "both"):
        n_pts = len(pts)
        for idx, pt in enumerate(pts):
            if cfg.fade_future_points and n_pts > 1:
                t = idx / float(n_pts - 1)
                col = _to_color_order(_scale_color(base_bgr, 1.0 - 0.55 * t), color_order)
                radius = max(1, int(round(cfg.point_radius_px * (1.0 - 0.35 * t))))
            else:
                col = _to_color_order(base_bgr, color_order)
                radius = cfg.point_radius_px
            cv2.circle(canvas, _as_int_point(pt), radius, col, -1, cv2.LINE_AA)


def _draw_track_detection(
    canvas: np.ndarray,
    track: TrackOverlay,
    out_h: int,
    cfg: IBVSOverlayConfig,
    *,
    show_labels: bool,
    color_order: Literal["bgr", "rgb"],
) -> None:
    x, y, w, h = track.bbox_out
    p0 = (int(round(x)), int(round(y)))
    p1 = (int(round(x + w)), int(round(y + h)))
    color_bgr = cfg.detection_color_bgr if track.confirmed else cfg.unconfirmed_color_bgr
    color = _to_color_order(color_bgr, color_order)
    thickness = max(1, cfg.line_thickness_px if track.confirmed else 1)

    cv2.rectangle(canvas, p0, p1, color, thickness, cv2.LINE_AA)
    cv2.circle(
        canvas,
        _as_int_point(track.center_out),
        max(2, cfg.point_radius_px - 1),
        color,
        -1,
        cv2.LINE_AA,
    )
    if not show_labels:
        return

    label = f"T{track.track_id} {track.score:.2f}"
    if track.fit_rmse_px is not None:
        label += f" r={track.fit_rmse_px:.1f}"
    elif not track.confirmed:
        label += f" h={track.hits}"
    if track.rejection_reason:
        label += f" [{track.rejection_reason}]"

    text_y = p0[1] - 6 if p0[1] >= 18 else min(out_h - 4, p1[1] + 14)
    cv2.putText(
        canvas,
        label,
        (max(0, p0[0]), text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        color,
        1,
        cv2.LINE_AA,
    )


def draw_trajectory_overlay(
    image: np.ndarray,
    result: TrajectoryOverlayResult,
    cfg: IBVSOverlayConfig,
    *,
    draw_detections: bool | None = None,
    draw_labels: bool | None = None,
    color_order: Literal["bgr", "rgb"] = "bgr",
) -> np.ndarray:
    """Render sampled predicted trajectory (and optional detection boxes) onto ``image``.

    ``image`` must already be at ``result.out_size_hw`` (H, W).
    Search ROI is used strictly for detection and is never drawn.
    """
    if color_order not in ("bgr", "rgb"):
        raise ValueError("color_order must be 'bgr' or 'rgb'")
    show_det = cfg.draw_detections if draw_detections is None else bool(draw_detections)
    show_lbl = cfg.draw_labels if draw_labels is None else bool(draw_labels)

    out = image if cfg.inplace_overlay else image.copy()
    out_h, out_w = result.out_size_hw
    if out_h <= 0 or out_w <= 0:
        return out

    # Draw trajectories first so optional detection boxes remain crisp on top.
    for track in result.tracks:
        _draw_track_trajectory(out, track, cfg, color_order=color_order)

    if show_det:
        for track in result.tracks:
            _draw_track_detection(
                out, track, out_h, cfg, show_labels=show_lbl, color_order=color_order
            )

    return out


class CameraTrajectoryOverlayProcessor:
    """Stateful per-camera ball detector, Hungarian MOT, predictor, and overlay renderer."""

    def __init__(self, cfg: IBVSOverlayConfig, camera: str):
        cfg.validate()
        self.cfg = cfg
        self.camera = str(camera)

        self.roi_path = Path(cfg.search_roi_file)
        self.roi: _ROI | None = load_roi(self.roi_path, self.camera)
        self._warned_full_frame = False
        self._last_stamp_ns: int | None = None

        # Match mpc_pkg/ibvs/runtime_core.py: TemplateMatcher.__init__ does NOT accept
        # search_roi or frame_lost; assign search_roi after construction instead.
        self.matcher = TemplateMatcher(
            cfg.template_root,
            threshold=cfg.theta_zncc,
            mode_detection=cfg.mode_detection,
            scale_search=cfg.scale_search,
            use_cropped=cfg.use_cropped,
            greedy=cfg.greedy,
            verify_interval=cfg.verify_interval,
            objects=("ball",),
        )
        self.matcher.search_roi = self.roi
        if cfg.mot_enabled and not callable(getattr(self.matcher, "detect_candidates", None)):
            raise RuntimeError("MOT requires TemplateMatcher.detect_candidates")

        self.mot = (
            BallMOT(
                max_distance=cfg.mot_max_distance_px,
                max_misses=cfg.mot_max_misses,
                min_hits=cfg.mot_min_hits,
                frame_past_mot=cfg.mot_frame_past,
                pixel_static_mot=cfg.mot_pixel_static_px,
                max_tracks=cfg.mot_max_tracks,
            )
            if cfg.mot_enabled
            else None
        )
        self.predictor = MultiTrackPredictor(
            mode=cfg.trajectory_prediction,
            window=cfg.num_parabolic,
            max_tracks=cfg.mot_max_tracks,
            max_missing_frames=cfg.max_missing_frames,
            max_gap_sec=cfg.max_tracking_age_sec,
        )
        self.primary_track_id: int | None = None

    def reset(self) -> None:
        """Reset temporal tracker/predictor state at episode boundaries."""
        self.matcher.reset()
        if self.mot is not None:
            self.mot.reset()
        self.predictor.clear()
        self.primary_track_id = None
        self._last_stamp_ns = None

    def set_roi(self, roi: _ROI) -> None:
        """Override detection search ROI ``(top, left, width, height)`` and reset tracking."""
        top, left, rw, rh = map(int, roi)
        if min(top, left) < 0 or min(rw, rh) <= 0:
            raise ValueError(f"{self.camera}: invalid ROI {roi}")
        self.roi = (top, left, rw, rh)
        self.matcher.search_roi = self.roi
        self.reset()

    def _active_roi(self, frame_h: int, frame_w: int) -> _ROI:
        if self.roi is not None:
            top, left, rw, rh = self.roi
            x0, y0 = max(0, left), max(0, top)
            x1, y1 = min(frame_w, left + rw), min(frame_h, top + rh)
            if x1 <= x0 or y1 <= y0:
                raise ValueError(
                    f"{self.camera}: ROI {self.roi} is outside frame {(frame_h, frame_w)}"
                )
            return (y0, x0, x1 - x0, y1 - y0)

        if not self.cfg.allow_full_frame:
            raise RuntimeError(
                f"{self.camera}: no saved search ROI found in {self.roi_path}. "
                "Provide search_roi.csv or enable allow_full_frame (--allow-full-frame)."
            )
        if not self._warned_full_frame:
            warnings.warn(
                f"{self.camera}: no ROI in {self.roi_path}; falling back to full frame "
                f"({frame_w}x{frame_h}) because allow_full_frame=True.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_full_frame = True
        return (0, 0, frame_w, frame_h)

    def _detect_single(self, frame_bgr: np.ndarray, roi: _ROI) -> Detection:
        top, left, rw, rh = roi
        crop = frame_bgr[top : top + rh, left : left + rw]
        det = self.matcher.detect(crop, "ball")
        if not det.found:
            return det
        return Detection(
            det.object_id,
            True,
            det.score,
            det.x + left,
            det.y + top,
            det.width,
            det.height,
            det.template,
            det.search_mode,
        )

    def _detect_and_track(
        self, frame_bgr: np.ndarray, roi: _ROI
    ) -> tuple[list[dict[str, Any]], float, float]:
        self.matcher.search_roi = roi
        t0 = perf_counter()

        if self.cfg.mot_enabled and self.mot is not None:
            candidates = self.matcher.detect_candidates(
                frame_bgr,
                "ball",
                max_candidates=self.cfg.max_candidates,
                nms_iou=self.cfg.nms_iou,
            )
            t1 = perf_counter()
            tracks = self.mot.update(
                [
                    {
                        "bbox": [d.x, d.y, d.width, d.height],
                        "score": d.score,
                        "template": d.template,
                    }
                    for d in candidates
                    if d.found and np.isfinite(d.score)
                ]
            )
            confirmed = [tr for tr in tracks if tr.get("confirmed", False)]
            selected = next(
                (tr for tr in confirmed if tr["track_id"] == self.primary_track_id),
                None,
            )
            if selected is None and confirmed:
                selected = max(confirmed, key=lambda tr: (tr["hits"], tr["score"]))
            self.primary_track_id = int(selected["track_id"]) if selected else None
            t2 = perf_counter()
        else:
            det = self._detect_single(frame_bgr, roi)
            t1 = perf_counter()
            tracks = []
            if det.found and np.isfinite(det.score):
                tracks.append(
                    {
                        "track_id": 0,
                        "bbox": [float(det.x), float(det.y), float(det.width), float(det.height)],
                        "x": float(det.x + det.width / 2.0),
                        "y": float(det.y + det.height / 2.0),
                        "score": float(det.score),
                        "hits": 1,
                        "misses": 0,
                        "confirmed": True,
                    }
                )
                self.primary_track_id = 0
            else:
                self.primary_track_id = None
            t2 = perf_counter()

        return tracks, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def _safe_fit_track(
        self, tid: int
    ) -> tuple[Mapping[str, Any] | None, Sequence[tuple[int, np.ndarray]] | None]:
        """Guard predictor/history lookups against track IDs evicted during update()."""
        predictors = getattr(self.predictor, "predictors", None)
        if predictors is not None and tid not in predictors:
            return None, None

        histories = getattr(self.predictor, "history", None)
        history = histories.get(tid) if isinstance(histories, Mapping) else None
        if not history:
            return None, None

        try:
            model = self.predictor.fit(tid)
        except KeyError:
            return None, None
        return model, history

    def _evaluate_fit_rejection(
        self,
        model: Mapping[str, Any] | None,
        rmse: float | None,
        velocity: tuple[float, float] | None,
        coeff_a: float | None,
    ) -> str | None:
        if model is None or model.get("samples", 0) < self.cfg.min_fit_samples:
            return "few_pts"
        is_parabolic = model.get("kind") == "parabolic"
        if is_parabolic and (coeff_a is None or rmse is None):
            return "bad_fit"
        if rmse is not None and rmse > self.cfg.max_fit_rmse_px:
            return f"rmse>{self.cfg.max_fit_rmse_px:.0f}"
        if (
            self.cfg.require_positive_curvature
            and is_parabolic
            and coeff_a is not None
            and coeff_a <= 0.0
        ):
            return "a<=0"
        if self.cfg.require_descending and (
            velocity is None or velocity[1] <= self.cfg.min_downward_velocity_px_s
        ):
            return "not_down"
        return None

    def _predict_trajectories(
        self,
        tracks: Sequence[Mapping[str, Any]],
        stamp_ns: int,
        frame_hw: tuple[int, int],
    ) -> tuple[dict[int, _TrackPrediction], float]:
        t0 = perf_counter()
        seen_ids = self.predictor.update(stamp_ns, list(tracks))
        hits_by_id = {int(tr["track_id"]): int(tr.get("hits", 0)) for tr in tracks}

        pred_by_id: dict[int, _TrackPrediction] = {}
        valid_candidates: list[tuple[float, int, int]] = []

        for raw_tid in sorted(seen_ids):
            tid = int(raw_tid)
            model, history = self._safe_fit_track(tid)
            if history is None:
                pred_by_id[tid] = _TrackPrediction(rejection_reason="pruned")
                continue

            current_pos = history[-1][1]
            velocity = estimate_velocity_px_s(history)
            params = _parabolic_params(model)
            coeff_a = params[2][0] if params is not None else None
            rmse = compute_parabolic_rmse(model)

            rejection = self._evaluate_fit_rejection(model, rmse, velocity, coeff_a)
            sampled = _empty_points()

            if rejection is None:
                sampled = sample_trajectory_points(
                    model,
                    frame_hw,
                    current_pos=current_pos,
                    velocity_px_s=velocity,
                    curve_samples=self.cfg.curve_samples,
                    num_overlay_points=self.cfg.num_overlay_points,
                    point_spacing_px=self.cfg.point_spacing_px,
                    max_extrapolation_px=self.cfg.max_extrapolation_px,
                    forward_only=self.cfg.forward_only,
                    include_tail_px=self.cfg.include_tail_px,
                    min_motion_u_px_s=self.cfg.min_motion_u_px_s,
                )
                if len(sampled) == 0:
                    rejection = "empty_curve"

            pred_by_id[tid] = _TrackPrediction(
                fit_kind=model.get("kind") if model else None,
                fit_rmse_px=rmse,
                fit_curvature_a=coeff_a,
                velocity_px_s=velocity,
                trajectory_src=sampled,
                rejection_reason=rejection,
            )
            if len(sampled) > 0:
                score_key = rmse if rmse is not None else 0.0
                valid_candidates.append((score_key, -hits_by_id.get(tid, 0), tid))

        if self.cfg.only_best_track and len(valid_candidates) > 1:
            best_tid = min(valid_candidates)[2]
            for tid, pred in pred_by_id.items():
                if tid != best_tid and len(pred.trajectory_src) > 0:
                    pred.trajectory_src = _empty_points()
                    pred.rejection_reason = "non_best"

        return pred_by_id, (perf_counter() - t0) * 1000.0

    def _run_tracking_and_prediction(
        self, frame_bgr: np.ndarray, stamp_ns: int
    ) -> tuple[_ROI, list[dict[str, Any]], dict[int, _TrackPrediction], StageTiming]:
        if frame_bgr.ndim not in (2, 3) or frame_bgr.dtype != np.uint8:
            raise ValueError("Expected uint8 grayscale or BGR image")
        frame_h, frame_w = frame_bgr.shape[:2]
        if frame_h <= 0 or frame_w <= 0:
            raise ValueError(f"Expected non-empty image, got shape {frame_bgr.shape}")

        roi = self._active_roi(frame_h, frame_w)
        tracks, detect_ms, mot_ms = self._detect_and_track(frame_bgr, roi)
        pred_by_id, predict_ms = self._predict_trajectories(tracks, stamp_ns, (frame_h, frame_w))

        timing = StageTiming(detect_ms=detect_ms, mot_ms=mot_ms, predict_ms=predict_ms)
        return roi, tracks, pred_by_id, timing

    @staticmethod
    def _build_track_overlays(
        tracks: Sequence[Mapping[str, Any]],
        pred_by_id: Mapping[int, _TrackPrediction],
        sx: float,
        sy: float,
    ) -> list[TrackOverlay]:
        overlays: list[TrackOverlay] = []
        for tr in tracks:
            tid = int(tr["track_id"])
            bx, by, bw, bh = map(float, tr["bbox"])
            cx, cy = float(tr["x"]), float(tr["y"])
            pred = pred_by_id.get(tid)
            traj_src = pred.trajectory_src if pred is not None else _empty_points()
            if len(traj_src) > 0:
                traj_out = np.column_stack([traj_src[:, 0] * sx, traj_src[:, 1] * sy])
            else:
                traj_out = _empty_points()
            overlays.append(
                TrackOverlay(
                    track_id=tid,
                    bbox_src=(bx, by, bw, bh),
                    center_src=(cx, cy),
                    bbox_out=(bx * sx, by * sy, bw * sx, bh * sy),
                    center_out=(cx * sx, cy * sy),
                    score=float(tr["score"]),
                    hits=int(tr["hits"]),
                    confirmed=bool(tr.get("confirmed", False)),
                    fit_kind=pred.fit_kind if pred is not None else None,
                    fit_rmse_px=pred.fit_rmse_px if pred is not None else None,
                    fit_curvature_a=pred.fit_curvature_a if pred is not None else None,
                    velocity_px_s=pred.velocity_px_s if pred is not None else None,
                    trajectory_src=traj_src,
                    trajectory_out=traj_out,
                    rejection_reason=pred.rejection_reason if pred is not None else None,
                )
            )
        return overlays

    def _next_stamp_ns(self, stamp_ns: int) -> int:
        stamp = int(stamp_ns)
        if stamp <= 0:
            raise ValueError(
                f"stamp_ns must be positive (got {stamp}); FlightPredictor ignores <= 0"
            )
        self._last_stamp_ns = stamp
        return stamp

    def process_bgr(
        self,
        frame_bgr: np.ndarray,
        stamp_ns: int,
        *,
        output_size_hw: tuple[int, int] | None = None,
        draw_detections: bool | None = None,
        draw_labels: bool | None = None,
    ) -> tuple[np.ndarray, TrajectoryOverlayResult]:
        """Run detection, MOT, trajectory prediction, resize, and overlay on a BGR frame."""
        stamp = self._next_stamp_ns(stamp_ns)
        src_h, src_w = frame_bgr.shape[:2]
        out_hw = (
            (int(output_size_hw[0]), int(output_size_hw[1]))
            if output_size_hw is not None
            else (src_h, src_w)
        )
        out_h, out_w = out_hw

        work_start = perf_counter()
        if not self.cfg.detect_on_native and out_hw != (src_h, src_w):
            detect_frame = _resize_frame(frame_bgr, out_hw)
        else:
            detect_frame = frame_bgr
        det_h, det_w = detect_frame.shape[:2]

        roi_det, tracks, pred_by_id, timing = self._run_tracking_and_prediction(detect_frame, stamp)

        t_resize = perf_counter()
        canvas = detect_frame if (det_h, det_w) == out_hw else _resize_frame(frame_bgr, out_hw)
        sx = out_w / float(det_w)
        sy = out_h / float(det_h)
        track_overlays = self._build_track_overlays(tracks, pred_by_id, sx, sy)
        t_after_resize = perf_counter()

        result = TrajectoryOverlayResult(
            camera=self.camera,
            stamp_ns=stamp,
            src_size_hw=(det_h, det_w),
            out_size_hw=out_hw,
            roi_src=roi_det,
            tracks=track_overlays,
            primary_track_id=self.primary_track_id,
            timing=timing,
        )
        overlaid = draw_trajectory_overlay(
            canvas,
            result,
            self.cfg,
            draw_detections=draw_detections,
            draw_labels=draw_labels,
            color_order="bgr",
        )
        t_done = perf_counter()

        timing.resize_ms = (t_after_resize - t_resize) * 1000.0
        timing.draw_ms = (t_done - t_after_resize) * 1000.0
        timing.total_ms = (t_done - work_start) * 1000.0
        return overlaid, result

    def process_rgb(
        self,
        frame_rgb: np.ndarray,
        stamp_ns: int,
        *,
        output_size_hw: tuple[int, int] | None = None,
        draw_detections: bool | None = None,
        draw_labels: bool | None = None,
    ) -> tuple[np.ndarray, TrajectoryOverlayResult]:
        """RGB wrapper matching ``act_pkg`` dataset/training conventions.

        Converts to BGR so ``TemplateMatcher`` sees the exact same channel weights
        as live XIMEA deployment (``tracking_node.py`` uses ``desired_encoding='bgr8'``).
        """
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        overlaid_bgr, result = self.process_bgr(
            frame_bgr,
            stamp_ns,
            output_size_hw=output_size_hw,
            draw_detections=draw_detections,
            draw_labels=draw_labels,
        )
        return cv2.cvtColor(overlaid_bgr, cv2.COLOR_BGR2RGB), result


class StereoTrajectoryOverlayProcessor:
    """Synchronized two-camera overlay wrapper (cam1 + cam2) with optional thread pool."""

    def __init__(
        self,
        cfg: IBVSOverlayConfig,
        *,
        cameras: tuple[str, str] = CAMERAS,
        parallel: bool = True,
    ):
        if len(cameras) != 2:
            raise ValueError(f"Expected exactly 2 camera names, got {cameras!r}")
        self.cfg = cfg
        self.cameras = cameras
        self.parallel = bool(parallel)
        self.processors = [CameraTrajectoryOverlayProcessor(cfg, cam) for cam in cameras]
        self._pool = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="ibvs_overlay")
            if self.parallel
            else None
        )

    def reset(self) -> None:
        for proc in self.processors:
            proc.reset()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self) -> "StereoTrajectoryOverlayProcessor":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _process_pair(
        self,
        method_name: Literal["process_bgr", "process_rgb"],
        frame1: np.ndarray,
        frame2: np.ndarray,
        stamp_ns: int,
        *,
        output_size_hw: tuple[int, int] | None = None,
        draw_detections: bool | None = None,
        draw_labels: bool | None = None,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[TrajectoryOverlayResult, TrajectoryOverlayResult],
    ]:
        fn1 = getattr(self.processors[0], method_name)
        fn2 = getattr(self.processors[1], method_name)
        kwargs = {
            "output_size_hw": output_size_hw,
            "draw_detections": draw_detections,
            "draw_labels": draw_labels,
        }
        if self._pool is not None:
            f1 = self._pool.submit(fn1, frame1, stamp_ns, **kwargs)
            f2 = self._pool.submit(fn2, frame2, stamp_ns, **kwargs)
            out1, res1 = f1.result()
            out2, res2 = f2.result()
        else:
            out1, res1 = fn1(frame1, stamp_ns, **kwargs)
            out2, res2 = fn2(frame2, stamp_ns, **kwargs)
        return (out1, out2), (res1, res2)

    def process_pair_bgr(
        self,
        frame1_bgr: np.ndarray,
        frame2_bgr: np.ndarray,
        stamp_ns: int,
        *,
        output_size_hw: tuple[int, int] | None = None,
        draw_detections: bool | None = None,
        draw_labels: bool | None = None,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[TrajectoryOverlayResult, TrajectoryOverlayResult],
    ]:
        return self._process_pair(
            "process_bgr",
            frame1_bgr,
            frame2_bgr,
            stamp_ns,
            output_size_hw=output_size_hw,
            draw_detections=draw_detections,
            draw_labels=draw_labels,
        )

    def process_pair_rgb(
        self,
        frame1_rgb: np.ndarray,
        frame2_rgb: np.ndarray,
        stamp_ns: int,
        *,
        output_size_hw: tuple[int, int] | None = None,
        draw_detections: bool | None = None,
        draw_labels: bool | None = None,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[TrajectoryOverlayResult, TrajectoryOverlayResult],
    ]:
        return self._process_pair(
            "process_rgb",
            frame1_rgb,
            frame2_rgb,
            stamp_ns,
            output_size_hw=output_size_hw,
            draw_detections=draw_detections,
            draw_labels=draw_labels,
        )