"""Timestamped telemetry logger and dashboard video recorder for IBVS + IL blending.

Replaces standalone ``display_hit_node.py`` and ``display_node.py`` during hybrid
IBVS + Imitation Learning runs so ``cam_pkg`` display/logger nodes do not need to
be launched.

Persists inside ``runtime.output_root`` (or a timestamped run subfolder):
  - ``blend_diagnostics.csv``    : ``/ibvs_blend/control_status`` (phases, modes,
                                   blend weights, EE similarity, arrival time,
                                   pixel errors, online Jacobian update counts)
  - ``joint_transition.csv``     : ``/q_robot`` canonical 6-DOF joint angles & velocities
  - ``ee_pose_transition.csv``   : ``/robot_ee_pose`` Cartesian end-effector pose
  - ``ee_twist_transition.csv``  : ``/robot_ee_twist`` Cartesian end-effector twist
  - ``wrench_transition.csv``    : ``/ur_ft`` 6D force/torque measurements
  - ``qdot_cmd_transition.csv``  : ``/robot_qdot_cmd`` final safety-filtered command
  - ``learned_qdot_raw.csv``     : ``/learned_qdot_raw`` Imitation Learning raw velocity
  - ``ibvs_qdot_raw.csv``        : ``/ibvs_qdot_raw`` IBVS raw velocity (active target only)
  - ``blend_dashboard.mp4``      : Stereo camera overlays (racket, ball/tracks,
                                   valid fitted trajectory curves, yellow-star
                                   accepted targets) + blend-weight strip-chart +
                                   joint-velocity comparison strip-chart

This node is strictly read-only and never commands robot motion.
"""
from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
from threading import Lock
import time
from time import monotonic
from typing import Any

from cam_pkg.msg import SynchronizedImages
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TwistStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
import yaml

CAMERAS = ("cam1", "cam2")
JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Dashboard layout geometry (pixels)
DASH_W = 1280
PANEL_W = DASH_W // 2
IMG_H = 360
WEIGHT_PLOT_H = 220
VEL_PLOT_H = 240
DASH_H = IMG_H + WEIGHT_PLOT_H + VEL_PLOT_H

# BGR colors
COLOR_SELECTED_TRAJ = (255, 0, 255)      # Magenta for active/selected ball trajectory
COLOR_CANDIDATE_TRAJ = (255, 180, 0)     # Cyan-blue for non-selected candidate tracks
COLOR_STAR_FILL = (0, 255, 255)          # Yellow fill for valid accepted target star
COLOR_STAR_OUTLINE = (0, 100, 120)       # Dark olive outline for target star contrast
COLOR_COMMITTED_TARGET = (0, 200, 255)   # Amber-yellow for held committed target
COLOR_RACKET = (0, 255, 0)               # Green for racket center
COLOR_BALL = (0, 255, 255)               # Yellow for detected ball / track centers
COLOR_TRACK_BBOX = (180, 180, 0)         # Teal for multi-track bounding boxes

JOINT_COLORS = (
    (0, 0, 255),
    (0, 255, 0),
    (255, 128, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
)

# -----------------------------------------------------------------------------
# CSV Schemas (Preserved for Downstream Analysis Scripts)
# -----------------------------------------------------------------------------

BLEND_DIAGNOSTIC_FIELDS = [
    "time_ns",
    "phase",
    "control_mode",
    "reason",
    "stop_latched",
    "hit_cycle_count",
    "driver_mode",
    "driver_enabled",
    "required_cam_ibvs",
    "valid_cameras",
    "target_cameras",
    "active_cameras",
    "cam1_u",
    "cam1_v",
    "cam2_u",
    "cam2_v",
    "target_cam1_u",
    "target_cam1_v",
    "target_cam2_u",
    "target_cam2_v",
    "error_px",
    "cam1_error_px",
    "cam2_error_px",
    "prediction_enabled",
    "prediction_accepted",
    "prediction_reason",
    "arrival_time_sec",
    "holding_committed_target",
    "target_commit_remaining_ms",
    "il_fresh",
    "il_age_ms",
    "similarity_space",
    "w_ibvs",
    "w_il",
    "w_ibvs_raw",
    "w_time",
    "motion_similarity",
    "direction_cos",
    "magnitude_sim",
    "ibvs_qdot_norm",
    "il_qdot_norm",
    "blend_qdot_norm",
    "cmd_qdot_norm",
    "filter_clipped",
    "online_jacobian_updates",
    "online_jacobian_rejected",
    "online_jacobian_residual_px",
    "cam1_jac_samples",
    "cam2_jac_samples",
    "control_processing_ms",
    "loaded_calibration",
    "jacobian_ready",
]

JOINT_FIELDS = (
    ["stamp_ns", "receive_ns"]
    + [f"q{i + 1}_rad" for i in range(6)]
    + [f"qd{i + 1}_rad_s" for i in range(6)]
)
POSE_FIELDS = [
    "stamp_ns",
    "receive_ns",
    "frame_id",
    "x_m",
    "y_m",
    "z_m",
    "qw",
    "qx",
    "qy",
    "qz",
]
TWIST_FIELDS = [
    "stamp_ns",
    "receive_ns",
    "vx_m_s",
    "vy_m_s",
    "vz_m_s",
    "wx_rad_s",
    "wy_rad_s",
    "wz_rad_s",
]
WRENCH_FIELDS = ["receive_ns", "fx_N", "fy_N", "fz_N", "tx_Nm", "ty_Nm", "tz_Nm"]
QDOT_CMD_FIELDS = ["receive_ns"] + [f"qdot_cmd{i + 1}_rad_s" for i in range(6)]
LEARNED_QDOT_FIELDS = ["receive_ns"] + [f"learned_qdot{i + 1}_rad_s" for i in range(6)]
IBVS_QDOT_FIELDS = ["receive_ns"] + [f"ibvs_qdot{i + 1}_rad_s" for i in range(6)]


# -----------------------------------------------------------------------------
# Configuration & Immutable Overlay Snapshots
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DashboardConfig:
    """Immutable runtime and rendering settings parsed from ibvs_blend.yaml."""

    output_dir: Path
    input_topic: str
    tracking_topic: str
    il_topic: str
    record_video: bool
    video_path: Path
    dashboard_fps: int
    history_limit: int
    show_window: bool
    image_timeout_sec: float
    overlay_max_age_sec: float
    curve_samples: int
    max_extrapolation_px: float
    star_radius_px: int


@dataclass(frozen=True)
class CameraPredictionOverlay:
    """Immutable per-camera prediction state replaced atomically on new messages."""

    stamp_ns: int
    received_mono: float
    enabled: bool
    tracks: tuple[dict[str, Any], ...]
    selected_track_id: Any


# -----------------------------------------------------------------------------
# Pure Geometry, Image & Drawing Helpers
# -----------------------------------------------------------------------------


def _pair_error_px(point_u: Any, point_v: Any, target_u: Any, target_v: Any) -> float | None:
    vals = (point_u, point_v, target_u, target_v)
    if any(v is None for v in vals):
        return None
    arr = np.asarray(vals, dtype=float)
    if not np.isfinite(arr).all():
        return None
    return float(np.hypot(arr[2] - arr[0], arr[3] - arr[1]))


def _to_bgr(bridge: CvBridge, image_msg: Any) -> np.ndarray:
    """Convert a ROS Image message into a writable 3-channel BGR OpenCV array."""
    img = bridge.imgmsg_to_cv2(image_msg, desired_encoding="passthrough")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        if image_msg.encoding.lower() == "rgb8":
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img.copy()
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def _is_highgui_available() -> tuple[bool, list[str]]:
    """Detect whether OpenCV was built with a working HighGUI backend."""
    gui_lines = [
        line.strip()
        for line in cv2.getBuildInformation().splitlines()
        if line.strip().startswith("GUI:")
    ]
    available = bool(gui_lines) and not any("NONE" in line for line in gui_lines)
    return available, gui_lines


def _sample_trajectory_curve(
    model: Any,
    width: int,
    height: int,
    racket_u: float | None = None,
    n_samples: int = 250,
    max_extrapolation_px: float = 400.0,
) -> list[np.ndarray]:
    """Sample a fitted trajectory model into native image coordinates (u, v).

    Returns an empty list whenever the model parameters are missing, malformed,
    non-finite, or degenerate, ensuring only valid trajectories are overlaid.
    """
    if not isinstance(model, dict):
        return []
    try:
        kind = model.get("kind")
        origin = np.asarray(model["origin"], dtype=float)
        scale = np.asarray(model["scale"], dtype=float)
        coeff = np.asarray(model["coefficients"], dtype=float)
        range_u = model["range_u"]
        if len(range_u) != 2:
            return []
        lo, hi = float(range_u[0]), float(range_u[1])

        # Validate all model parameters before evaluating.
        if (
            origin.shape != (2,)
            or scale.shape != (2,)
            or not np.isfinite(origin).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0.0)
            or not np.isfinite(coeff).all()
            or not np.isfinite([lo, hi]).all()
            or hi <= lo
        ):
            return []

        margin = min(40.0, max(5.0, (hi - lo) * 0.2))
        u_min = lo - margin
        u_max = hi + margin
        if racket_u is not None and np.isfinite(racket_u):
            if racket_u < u_min:
                u_min = max(lo - max_extrapolation_px, racket_u - margin)
            elif racket_u > u_max:
                u_max = min(hi + max_extrapolation_px, racket_u + margin)

        u_min = max(0.0, u_min)
        u_max = min(float(width - 1), u_max)
        if u_max <= u_min:
            return []

        if kind == "parabolic" and coeff.shape == (3,):
            u = np.linspace(u_min, u_max, n_samples)
            x = (u - origin[0]) / scale[0]
            v = (coeff[0] * x * x + coeff[1] * x + coeff[2]) * scale[1] + origin[1]
            return [np.column_stack((u, v))]

        if kind == "conic" and coeff.shape == (6,):
            stride = max(1, int(np.ceil(max(width, height) / 700)))
            xs = np.arange(0, width, stride, dtype=float)
            ys = np.arange(0, height, stride, dtype=float)
            xx, yy = np.meshgrid((xs - origin[0]) / scale[0], (ys - origin[1]) / scale[1])
            a, b, c, d, e, f = coeff
            z = a * xx * xx + b * xx * yy + c * yy * yy + d * xx + e * yy + f
            if not np.isfinite(z).all():
                return []
            mask = np.uint8(z >= 0) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            paths: list[np.ndarray] = []
            for contour in contours:
                if len(contour) < 5:
                    continue
                points = contour.reshape(-1, 2).astype(float) * stride
                valid = (points[:, 0] >= u_min) & (points[:, 0] <= u_max)
                if valid.any():
                    indices = np.flatnonzero(valid)
                    for group in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1):
                        if len(group) >= 3:
                            paths.append(points[group])
            return paths
    except (ValueError, TypeError, KeyError, cv2.error):
        return []
    return []


def _draw_yellow_star(
    canvas: np.ndarray,
    center: tuple[int, int],
    radius: int = 12,
    fill_color: tuple[int, int, int] = COLOR_STAR_FILL,
    outline_color: tuple[int, int, int] = COLOR_STAR_OUTLINE,
) -> None:
    """Draw a 5-pointed filled yellow star centered at ``center``."""
    angles = np.arange(10) * np.pi / 5.0 - np.pi / 2.0
    radii = np.where(np.arange(10) % 2 == 0, radius, radius * 0.45)
    vertices = np.column_stack(
        (center[0] + radii * np.cos(angles), center[1] + radii * np.sin(angles))
    )
    poly = np.rint(vertices).astype(np.int32)
    cv2.fillPoly(canvas, [poly], fill_color)
    cv2.polylines(canvas, [poly], True, outline_color, 1, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# CSV Stream Manager
# -----------------------------------------------------------------------------


class CsvLoggerManager:
    """Owns file handles and DictWriters for all telemetry CSV streams."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._handles: list[Any] = []

    def open_writer(self, filename: str, fieldnames: list[str]) -> csv.DictWriter:
        handle = (self._root / filename).open("w", newline="", encoding="utf-8")
        self._handles.append(handle)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        return writer

    def flush_all(self) -> None:
        for handle in self._handles:
            if not handle.closed:
                handle.flush()

    def close_all(self) -> None:
        for handle in self._handles:
            if not handle.closed:
                handle.flush()
                handle.close()


# -----------------------------------------------------------------------------
# Main ROS 2 Node
# -----------------------------------------------------------------------------


class BlendDisplayNode(Node):
    """Logs hybrid IBVS+IL telemetry CSVs and renders an annotated blend dashboard MP4."""

    def __init__(self) -> None:
        super().__init__("display_blend_node")

        config_path = Path(
            self.declare_parameter(
                "config_path", "/workspace/src/mpc_pkg/config/ibvs_blend.yaml"
            ).value
        )
        self.cfg = self._load_config(config_path)
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        # Verify OpenCV HighGUI availability before attempting live imshow().
        self._show_window = self.cfg.show_window
        self._highgui_available, gui_lines = _is_highgui_available()
        if self._show_window and (not self._highgui_available or not os.environ.get("DISPLAY")):
            self.get_logger().warning(
                f"show_window=true but HighGUI ({gui_lines}) or DISPLAY is unavailable. "
                "Disabling live window; CSV and MP4 recording remain enabled."
            )
            self._show_window = False

        self._bridge = CvBridge()
        self._lock = Lock()
        self._writer: cv2.VideoWriter | None = None

        # Open CSV telemetry logs.
        self._csv = CsvLoggerManager(self.cfg.output_dir)
        self.diag_log = self._csv.open_writer("blend_diagnostics.csv", BLEND_DIAGNOSTIC_FIELDS)
        self.joint_log = self._csv.open_writer("joint_transition.csv", JOINT_FIELDS)
        self.pose_log = self._csv.open_writer("ee_pose_transition.csv", POSE_FIELDS)
        self.twist_log = self._csv.open_writer("ee_twist_transition.csv", TWIST_FIELDS)
        self.wrench_log = self._csv.open_writer("wrench_transition.csv", WRENCH_FIELDS)
        self.qdot_cmd_log = self._csv.open_writer("qdot_cmd_transition.csv", QDOT_CMD_FIELDS)
        self.il_raw_log = self._csv.open_writer("learned_qdot_raw.csv", LEARNED_QDOT_FIELDS)
        self.ibvs_raw_log = self._csv.open_writer("ibvs_qdot_raw.csv", IBVS_QDOT_FIELDS)

        # Latest thread-shared snapshots (protected by self._lock).
        self._latest_images: SynchronizedImages | None = None
        self._latest_image_rx_ns: int = 0
        self._latest_tracking: dict[str, Any] | None = None
        self._camera_predictions: dict[str, CameraPredictionOverlay] = {}
        self._latest_status: dict[str, Any] | None = None
        self._latest_cmd = np.zeros(6, dtype=float)
        self._latest_il = np.zeros(6, dtype=float)
        self._latest_ibvs = np.zeros(6, dtype=float)
        self._have_cmd = False
        self._have_il = False
        self._have_ibvs = False

        # Rolling histories accessed exclusively by the dashboard render timer.
        self._weight_history: deque[tuple[float, float, float, float]] = deque(
            maxlen=self.cfg.history_limit
        )
        self._cmd_history: deque[np.ndarray] = deque(maxlen=self.cfg.history_limit)
        self._il_history: deque[np.ndarray] = deque(maxlen=self.cfg.history_limit)

        self._init_subscriptions()

        # Periodic CSV flush and bounded-rate dashboard rendering.
        self.flush_timer = self.create_timer(0.5, self._csv.flush_all)
        if self.cfg.record_video or self._show_window:
            self.render_timer = self.create_timer(
                1.0 / float(self.cfg.dashboard_fps), self._render_dashboard
            )

        self.get_logger().info(
            f"BlendDisplayNode active | dir={self.cfg.output_dir} | "
            f"record_video={self.cfg.record_video} "
            f"({self.cfg.video_path.name} @ {self.cfg.dashboard_fps} Hz) | "
            f"show_window={self._show_window}"
        )

    # -------------------------------------------------------------------------
    # Configuration & Subscriptions
    # -------------------------------------------------------------------------

    @staticmethod
    def _load_config(config_path: Path) -> DashboardConfig:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected root mapping in {config_path}")

        rt_cfg = raw.get("runtime", {})
        dash_cfg = raw.get("blend_dashboard", {})
        il_cfg = raw.get("learning_input", {})

        base_root = Path(rt_cfg.get("output_root", "/workspace/outputs/ibvs_blend_runtime"))
        if bool(dash_cfg.get("create_timestamped_run_dir", False)):
            output_dir = base_root / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        else:
            output_dir = base_root

        video_filename = str(dash_cfg.get("video_filename", "blend_dashboard.mp4"))
        return DashboardConfig(
            output_dir=output_dir,
            input_topic=str(rt_cfg.get("input_topic", "/camera/synchronized_images")),
            tracking_topic=str(rt_cfg.get("tracking_topic", "/ibvs/tracking_json")),
            il_topic=str(il_cfg.get("topic", "/learned_qdot_raw")),
            record_video=bool(dash_cfg.get("record_video", rt_cfg.get("record_video", True))),
            video_path=output_dir / video_filename,
            dashboard_fps=max(
                1, int(dash_cfg.get("dashboard_fps", rt_cfg.get("dashboard_fps", 15)))
            ),
            history_limit=max(20, int(dash_cfg.get("history_samples", 300))),
            show_window=bool(dash_cfg.get("show_window", raw.get("show_img", False))),
            image_timeout_sec=float(dash_cfg.get("image_timeout_sec", 0.5)),
            overlay_max_age_sec=float(dash_cfg.get("overlay_max_age_sec", 2.0)),
            curve_samples=max(40, int(dash_cfg.get("curve_samples", 250))),
            max_extrapolation_px=float(dash_cfg.get("max_extrapolation_px", 400.0)),
            star_radius_px=max(6, int(dash_cfg.get("star_radius_px", 12))),
        )

    def _init_subscriptions(self) -> None:
        # Match cam_publish_node BEST_EFFORT QoS with depth=2 to prevent camera backpressure.
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self.create_subscription(
            SynchronizedImages, self.cfg.input_topic, self.on_images, image_qos
        )
        self.create_subscription(
            String, self.cfg.tracking_topic, self.on_tracking, qos_profile_sensor_data
        )
        self.create_subscription(
            String, "/ibvs/adaptive_prediction", self.on_prediction, 10
        )
        self.create_subscription(
            String, "/ibvs_blend/control_status", self.on_blend_status, 10
        )
        self.create_subscription(
            JointState, "/q_robot", self.on_joint, qos_profile_sensor_data
        )
        self.create_subscription(PoseStamped, "/robot_ee_pose", self.on_pose, 10)
        self.create_subscription(TwistStamped, "/robot_ee_twist", self.on_twist, 10)
        self.create_subscription(
            Float64MultiArray, "/ur_ft", self.on_wrench, qos_profile_sensor_data
        )
        self.create_subscription(
            Float64MultiArray, "/robot_qdot_cmd", self.on_qdot_cmd, 10
        )
        self.create_subscription(
            Float64MultiArray, self.cfg.il_topic, self.on_learned_qdot, 10
        )
        self.create_subscription(
            Float64MultiArray, "/ibvs_qdot_raw", self.on_ibvs_qdot, 10
        )

    @staticmethod
    def _stamp_ns(msg: Any) -> int:
        return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

    # -------------------------------------------------------------------------
    # ROS 2 Subscriptions (Telemetry Logging & State Caching)
    # -------------------------------------------------------------------------

    def on_images(self, msg: SynchronizedImages) -> None:
        with self._lock:
            self._latest_images = msg
            self._latest_image_rx_ns = self.get_clock().now().nanoseconds

    def on_tracking(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            if isinstance(parsed, dict):
                with self._lock:
                    self._latest_tracking = parsed
        except (ValueError, TypeError):
            pass

    def on_prediction(self, msg: String) -> None:
        """Cache per-camera trajectory models and accepted targets for dashboard overlay."""
        try:
            data = json.loads(msg.data)
            if not isinstance(data, dict):
                return
            stamp_ns = int(data.get("stamp_ns", 0))
            if stamp_ns <= 0:
                return

            received_mono = monotonic()
            enabled = bool(data.get("enabled", True))
            cameras_payload = data.get("cameras") or {}

            with self._lock:
                for cam in CAMERAS:
                    item = cameras_payload.get(cam)
                    if not isinstance(item, dict):
                        continue
                    prev = self._camera_predictions.get(cam)
                    if prev is not None and stamp_ns < prev.stamp_ns:
                        continue

                    # Support both multi-track ("tracks": [...]) and single-track schemas.
                    raw_tracks = item.get("tracks")
                    if isinstance(raw_tracks, list):
                        tracks = tuple(t for t in raw_tracks if isinstance(t, dict))
                    else:
                        tracks = (
                            {
                                "track_id": item.get("track_id"),
                                "model": item.get("model"),
                                "target": item.get("target"),
                                "target_accepted": item.get("target_accepted", False),
                                "time_to_target_sec": item.get("time_to_target_sec"),
                                "rejection_reason": item.get("rejection_reason"),
                            },
                        )

                    self._camera_predictions[cam] = CameraPredictionOverlay(
                        stamp_ns=stamp_ns,
                        received_mono=received_mono,
                        enabled=enabled,
                        tracks=tracks,
                        selected_track_id=item.get("selected_track_id"),
                    )
        except (ValueError, TypeError, KeyError):
            pass

    def on_joint(self, msg: JointState) -> None:
        if len(msg.position) != 6:
            return
        if msg.name:
            if len(msg.name) != 6 or any(name not in msg.name for name in JOINTS):
                return
            indices = [msg.name.index(name) for name in JOINTS]
        else:
            indices = list(range(6))

        q = [float(msg.position[i]) for i in indices]
        qd = (
            [float(msg.velocity[i]) for i in indices]
            if len(msg.velocity) == 6
            else [None] * 6
        )
        if not np.isfinite(q).all():
            return

        row: dict[str, Any] = {"stamp_ns": self._stamp_ns(msg), "receive_ns": time.time_ns()}
        row.update({f"q{i + 1}_rad": q[i] for i in range(6)})
        row.update({f"qd{i + 1}_rad_s": qd[i] for i in range(6)})
        self.joint_log.writerow(row)

    def on_pose(self, msg: PoseStamped) -> None:
        p, o = msg.pose.position, msg.pose.orientation
        values = [p.x, p.y, p.z, o.w, o.x, o.y, o.z]
        if not np.isfinite(values).all():
            return
        row: dict[str, Any] = dict(zip(("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"), values))
        row.update(
            stamp_ns=self._stamp_ns(msg),
            receive_ns=time.time_ns(),
            frame_id=msg.header.frame_id,
        )
        self.pose_log.writerow(row)

    def on_twist(self, msg: TwistStamped) -> None:
        lin, ang = msg.twist.linear, msg.twist.angular
        values = [lin.x, lin.y, lin.z, ang.x, ang.y, ang.z]
        if not np.isfinite(values).all():
            return
        row: dict[str, Any] = dict(
            zip(("vx_m_s", "vy_m_s", "vz_m_s", "wx_rad_s", "wy_rad_s", "wz_rad_s"), values)
        )
        row.update(stamp_ns=self._stamp_ns(msg), receive_ns=time.time_ns())
        self.twist_log.writerow(row)

    def on_wrench(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 6:
            return
        vals = [float(v) for v in msg.data]
        if not np.isfinite(vals).all():
            return
        row: dict[str, Any] = dict(zip(("fx_N", "fy_N", "fz_N", "tx_Nm", "ty_Nm", "tz_Nm"), vals))
        row["receive_ns"] = time.time_ns()
        self.wrench_log.writerow(row)

    def on_qdot_cmd(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 6:
            return
        cmd = [float(v) for v in msg.data]
        if not np.isfinite(cmd).all():
            return
        row: dict[str, Any] = {"receive_ns": time.time_ns()}
        row.update({f"qdot_cmd{i + 1}_rad_s": cmd[i] for i in range(6)})
        self.qdot_cmd_log.writerow(row)
        with self._lock:
            self._latest_cmd = np.asarray(cmd, dtype=float)
            self._have_cmd = True

    def on_learned_qdot(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 6:
            return
        vals = [float(v) for v in msg.data]
        if not np.isfinite(vals).all():
            return
        row: dict[str, Any] = {"receive_ns": time.time_ns()}
        row.update({f"learned_qdot{i + 1}_rad_s": vals[i] for i in range(6)})
        self.il_raw_log.writerow(row)
        with self._lock:
            self._latest_il = np.asarray(vals, dtype=float)
            self._have_il = True

    def on_ibvs_qdot(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 6:
            return
        vals = [float(v) for v in msg.data]
        if not np.isfinite(vals).all():
            return
        row: dict[str, Any] = {"receive_ns": time.time_ns()}
        row.update({f"ibvs_qdot{i + 1}_rad_s": vals[i] for i in range(6)})
        self.ibvs_raw_log.writerow(row)
        with self._lock:
            self._latest_ibvs = np.asarray(vals, dtype=float)
            self._have_ibvs = True

    def on_blend_status(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self._lock:
                self._latest_status = data

            racket = data.get("racket_pixels") or [None] * 4
            target = data.get("target_pixels") or [None] * 4
            if len(racket) != 4:
                racket = [None] * 4
            if len(target) != 4:
                target = [None] * 4

            cam_samples = data.get("camera_samples") or [None, None]
            if len(cam_samples) != 2:
                cam_samples = [None, None]

            self.diag_log.writerow({
                "time_ns": time.time_ns(),
                "phase": data.get("phase"),
                "control_mode": data.get("control_mode"),
                "reason": data.get("reason"),
                "stop_latched": data.get("stop_latched"),
                "hit_cycle_count": data.get("hit_cycle_count"),
                "driver_mode": data.get("driver_mode"),
                "driver_enabled": data.get("driver_enabled"),
                "required_cam_ibvs": data.get("required_cam_ibvs"),
                "valid_cameras": "|".join(data.get("valid_cameras") or []),
                "target_cameras": "|".join(data.get("target_cameras") or []),
                "active_cameras": "|".join(data.get("active_cameras") or []),
                "cam1_u": racket[0],
                "cam1_v": racket[1],
                "cam2_u": racket[2],
                "cam2_v": racket[3],
                "target_cam1_u": target[0],
                "target_cam1_v": target[1],
                "target_cam2_u": target[2],
                "target_cam2_v": target[3],
                "error_px": data.get("error_px"),
                "cam1_error_px": _pair_error_px(racket[0], racket[1], target[0], target[1]),
                "cam2_error_px": _pair_error_px(racket[2], racket[3], target[2], target[3]),
                "prediction_enabled": data.get("prediction_enabled"),
                "prediction_accepted": data.get("prediction_accepted"),
                "prediction_reason": data.get("prediction_reason"),
                "arrival_time_sec": data.get("arrival_time_sec"),
                "holding_committed_target": data.get("holding_committed_target"),
                "target_commit_remaining_ms": data.get("target_commit_remaining_ms"),
                "il_fresh": data.get("il_fresh"),
                "il_age_ms": data.get("il_age_ms"),
                "similarity_space": data.get("similarity_space"),
                "w_ibvs": data.get("w_ibvs"),
                "w_il": data.get("w_il"),
                "w_ibvs_raw": data.get("w_ibvs_raw"),
                "w_time": data.get("w_time"),
                "motion_similarity": data.get("motion_similarity"),
                "direction_cos": data.get("direction_cos"),
                "magnitude_sim": data.get("magnitude_sim"),
                "ibvs_qdot_norm": data.get("ibvs_qdot_norm"),
                "il_qdot_norm": data.get("il_qdot_norm"),
                "blend_qdot_norm": data.get("blend_qdot_norm"),
                "cmd_qdot_norm": data.get("cmd_qdot_norm"),
                "filter_clipped": data.get("filter_clipped"),
                "online_jacobian_updates": data.get("online_jacobian_updates"),
                "online_jacobian_rejected": data.get("online_jacobian_rejected"),
                "online_jacobian_residual_px": data.get("online_jacobian_residual_px"),
                "cam1_jac_samples": cam_samples[0],
                "cam2_jac_samples": cam_samples[1],
                "control_processing_ms": data.get("control_processing_ms"),
                "loaded_calibration": data.get("loaded_calibration"),
                "jacobian_ready": data.get("jacobian_ready"),
            })
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            self.get_logger().warning(f"Blend diagnostic log error: {exc}")

    # -------------------------------------------------------------------------
    # Camera Overlay Rendering (Tracking, Fitted Trajectory, Yellow-Star Target)
    # -------------------------------------------------------------------------

    def _draw_tracking_overlay(
        self,
        canvas: np.ndarray,
        cam_tracking: dict[str, Any],
        sx: float,
        sy: float,
    ) -> float | None:
        """Draw racket center and ball/track markers; return native racket u if found."""
        racket_u: float | None = None

        racket = cam_tracking.get("racket") or {}
        if racket.get("found") and racket.get("x") is not None and racket.get("y") is not None:
            racket_u = float(racket["x"])
            rx, ry = int(round(racket_u * sx)), int(round(float(racket["y"]) * sy))
            cv2.circle(canvas, (rx, ry), 8, COLOR_RACKET, 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                "R",
                (rx + 10, ry - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                COLOR_RACKET,
                1,
                cv2.LINE_AA,
            )

        tracks = cam_tracking.get("tracks") or []
        for tr in tracks:
            bbox = tr.get("bbox")
            if bbox and len(bbox) == 4:
                bx0 = int(round(float(bbox[0]) * sx))
                by0 = int(round(float(bbox[1]) * sy))
                bx1 = int(round((float(bbox[0]) + float(bbox[2])) * sx))
                by1 = int(round((float(bbox[1]) + float(bbox[3])) * sy))
                cv2.rectangle(canvas, (bx0, by0), (bx1, by1), COLOR_TRACK_BBOX, 1)
            if tr.get("x") is not None and tr.get("y") is not None:
                bx, by = int(round(float(tr["x"]) * sx)), int(round(float(tr["y"]) * sy))
                cv2.circle(canvas, (bx, by), 5, COLOR_BALL, 2, cv2.LINE_AA)

        if not tracks:
            ball = cam_tracking.get("ball") or {}
            if ball.get("found") and ball.get("x") is not None and ball.get("y") is not None:
                bx, by = int(round(float(ball["x"]) * sx)), int(round(float(ball["y"]) * sy))
                cv2.circle(canvas, (bx, by), 6, COLOR_BALL, 2, cv2.LINE_AA)

        return racket_u

    def _draw_prediction_overlay(
        self,
        canvas: np.ndarray,
        pred: CameraPredictionOverlay | None,
        w_orig: int,
        h_orig: int,
        sx: float,
        sy: float,
        racket_u: float | None,
        now_mono: float,
    ) -> bool:
        """Overlay valid estimated trajectories and yellow-star accepted targets.

        Returns True if a selected valid accepted target star was drawn for this camera.
        """
        if pred is None or not pred.enabled:
            return False

        age_sec = now_mono - pred.received_mono
        if not (0.0 <= age_sec <= self.cfg.overlay_max_age_sec):
            return False

        drew_primary_star = False
        selected_id = pred.selected_track_id
        single_track = len(pred.tracks) == 1

        for item in pred.tracks:
            tid = item.get("track_id")
            is_selected = (
                (selected_id is not None and tid == selected_id)
                or (selected_id is None and single_track)
            )
            traj_color = COLOR_SELECTED_TRAJ if is_selected else COLOR_CANDIDATE_TRAJ

            # 1. Draw fitted trajectory curve when model parameters are valid.
            model = item.get("model")
            if model:
                paths = _sample_trajectory_curve(
                    model,
                    w_orig,
                    h_orig,
                    racket_u=racket_u,
                    n_samples=self.cfg.curve_samples,
                    max_extrapolation_px=self.cfg.max_extrapolation_px,
                )
                for path in paths:
                    if len(path) < 2:
                        continue
                    finite = np.isfinite(path).all(axis=1)
                    inside = (
                        finite
                        & (path[:, 0] >= 0.0)
                        & (path[:, 0] < w_orig)
                        & (path[:, 1] >= 0.0)
                        & (path[:, 1] < h_orig)
                    )
                    indices = np.flatnonzero(inside)
                    for group in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1):
                        if len(group) < 2:
                            continue
                        scaled = np.column_stack((path[group, 0] * sx, path[group, 1] * sy))
                        cv2.polylines(
                            canvas,
                            [np.rint(scaled).astype(np.int32)],
                            False,
                            traj_color,
                            2 if is_selected else 1,
                            cv2.LINE_AA,
                        )

            # 2. Draw yellow star for valid accepted targets.
            target = item.get("target")
            if target is not None and item.get("target_accepted"):
                pt = np.asarray(target, dtype=float)
                if pt.shape == (2,) and np.isfinite(pt).all():
                    u_orig, v_orig = float(pt[0]), float(pt[1])
                    if 0.0 <= u_orig < w_orig and 0.0 <= v_orig < h_orig:
                        tx = int(round(u_orig * sx))
                        ty = int(round(v_orig * sy))
                        if is_selected:
                            _draw_yellow_star(canvas, (tx, ty), radius=self.cfg.star_radius_px)
                            drew_primary_star = True
                        else:
                            cv2.circle(canvas, (tx, ty), 5, COLOR_CANDIDATE_TRAJ, 2, cv2.LINE_AA)

                        label_parts: list[str] = []
                        if tid is not None:
                            label_parts.append(f"ID {tid}")
                        t_arr = item.get("time_to_target_sec")
                        if is_selected and isinstance(t_arr, (int, float)) and np.isfinite(t_arr):
                            label_parts.append(f"{t_arr:.2f}s")
                        if label_parts:
                            cv2.putText(
                                canvas,
                                " ".join(label_parts),
                                (tx + 10, max(14, ty - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.42,
                                COLOR_STAR_FILL if is_selected else COLOR_CANDIDATE_TRAJ,
                                1,
                                cv2.LINE_AA,
                            )

        return drew_primary_star

    def _draw_committed_target_fallback(
        self,
        canvas: np.ndarray,
        cam_idx: int,
        cam_name: str,
        status: dict[str, Any] | None,
        w_orig: int,
        h_orig: int,
        sx: float,
        sy: float,
    ) -> None:
        """Draw the committed IBVS target star when ACTIVE is holding past live predictions."""
        if status is None or status.get("phase") != "ACTIVE":
            return
        active_cams = status.get("active_cameras") or ()
        if cam_name not in active_cams:
            return
        target_vec = status.get("target_pixels")
        if not isinstance(target_vec, list) or len(target_vec) != 4:
            return

        u_val, v_val = target_vec[2 * cam_idx], target_vec[2 * cam_idx + 1]
        if u_val is None or v_val is None:
            return
        u_orig, v_orig = float(u_val), float(v_val)
        if not (np.isfinite(u_orig) and np.isfinite(v_orig)):
            return
        if not (0.0 <= u_orig < w_orig and 0.0 <= v_orig < h_orig):
            return

        tx, ty = int(round(u_orig * sx)), int(round(v_orig * sy))
        _draw_yellow_star(
            canvas,
            (tx, ty),
            radius=self.cfg.star_radius_px,
            fill_color=COLOR_COMMITTED_TARGET,
        )
        cv2.putText(
            canvas,
            "HOLD",
            (tx + 10, max(14, ty - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            COLOR_COMMITTED_TARGET,
            1,
            cv2.LINE_AA,
        )

    def _draw_camera_panel(
        self,
        frame: np.ndarray,
        cam_idx: int,
        cam_name: str,
        tracking: dict[str, Any] | None,
        pred: CameraPredictionOverlay | None,
        status: dict[str, Any] | None,
        now_mono: float,
    ) -> np.ndarray:
        """Build one annotated 640x360 stereo camera panel."""
        h_orig, w_orig = frame.shape[:2]
        sx = PANEL_W / max(w_orig, 1)
        sy = IMG_H / max(h_orig, 1)
        canvas = cv2.resize(frame, (PANEL_W, IMG_H), interpolation=cv2.INTER_AREA)

        racket_u: float | None = None
        if tracking and isinstance(tracking.get(cam_name), dict):
            racket_u = self._draw_tracking_overlay(canvas, tracking[cam_name], sx, sy)

        drew_star = self._draw_prediction_overlay(
            canvas, pred, w_orig, h_orig, sx, sy, racket_u, now_mono
        )
        if not drew_star:
            self._draw_committed_target_fallback(
                canvas, cam_idx, cam_name, status, w_orig, h_orig, sx, sy
            )

        # Top-left camera badge with active IBVS highlight.
        is_active_cam = bool(
            status is not None
            and status.get("phase") == "ACTIVE"
            and cam_name in (status.get("active_cameras") or ())
        )
        badge = f"{cam_name.upper()} [ACTIVE]" if is_active_cam else cam_name.upper()
        badge_color = (0, 255, 120) if is_active_cam else (255, 255, 255)
        cv2.putText(
            canvas,
            badge,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            badge_color,
            2,
            cv2.LINE_AA,
        )
        return canvas

    # -------------------------------------------------------------------------
    # Strip-Chart Plots (Blend Weights & Joint Velocities)
    # -------------------------------------------------------------------------

    def _draw_weight_plot(
        self, canvas: np.ndarray, top: int, status: dict[str, Any] | None
    ) -> None:
        """Render rolling strip-chart for w_ibvs, w_il, w_time, and EE motion similarity."""
        cv2.rectangle(canvas, (0, top), (DASH_W - 1, top + WEIGHT_PLOT_H - 1), (22, 22, 22), -1)

        hud = "Blend Weights [0..1] | IBVS(red) IL(cyan) Time(yellow) EE_Sim(green)"
        if status is not None:
            mode = status.get("control_mode", "N/A")
            phase = status.get("phase", "N/A")
            arr = status.get("arrival_time_sec")
            arr_s = f"{arr:.2f}s" if isinstance(arr, (int, float)) else "--"
            err = status.get("error_px")
            err_s = f"{err:.1f}px" if isinstance(err, (int, float)) else "--"
            j_upd = status.get("online_jacobian_updates", 0)
            hud = (
                f"{phase}/{mode} | w_ibvs={status.get('w_ibvs', 0.0):.2f} "
                f"w_il={status.get('w_il', 0.0):.2f} sim={status.get('motion_similarity', 0.0):.2f} "
                f"t_arr={arr_s} err={err_s} | J_upd={j_upd}"
            )
        cv2.putText(
            canvas,
            hud,
            (12, top + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        y0 = top + WEIGHT_PLOT_H - 16
        y1 = top + 36
        span = max(1, y0 - y1)
        for frac in (0.0, 0.5, 1.0):
            gy = int(round(y0 - frac * span))
            cv2.line(canvas, (0, gy), (DASH_W - 1, gy), (55, 55, 55), 1)

        n = len(self._weight_history)
        if n < 2:
            return

        series_specs = (
            (0, (60, 80, 255), 2),   # w_ibvs (red-orange)
            (1, (255, 220, 60), 2),  # w_il (cyan)
            (2, (0, 220, 255), 1),   # w_time (yellow)
            (3, (60, 230, 80), 1),   # motion_similarity (green)
        )
        for idx in range(1, n):
            x0 = int((idx - 1) * (DASH_W - 1) / (n - 1))
            x1 = int(idx * (DASH_W - 1) / (n - 1))
            prev_vals = self._weight_history[idx - 1]
            curr_vals = self._weight_history[idx]
            for col, color, thickness in series_specs:
                py0 = int(round(y0 - np.clip(prev_vals[col], 0.0, 1.0) * span))
                py1 = int(round(y0 - np.clip(curr_vals[col], 0.0, 1.0) * span))
                cv2.line(canvas, (x0, py0), (x1, py1), color, thickness, cv2.LINE_AA)

    def _draw_velocity_plot(self, canvas: np.ndarray, top: int) -> None:
        """Render rolling strip-chart: thin IL raw velocities vs bold commanded velocities."""
        cv2.rectangle(canvas, (0, top), (DASH_W - 1, top + VEL_PLOT_H - 1), (18, 18, 18), -1)
        cv2.putText(
            canvas,
            "Joint Velocities [rad/s] | thin=learned_qdot_raw, bold=robot_qdot_cmd",
            (12, top + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        center_y = top + VEL_PLOT_H // 2 + 10
        cv2.line(canvas, (0, center_y), (DASH_W - 1, center_y), (60, 60, 60), 1)

        n = min(len(self._cmd_history), len(self._il_history))
        if n < 2:
            return

        scale = 32.0  # pixels per rad/s
        y_min = top + 30
        y_max = top + VEL_PLOT_H - 4

        for j in range(6):
            color = JOINT_COLORS[j]
            for idx in range(1, n):
                x0 = int((idx - 1) * (DASH_W - 1) / (n - 1))
                x1 = int(idx * (DASH_W - 1) / (n - 1))
                il_y0 = int(np.clip(center_y - round(self._il_history[idx - 1][j] * scale), y_min, y_max))
                il_y1 = int(np.clip(center_y - round(self._il_history[idx][j] * scale), y_min, y_max))
                cmd_y0 = int(np.clip(center_y - round(self._cmd_history[idx - 1][j] * scale), y_min, y_max))
                cmd_y1 = int(np.clip(center_y - round(self._cmd_history[idx][j] * scale), y_min, y_max))
                cv2.line(canvas, (x0, il_y0), (x1, il_y1), color, 1, cv2.LINE_AA)
                cv2.line(canvas, (x0, cmd_y0), (x1, cmd_y1), color, 2, cv2.LINE_AA)

    # -------------------------------------------------------------------------
    # Dashboard Compositor & Video Recording
    # -------------------------------------------------------------------------

    def _open_video_writer(self) -> None:
        if self._writer is not None and self._writer.isOpened():
            return
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(self.cfg.video_path),
            fourcc,
            float(self.cfg.dashboard_fps),
            (DASH_W, DASH_H),
            True,
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open blend dashboard VideoWriter: {self.cfg.video_path}")
        self._writer = writer

    def _render_dashboard(self) -> None:
        with self._lock:
            img_msg = self._latest_images
            img_rx_ns = self._latest_image_rx_ns
            tracking = self._latest_tracking
            predictions = dict(self._camera_predictions)
            status = self._latest_status
            cmd = self._latest_cmd.copy()
            il = self._latest_il.copy()
            have_cmd = self._have_cmd
            have_il = self._have_il

        if img_msg is None:
            return
        age_sec = (self.get_clock().now().nanoseconds - img_rx_ns) * 1.0e-9
        if age_sec < 0.0 or age_sec > self.cfg.image_timeout_sec:
            return

        now_mono = monotonic()
        try:
            cam1_bgr = _to_bgr(self._bridge, img_msg.image1)
            cam2_bgr = _to_bgr(self._bridge, img_msg.image2)

            left_panel = self._draw_camera_panel(
                cam1_bgr, 0, "cam1", tracking, predictions.get("cam1"), status, now_mono
            )
            right_panel = self._draw_camera_panel(
                cam2_bgr, 1, "cam2", tracking, predictions.get("cam2"), status, now_mono
            )

            dashboard = np.zeros((DASH_H, DASH_W, 3), dtype=np.uint8)
            dashboard[0:IMG_H, 0:PANEL_W] = left_panel
            dashboard[0:IMG_H, PANEL_W:DASH_W] = right_panel

            if status is not None:
                self._weight_history.append((
                    float(status.get("w_ibvs") or 0.0),
                    float(status.get("w_il") or 0.0),
                    float(status.get("w_time") or 0.0),
                    float(status.get("motion_similarity") or 0.0),
                ))
            else:
                self._weight_history.append((0.0, 0.0, 0.0, 0.0))

            self._cmd_history.append(cmd if have_cmd else np.zeros(6, dtype=float))
            self._il_history.append(il if have_il else np.zeros(6, dtype=float))

            self._draw_weight_plot(dashboard, IMG_H, status)
            self._draw_velocity_plot(dashboard, IMG_H + WEIGHT_PLOT_H)

            if self.cfg.record_video:
                self._open_video_writer()
                assert self._writer is not None
                self._writer.write(dashboard)

            if self._show_window:
                try:
                    cv2.imshow("IBVS + IL Blend Dashboard", dashboard)
                    cv2.waitKey(1)
                except cv2.error as exc:
                    self.get_logger().error(
                        f"HighGUI failed; continuing CSV/MP4 without window: {exc}"
                    )
                    self._show_window = False
        except Exception as exc:
            self.get_logger().warning(f"Blend dashboard render error: {exc}")

    # -------------------------------------------------------------------------
    # Shutdown
    # -------------------------------------------------------------------------

    def destroy_node(self) -> bool:
        if self._writer is not None and self._writer.isOpened():
            self._writer.release()
        if self._show_window and self._highgui_available:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        self._csv.close_all()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node: BlendDisplayNode | None = None
    try:
        node = BlendDisplayNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()