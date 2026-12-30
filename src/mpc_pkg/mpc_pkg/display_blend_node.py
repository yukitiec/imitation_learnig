"""Timestamped telemetry logger and dashboard video recorder for IBVS + IL blending.

Succeeds ``display_hit_node.py`` and replaces ``cam_pkg``'s display/logger nodes
during blended hitting runs so ``cam_pkg/launch/camera_pipeline.launch.py`` does
not need to be launched or modified.

Persists inside ``runtime.output_root`` (or a timestamped subfolder if enabled):
  - ``blend_diagnostics.csv``    : ``/ibvs_blend/control_status`` (phases, modes,
                                   w_ibvs/w_il/w_time, EE similarity, arrival time,
                                   pixel errors, online Jacobian update counts)
  - ``joint_transition.csv``     : ``/q_robot`` canonical 6-DOF joint angles & velocities
  - ``ee_pose_transition.csv``   : ``/robot_ee_pose`` Cartesian end-effector pose
  - ``ee_twist_transition.csv``  : ``/robot_ee_twist`` Cartesian end-effector twist
  - ``wrench_transition.csv``    : ``/ur_ft`` 6D force/torque measurements
  - ``qdot_cmd_transition.csv``  : ``/robot_qdot_cmd`` final safety-filtered command
  - ``learned_qdot_raw.csv``     : ``/learned_qdot_raw`` Imitation Learning raw velocity
  - ``ibvs_qdot_raw.csv``        : ``/ibvs_qdot_raw`` IBVS raw velocity (active target only)
  - ``blend_dashboard.mp4``      : Stereo camera overlays (racket, ball, parabola,
                                   target, HUD) + blending weight strip-chart +
                                   joint velocity comparison plot

This node is strictly read-only and never commands robot motion.
"""
from __future__ import annotations

from collections import deque
import csv
from datetime import datetime
import json
from pathlib import Path
from threading import Lock
import time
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

JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Dashboard layout geometry
DASH_W = 1280
IMG_H = 360
WEIGHT_PLOT_H = 220
VEL_PLOT_H = 240
DASH_H = IMG_H + WEIGHT_PLOT_H + VEL_PLOT_H

JOINT_COLORS = (
    (0, 0, 255),
    (0, 255, 0),
    (255, 128, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
)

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


def _pair_error_px(point_u: Any, point_v: Any, target_u: Any, target_v: Any) -> float | None:
    vals = (point_u, point_v, target_u, target_v)
    if any(v is None for v in vals):
        return None
    arr = np.asarray(vals, dtype=float)
    if not np.isfinite(arr).all():
        return None
    return float(np.hypot(arr[2] - arr[0], arr[3] - arr[1]))


def _to_bgr(bridge: CvBridge, image_msg: Any) -> np.ndarray:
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


class BlendDisplayNode(Node):
    """Logs hybrid IBVS+IL telemetry CSVs and renders a live/saved blend dashboard MP4."""

    def __init__(self) -> None:
        super().__init__("display_blend_node")

        config_path = Path(
            self.declare_parameter(
                "config_path", "/workspace/src/mpc_pkg/config/ibvs_blend.yaml"
            ).value
        )
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        rt_cfg = cfg.get("runtime", {})
        dash_cfg = cfg.get("blend_dashboard", {})
        il_cfg = cfg.get("learning_input", {})

        base_root = Path(rt_cfg.get("output_root", "/workspace/outputs/ibvs_blend_runtime"))
        if bool(dash_cfg.get("create_timestamped_run_dir", False)):
            stamp_str = datetime.now().strftime("run_%Y%m%d_%H%M%S")
            self.root = base_root / stamp_str
        else:
            self.root = base_root
        self.root.mkdir(parents=True, exist_ok=True)

        self.record_video = bool(dash_cfg.get("record_video", rt_cfg.get("record_video", True)))
        self.video_path = self.root / str(dash_cfg.get("video_filename", "blend_dashboard.mp4"))
        self.dashboard_fps = max(1, int(dash_cfg.get("dashboard_fps", rt_cfg.get("dashboard_fps", 15))))
        self.history_limit = max(20, int(dash_cfg.get("history_samples", 300)))
        self.show_window = bool(dash_cfg.get("show_window", cfg.get("show_img", False)))
        self.image_timeout_sec = float(dash_cfg.get("image_timeout_sec", 0.5))

        self._bridge = CvBridge()
        self._lock = Lock()
        self._handles: list[Any] = []
        self._writer: cv2.VideoWriter | None = None

        # --- CSV Writers ---
        self.diag_log = self._open_csv("blend_diagnostics.csv", BLEND_DIAGNOSTIC_FIELDS)
        self.joint_log = self._open_csv("joint_transition.csv", JOINT_FIELDS)
        self.pose_log = self._open_csv("ee_pose_transition.csv", POSE_FIELDS)
        self.twist_log = self._open_csv("ee_twist_transition.csv", TWIST_FIELDS)
        self.wrench_log = self._open_csv("wrench_transition.csv", WRENCH_FIELDS)
        self.qdot_cmd_log = self._open_csv("qdot_cmd_transition.csv", QDOT_CMD_FIELDS)
        self.il_raw_log = self._open_csv("learned_qdot_raw.csv", LEARNED_QDOT_FIELDS)
        self.ibvs_raw_log = self._open_csv("ibvs_qdot_raw.csv", IBVS_QDOT_FIELDS)

        # --- Dashboard Render State (protected by _lock) ---
        self._latest_images: SynchronizedImages | None = None
        self._latest_image_rx_ns: int = 0
        self._latest_tracking: dict[str, Any] | None = None
        self._latest_prediction: dict[str, Any] | None = None
        self._latest_status: dict[str, Any] | None = None
        self._latest_cmd = np.zeros(6, dtype=float)
        self._latest_il = np.zeros(6, dtype=float)
        self._latest_ibvs = np.zeros(6, dtype=float)
        self._have_cmd = False
        self._have_il = False
        self._have_ibvs = False

        # Rolling plot histories (accessed only on render timer)
        self._weight_history: deque[tuple[float, float, float, float]] = deque(
            maxlen=self.history_limit
        )
        self._cmd_history: deque[np.ndarray] = deque(maxlen=self.history_limit)
        self._il_history: deque[np.ndarray] = deque(maxlen=self.history_limit)

        # --- Subscriptions ---
        # Match cam_publish_node BEST_EFFORT QoS with depth=2 to avoid camera backpressure.
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self.create_subscription(
            SynchronizedImages,
            rt_cfg.get("input_topic", "/camera/synchronized_images"),
            self.on_images,
            image_qos,
        )
        self.create_subscription(
            String,
            rt_cfg.get("tracking_topic", "/ibvs/tracking_json"),
            self.on_tracking,
            qos_profile_sensor_data,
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
            Float64MultiArray,
            il_cfg.get("topic", "/learned_qdot_raw"),
            self.on_learned_qdot,
            10,
        )
        self.create_subscription(
            Float64MultiArray, "/ibvs_qdot_raw", self.on_ibvs_qdot, 10
        )

        # Periodic CSV flush & bounded-rate dashboard rendering.
        self.flush_timer = self.create_timer(0.5, self._flush_all)
        if self.record_video or self.show_window:
            self.render_timer = self.create_timer(
                1.0 / float(self.dashboard_fps), self._render_dashboard
            )

        self.get_logger().info(
            f"BlendDisplayNode active | dir={self.root} | "
            f"record_video={self.record_video} ({self.video_path.name} @ {self.dashboard_fps} Hz) | "
            f"show_window={self.show_window}"
        )

    # -------------------------------------------------------------------------
    # CSV Utilities
    # -------------------------------------------------------------------------

    def _open_csv(self, filename: str, fieldnames: list[str]) -> csv.DictWriter:
        handle = (self.root / filename).open("w", newline="", encoding="utf-8")
        self._handles.append(handle)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        return writer

    def _flush_all(self) -> None:
        for handle in self._handles:
            if not handle.closed:
                handle.flush()

    @staticmethod
    def _stamp_ns(msg: Any) -> int:
        return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

    # -------------------------------------------------------------------------
    # Subscriptions
    # -------------------------------------------------------------------------

    def on_images(self, msg: SynchronizedImages) -> None:
        with self._lock:
            self._latest_images = msg
            self._latest_image_rx_ns = self.get_clock().now().nanoseconds

    def on_tracking(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            with self._lock:
                self._latest_tracking = parsed
        except (ValueError, TypeError):
            pass

    def on_prediction(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            with self._lock:
                self._latest_prediction = parsed
        except (ValueError, TypeError):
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

        row = {"stamp_ns": self._stamp_ns(msg), "receive_ns": time.time_ns()}
        row.update({f"q{i + 1}_rad": q[i] for i in range(6)})
        row.update({f"qd{i + 1}_rad_s": qd[i] for i in range(6)})
        self.joint_log.writerow(row)

    def on_pose(self, msg: PoseStamped) -> None:
        p, o = msg.pose.position, msg.pose.orientation
        values = [p.x, p.y, p.z, o.w, o.x, o.y, o.z]
        if not np.isfinite(values).all():
            return
        row = dict(zip(("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"), values))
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
        row = dict(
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
        row = dict(zip(("fx_N", "fy_N", "fz_N", "tx_Nm", "ty_Nm", "tz_Nm"), vals))
        row["receive_ns"] = time.time_ns()
        self.wrench_log.writerow(row)

    def on_qdot_cmd(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 6:
            return
        cmd = [float(v) for v in msg.data]
        if not np.isfinite(cmd).all():
            return
        row = {"receive_ns": time.time_ns()}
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
        row = {"receive_ns": time.time_ns()}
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
        row = {"receive_ns": time.time_ns()}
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
    # Dashboard Rendering & Video Saving
    # -------------------------------------------------------------------------

    def _draw_camera_overlay(
        self,
        frame: np.ndarray,
        cam_name: str,
        tracking: dict[str, Any] | None,
        prediction: dict[str, Any] | None,
    ) -> np.ndarray:
        """Annotate raw camera frame with racket marker, ball tracks, and target crosshair."""
        h_orig, w_orig = frame.shape[:2]
        panel_w = DASH_W // 2
        sx = panel_w / max(w_orig, 1)
        sy = IMG_H / max(h_orig, 1)
        canvas = cv2.resize(frame, (panel_w, IMG_H), interpolation=cv2.INTER_AREA)

        if tracking and cam_name in tracking:
            cam_tr = tracking[cam_name]
            racket = cam_tr.get("racket", {})
            if racket.get("found") and racket.get("x") is not None and racket.get("y") is not None:
                rx, ry = int(round(racket["x"] * sx)), int(round(racket["y"] * sy))
                cv2.circle(canvas, (rx, ry), 8, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(
                    canvas, "R", (rx + 10, ry - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
                )

            tracks = cam_tr.get("tracks") or []
            for tr in tracks:
                if tr.get("x") is not None and tr.get("y") is not None:
                    bx, by = int(round(tr["x"] * sx)), int(round(tr["y"] * sy))
                    cv2.circle(canvas, (bx, by), 6, (0, 255, 255), 2, cv2.LINE_AA)
            if not tracks:
                ball = cam_tr.get("ball", {})
                if ball.get("found") and ball.get("x") is not None and ball.get("y") is not None:
                    bx, by = int(round(ball["x"] * sx)), int(round(ball["y"] * sy))
                    cv2.circle(canvas, (bx, by), 6, (0, 255, 255), 2, cv2.LINE_AA)

        if prediction and cam_name in (prediction.get("cameras") or {}):
            cam_pr = prediction["cameras"][cam_name]
            target = cam_pr.get("target")
            if target is not None and len(target) == 2:
                tx, ty = int(round(target[0] * sx)), int(round(target[1] * sy))
                color = (0, 80, 255) if cam_pr.get("target_accepted") else (120, 120, 255)
                cv2.drawMarker(
                    canvas, (tx, ty), color, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA
                )

        cv2.putText(
            canvas, cam_name.upper(), (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
        )
        return canvas

    def _draw_weight_plot(self, canvas: np.ndarray, top: int, status: dict[str, Any] | None) -> None:
        """Render rolling strip-chart for w_ibvs, w_il, w_time, and EE motion similarity."""
        cv2.rectangle(canvas, (0, top), (DASH_W - 1, top + WEIGHT_PLOT_H - 1), (22, 22, 22), -1)
        hud = "Blend Weights [0..1] | IBVS(red) IL(cyan) Time(yellow) EE_Sim(green)"
        if status is not None:
            mode = status.get("control_mode", "N/A")
            phase = status.get("phase", "N/A")
            arr = status.get("arrival_time_sec")
            arr_s = f"{arr:.2f}s" if isinstance(arr, (int, float)) else "--"
            j_upd = status.get("online_jacobian_updates", 0)
            hud = (
                f"{phase}/{mode} | w_ibvs={status.get('w_ibvs', 0.0):.2f} "
                f"w_il={status.get('w_il', 0.0):.2f} sim={status.get('motion_similarity', 0.0):.2f} "
                f"t_arr={arr_s} | J_upd={j_upd}"
            )
        cv2.putText(
            canvas, hud, (12, top + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA,
        )

        # Horizontal reference grid at 0.0, 0.5, 1.0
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
            (0, (60, 80, 255), 2),   # w_ibvs (red/orange)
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
            canvas, "Joint Velocities [rad/s] | thin=learned_qdot_raw, bold=robot_qdot_cmd",
            (12, top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA,
        )
        center_y = top + VEL_PLOT_H // 2 + 10
        cv2.line(canvas, (0, center_y), (DASH_W - 1, center_y), (60, 60, 60), 1)

        scale = 32.0  # pixels per rad/s
        n_cmd = len(self._cmd_history)
        n_il = len(self._il_history)
        n = min(n_cmd, n_il)
        if n < 2:
            return

        for j in range(6):
            color = JOINT_COLORS[j]
            for idx in range(1, n):
                x0 = int((idx - 1) * (DASH_W - 1) / (n - 1))
                x1 = int(idx * (DASH_W - 1) / (n - 1))
                il_y0 = int(np.clip(center_y - round(self._il_history[idx - 1][j] * scale), top + 30, top + VEL_PLOT_H - 4))
                il_y1 = int(np.clip(center_y - round(self._il_history[idx][j] * scale), top + 30, top + VEL_PLOT_H - 4))
                cmd_y0 = int(np.clip(center_y - round(self._cmd_history[idx - 1][j] * scale), top + 30, top + VEL_PLOT_H - 4))
                cmd_y1 = int(np.clip(center_y - round(self._cmd_history[idx][j] * scale), top + 30, top + VEL_PLOT_H - 4))
                cv2.line(canvas, (x0, il_y0), (x1, il_y1), color, 1, cv2.LINE_AA)
                cv2.line(canvas, (x0, cmd_y0), (x1, cmd_y1), color, 2, cv2.LINE_AA)

    def _open_video_writer(self) -> None:
        if self._writer is not None and self._writer.isOpened():
            return
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(self.video_path), fourcc, float(self.dashboard_fps), (DASH_W, DASH_H), True
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open blend dashboard VideoWriter: {self.video_path}")
        self._writer = writer

    def _render_dashboard(self) -> None:
        with self._lock:
            img_msg = self._latest_images
            img_rx_ns = self._latest_image_rx_ns
            tracking = self._latest_tracking
            prediction = self._latest_prediction
            status = self._latest_status
            cmd = self._latest_cmd.copy()
            il = self._latest_il.copy()
            have_cmd = self._have_cmd
            have_il = self._have_il

        if img_msg is None:
            return
        age_sec = (self.get_clock().now().nanoseconds - img_rx_ns) * 1.0e-9
        if age_sec < 0.0 or age_sec > self.image_timeout_sec:
            return

        try:
            cam1_bgr = _to_bgr(self._bridge, img_msg.image1)
            cam2_bgr = _to_bgr(self._bridge, img_msg.image2)

            left_panel = self._draw_camera_overlay(cam1_bgr, "cam1", tracking, prediction)
            right_panel = self._draw_camera_overlay(cam2_bgr, "cam2", tracking, prediction)

            dashboard = np.zeros((DASH_H, DASH_W, 3), dtype=np.uint8)
            dashboard[0:IMG_H, 0 : DASH_W // 2] = left_panel
            dashboard[0:IMG_H, DASH_W // 2 : DASH_W] = right_panel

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

            if self.record_video:
                self._open_video_writer()
                assert self._writer is not None
                self._writer.write(dashboard)

            if self.show_window:
                cv2.imshow("IBVS + IL Blend Dashboard", dashboard)
                cv2.waitKey(1)
        except Exception as exc:
            self.get_logger().warning(f"Blend dashboard render error: {exc}")

    def destroy_node(self) -> bool:
        if self._writer is not None and self._writer.isOpened():
            self._writer.release()
        if self.show_window:
            cv2.destroyAllWindows()
        for handle in self._handles:
            if not handle.closed:
                handle.flush()
                handle.close()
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