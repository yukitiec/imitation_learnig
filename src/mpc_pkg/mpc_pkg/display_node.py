"""IBVS tracking dashboard, trajectory overlay, and timestamped CSV logger.

Logs synchronized ball/racket tracking (`tracking.csv`), adaptive trajectory
predictions (`adaptive_prediction.csv`), and an annotated dashboard video
(`tracking_dashboard.mp4`).

Optionally logs robot telemetry (`joint_transition.csv`, `ee_pose_transition.csv`,
`qdot_cmd_transition.csv`) when `log_robot_telemetry:=true` (disabled by default
to avoid file collisions when paired with `display_hit_node` or
`display_target_reach_node`). Never commands robot motion.
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import rclpy
import yaml
from cam_pkg.msg import SynchronizedImages
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

CAMERAS = ("cam1", "cam2")
JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Preserve original tracking CSV schema for backward compatibility.
TRACKING_FIELDS = [
    "stamp_ns",
    "frame_index",
    "camera",
    "object",
    "found",
    "x",
    "y",
    "score",
    "marker_id",
    "marker_side",
    "reference_valid",
    "processing_ms",
    "sync_error_sec",
    "method",
    "used_sides",
    "visible_sides",
    "rejected_reason",
]

PREDICTION_FIELDS = [
    "stamp_ns",
    "frame_index",
    "camera",
    "model_kind",
    "samples",
    "coefficients",
    "origin",
    "scale",
    "target_x",
    "target_y",
    "target_accepted",
    "time_to_target_sec",
    "rejection_reason",
    "track_id",
    "selected",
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
QDOT_CMD_FIELDS = ["receive_ns"] + [f"qdot_cmd{i + 1}_rad_s" for i in range(6)]


class DisplayNode(Node):
    def __init__(self):
        super().__init__("ibvs_display_node")

        config_path = Path(
            self.declare_parameter(
                "config_path", "/workspace/src/mpc_pkg/config/ibvs.yaml"
            ).value
        )
        # Keep False by default so display_hit_node / display_target_reach_node
        # exclusively own joint_transition.csv and ee_pose_transition.csv.
        self.log_robot_telemetry = bool(
            self.declare_parameter("log_robot_telemetry", False).value
        )

        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.rt = cfg["runtime"]
        self.debug = cfg.get("debug_overlay", {})
        self.axis_length = max(4, int(self.debug.get("axis_length_px", 25)))
        self.show = bool(cfg.get("show_img", False))
        self.root = Path(self.rt["output_root"])
        self.root.mkdir(parents=True, exist_ok=True)

        # Open CSV loggers
        self._handles: list = []
        self.track_file, self.track_csv = self._open_csv("tracking.csv", TRACKING_FIELDS)
        self.pred_file, self.pred_csv = self._open_csv(
            "adaptive_prediction.csv", PREDICTION_FIELDS
        )
        self.joint_csv = None
        self.pose_csv = None
        self.qdot_cmd_csv = None
        if self.log_robot_telemetry:
            _, self.joint_csv = self._open_csv("joint_transition.csv", JOINT_FIELDS)
            _, self.pose_csv = self._open_csv("ee_pose_transition.csv", POSE_FIELDS)
            _, self.qdot_cmd_csv = self._open_csv("qdot_cmd_transition.csv", QDOT_CMD_FIELDS)

        # Runtime state
        self.bridge = CvBridge()
        self.images: dict[int, list[np.ndarray]] = {}
        self.writer: cv2.VideoWriter | None = None
        self.predictions: dict[str, dict] = {}
        self.overlay_max_age_sec = 2.0
        self.latest_hit_status: dict | None = None
        self.latest_hit_status_mono = 0.0

        # Verify OpenCV HighGUI support before attempting live display
        gui_lines = [
            line.strip()
            for line in cv2.getBuildInformation().splitlines()
            if line.strip().startswith("GUI:")
        ]
        self.highgui_available = bool(gui_lines) and not any(
            "NONE" in line for line in gui_lines
        )
        self.get_logger().info(
            f"OpenCV: {cv2.__file__} | {gui_lines} | DISPLAY={os.environ.get('DISPLAY', 'unset')}"
        )
        if self.show and (not self.highgui_available or not os.environ.get("DISPLAY")):
            self.get_logger().error(
                "show_img=true but OpenCV HighGUI or DISPLAY is unavailable. "
                "Disabling live window; CSV and MP4 recording remain enabled."
            )
            self.show = False

        # Core vision/prediction subscriptions
        self.sub_img = self.create_subscription(
            SynchronizedImages,
            self.rt["input_topic"],
            self.on_images,
            qos_profile_sensor_data,
        )
        self.sub_track = self.create_subscription(
            String,
            self.rt["tracking_topic"],
            self.on_tracking,
            qos_profile_sensor_data,
        )
        self.sub_prediction = self.create_subscription(
            String, "/ibvs/adaptive_prediction", self.on_prediction, 10
        )
        # Read-only status HUD overlay for hitting experiments
        self.sub_hit_status = self.create_subscription(
            String, "/ibvs_hit/control_status", self.on_hit_status, 10
        )

        # Optional standalone robot telemetry logging
        if self.log_robot_telemetry:
            self.sub_joint = self.create_subscription(
                JointState, "/q_robot", self.on_joint, qos_profile_sensor_data
            )
            self.sub_pose = self.create_subscription(
                PoseStamped, "/robot_ee_pose", self.on_pose, 10
            )
            self.sub_qdot_cmd = self.create_subscription(
                Float64MultiArray, "/robot_qdot_cmd", self.on_qdot_cmd, 10
            )

        self.flush_timer = self.create_timer(0.5, self._flush_all)
        self.get_logger().info(
            f"IBVS display ready | output={self.root} | show={self.show} | "
            f"log_robot_telemetry={self.log_robot_telemetry}"
        )

    # -------------------------------------------------------------------------
    # CSV & Timestamp Helpers
    # -------------------------------------------------------------------------

    def _open_csv(self, filename: str, fieldnames: list[str]):
        handle = (self.root / filename).open("w", newline="", encoding="utf-8")
        self._handles.append(handle)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        return handle, writer

    def _flush_all(self) -> None:
        for handle in self._handles:
            if not handle.closed:
                handle.flush()

    @staticmethod
    def _msg_stamp_ns(msg) -> int:
        return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

    # -------------------------------------------------------------------------
    # Optional Robot Telemetry Callbacks
    # -------------------------------------------------------------------------

    def on_joint(self, msg: JointState) -> None:
        if self.joint_csv is None or len(msg.position) != 6:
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

        row = {"stamp_ns": self._msg_stamp_ns(msg), "receive_ns": time.time_ns()}
        row.update({f"q{i + 1}_rad": q[i] for i in range(6)})
        row.update({f"qd{i + 1}_rad_s": qd[i] for i in range(6)})
        self.joint_csv.writerow(row)

    def on_pose(self, msg: PoseStamped) -> None:
        if self.pose_csv is None:
            return
        p, o = msg.pose.position, msg.pose.orientation
        values = [p.x, p.y, p.z, o.w, o.x, o.y, o.z]
        if not np.isfinite(values).all():
            return
        row = dict(zip(("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"), values))
        row.update(
            stamp_ns=self._msg_stamp_ns(msg),
            receive_ns=time.time_ns(),
            frame_id=msg.header.frame_id,
        )
        self.pose_csv.writerow(row)

    def on_qdot_cmd(self, msg: Float64MultiArray) -> None:
        if self.qdot_cmd_csv is None or len(msg.data) != 6:
            return
        cmd = [float(v) for v in msg.data]
        if not np.isfinite(cmd).all():
            return
        row = {"receive_ns": time.time_ns()}
        row.update({f"qdot_cmd{i + 1}_rad_s": cmd[i] for i in range(6)})
        self.qdot_cmd_csv.writerow(row)

    def on_hit_status(self, msg: String) -> None:
        try:
            self.latest_hit_status = json.loads(msg.data)
            self.latest_hit_status_mono = monotonic()
        except ValueError:
            pass

    # -------------------------------------------------------------------------
    # Vision & Prediction Callbacks
    # -------------------------------------------------------------------------

    def on_images(self, msg: SynchronizedImages) -> None:
        if self.rt.get("require_ximea", True) and msg.source != "ximea":
            return
        idx = int(msg.frame_index)
        try:
            self.images[idx] = [
                self.bridge.imgmsg_to_cv2(image, desired_encoding="bgr8")
                for image in (msg.image1, msg.image2)
            ]
            while len(self.images) > 8:
                self.images.pop(next(iter(self.images)))
        except Exception as exc:
            self.get_logger().warning(f"Image conversion error: {exc}")

    def on_prediction(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            stamp = int(data["stamp_ns"])
            received = monotonic()

            for camera in CAMERAS:
                item = data.get("cameras", {}).get(camera, {})
                previous = self.predictions.get(camera)
                if previous and stamp < previous["stamp_ns"]:
                    continue

                tracks = item.get("tracks")
                if tracks is None:
                    tracks = [{
                        "track_id": None,
                        "model": item.get("model"),
                        "target": item.get("target"),
                        "target_accepted": item.get("target_accepted", False),
                        "time_to_target_sec": item.get("time_to_target_sec"),
                        "rejection_reason": item.get("rejection_reason"),
                    }]

                selected = item.get("selected_track_id")
                self.predictions[camera] = {
                    "stamp_ns": stamp,
                    "received": received,
                    "tracks": tracks,
                    "selected_track_id": selected,
                }

                for track in tracks:
                    model = track.get("model")
                    target = track.get("target")
                    self.pred_csv.writerow({
                        "stamp_ns": stamp,
                        "frame_index": data.get("frame_index"),
                        "camera": camera,
                        "track_id": track.get("track_id"),
                        "selected": int(
                            selected is not None and track.get("track_id") == selected
                        ),
                        "model_kind": model.get("kind") if model else None,
                        "samples": model.get("samples") if model else None,
                        "coefficients": json.dumps(model.get("coefficients")) if model else None,
                        "origin": json.dumps(model.get("origin")) if model else None,
                        "scale": json.dumps(model.get("scale")) if model else None,
                        "target_x": target[0] if target is not None else None,
                        "target_y": target[1] if target is not None else None,
                        "target_accepted": int(bool(track.get("target_accepted"))),
                        "time_to_target_sec": track.get("time_to_target_sec"),
                        "rejection_reason": track.get("rejection_reason"),
                    })
            self.pred_file.flush()
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            self.get_logger().warning(f"Prediction log error: {exc}")

    def on_tracking(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            idx = int(data["frame_index"])
            stamp_ns = int(data["stamp_ns"])

            for camera in CAMERAS:
                result = data[camera]
                for obj_name in ("ball", "racket"):
                    obj = result[obj_name]
                    self.track_csv.writerow({
                        "stamp_ns": stamp_ns,
                        "frame_index": idx,
                        "camera": camera,
                        "object": obj_name,
                        "found": int(obj["found"]),
                        "x": obj["x"],
                        "y": obj["y"],
                        "score": obj.get("score"),
                        "marker_id": obj.get("marker_id"),
                        "marker_side": obj.get("side"),
                        "reference_valid": obj.get("reference_valid"),
                        "processing_ms": result["processing_ms"],
                        "sync_error_sec": data["sync_error_sec"],
                        "method": obj.get("method", ""),
                        "used_sides": "|".join(obj.get("used_sides", [])),
                        "visible_sides": "|".join(obj.get("visible_sides", [])),
                        "rejected_reason": obj.get("rejected_reason", ""),
                    })
            self.track_file.flush()

            frames = self.images.pop(idx, None)
            if frames is None:
                return

            self._render_dashboard(frames, data, stamp_ns)
        except Exception as exc:
            self.get_logger().error(f"Display error: {exc}")

    # -------------------------------------------------------------------------
    # Dashboard Rendering & Overlays
    # -------------------------------------------------------------------------

    @staticmethod
    def _sample_curve(
        model: dict,
        width: int,
        height: int,
        racket_u: float | None = None,
        n: int = 250,
        max_extrapolation_px: float = 400.0,
    ) -> list[np.ndarray]:
        """Sample a normalized fitted trajectory model into image pixel coordinates."""
        try:
            origin = np.asarray(model["origin"], dtype=float)
            scale = np.asarray(model["scale"], dtype=float)
            coeff = np.asarray(model["coefficients"], dtype=float)
            lo, hi = map(float, model["range_u"])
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

            if model["kind"] == "parabolic" and coeff.shape == (3,):
                u = np.linspace(u_min, u_max, n)
                x = (u - origin[0]) / scale[0]
                v = (coeff[0] * x * x + coeff[1] * x + coeff[2]) * scale[1] + origin[1]
                return [np.column_stack((u, v))]

            if model["kind"] == "conic" and coeff.shape == (6,):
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
                paths = []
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

    @staticmethod
    def _draw_star(frame: np.ndarray, center: tuple[int, int], radius: int = 12) -> None:
        angles = np.arange(10) * np.pi / 5.0 - np.pi / 2.0
        radii = np.where(np.arange(10) % 2 == 0, radius, radius * 0.45)
        vertices = np.column_stack(
            (center[0] + radii * np.cos(angles), center[1] + radii * np.sin(angles))
        )
        poly = np.rint(vertices).astype(np.int32)
        cv2.fillPoly(frame, [poly], (0, 255, 255))
        cv2.polylines(frame, [poly], True, (0, 100, 120), 1)

    def _draw_prediction(
        self, frame: np.ndarray, camera: str, frame_stamp: int, racket_u: float | None
    ) -> None:
        prediction = self.predictions.get(camera)
        if prediction is None:
            return
        age = monotonic() - prediction["received"]
        source_age = (frame_stamp - prediction["stamp_ns"]) * 1e-9
        if not (0.0 <= age <= self.overlay_max_age_sec and 0.0 <= source_age <= self.overlay_max_age_sec):
            return

        height, width = frame.shape[:2]
        selected = prediction.get("selected_track_id")
        for item in prediction.get("tracks", []):
            model = item.get("model")
            tid = item.get("track_id")
            is_selected = selected is not None and tid == selected
            color = (255, 0, 255) if is_selected else (255, 180, 0)

            if model:
                for path in self._sample_curve(model, width, height, racket_u=racket_u):
                    if len(path) < 2:
                        continue
                    finite = np.isfinite(path).all(axis=1)
                    inside = (
                        finite
                        & (path[:, 0] >= 0)
                        & (path[:, 0] < width)
                        & (path[:, 1] >= 0)
                        & (path[:, 1] < height)
                    )
                    indices = np.flatnonzero(inside)
                    for group in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1):
                        if len(group) >= 2:
                            cv2.polylines(
                                frame,
                                [np.rint(path[group]).astype(np.int32)],
                                False,
                                color,
                                2 if is_selected else 1,
                                cv2.LINE_AA,
                            )

            target = item.get("target")
            if target is not None and item.get("target_accepted"):
                point = np.asarray(target, dtype=float)
                if point.shape == (2,) and np.isfinite(point).all():
                    x, y = np.rint(point).astype(int)
                    if 0 <= x < width and 0 <= y < height:
                        if is_selected:
                            self._draw_star(frame, (x, y))
                        else:
                            cv2.circle(frame, (x, y), 5, (255, 180, 0), 2)
                        cv2.putText(
                            frame,
                            f"ID {tid}",
                            (x + 7, y - 7),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            color,
                            1,
                        )

    def _draw_racket_debug(self, frame: np.ndarray, racket: dict) -> None:
        """Overlay detected ArUco markers, local XY axes, and hitting center."""
        if not self.debug.get("enabled", True):
            return
        for marker in racket.get("markers", []):
            center = marker.get("center")
            corners = marker.get("corners")
            if center is None or corners is None:
                continue
            origin = tuple(int(round(v)) for v in center)
            pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
            cv2.polylines(frame, [np.rint(pts).astype(np.int32)], True, (255, 180, 0), 1)

            if self.debug.get("marker_centers", True):
                cv2.circle(frame, origin, 3, (255, 255, 0), -1)
                label = (
                    f"{marker.get('side', '?')}:{marker.get('marker_id', '?')} "
                    f"({origin[0]},{origin[1]})"
                )
                cv2.putText(
                    frame,
                    label,
                    (origin[0] + 5, origin[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    (255, 255, 0),
                    1,
                )

            if self.debug.get("marker_axes", True):
                ex = np.asarray(marker.get("axis_x", []), dtype=float)
                ey = np.asarray(marker.get("axis_y", []), dtype=float)
                if ex.shape != (2,) or ey.shape != (2,):
                    ex = (pts[1] + pts[2] - pts[0] - pts[3]) / 2.0
                    ey = (pts[0] + pts[1] - pts[2] - pts[3]) / 2.0
                for axis, color, axis_label in ((ex, (0, 0, 255), "x"), (ey, (0, 255, 0), "y")):
                    norm = np.linalg.norm(axis)
                    if not np.isfinite(norm) or norm < 1e-6:
                        continue
                    tip = tuple(
                        np.rint(np.asarray(origin) + axis / norm * self.axis_length).astype(int)
                    )
                    cv2.arrowedLine(frame, origin, tip, color, 2, tipLength=0.25)
                    cv2.putText(frame, axis_label, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        if self.debug.get("hitting_center", True) and racket.get("found"):
            x, y = racket.get("x"), racket.get("y")
            if x is not None and y is not None and np.isfinite([x, y]).all():
                center = (round(x), round(y))
                cv2.drawMarker(frame, center, (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
                method = racket.get("method", "unknown")
                cv2.putText(
                    frame,
                    f"hitting center ({center[0]},{center[1]}) {method}",
                    (max(0, center[0] - 70), max(14, center[1] - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 0, 255),
                    1,
                )

    def _draw_status_banner(self, dashboard: np.ndarray) -> None:
        if self.latest_hit_status is None or monotonic() - self.latest_hit_status_mono > 2.0:
            return
        st = self.latest_hit_status
        phase = st.get("phase", "?")
        cams = ",".join(st.get("active_cameras") or []) or "-"
        err = st.get("error_px")
        err_str = f"{err:.1f}px" if isinstance(err, (int, float)) else "-"
        banner = f"IBVS HIT: {phase} | active={cams} | err={err_str}"
        color = (0, 255, 0) if phase == "ACTIVE" else (0, 220, 255)
        cv2.putText(
            dashboard,
            banner,
            (12, dashboard.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    def _render_dashboard(self, frames: list[np.ndarray], data: dict, stamp_ns: int) -> None:
        for cam, frame in zip(CAMERAS, frames):
            racket_u = None
            for label, color in (("ball", (0, 255, 0)), ("racket", (0, 170, 255))):
                obj = data[cam][label]
                if label == "ball" and obj.get("bbox"):
                    x, y, w, h = map(int, obj["bbox"])
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                if label == "racket":
                    self._draw_racket_debug(frame, obj)
                    if obj.get("corners"):
                        pts = np.asarray(obj["corners"], dtype=np.int32).reshape(-1, 1, 2)
                        cv2.polylines(frame, [pts], True, color, 2)
                    if obj.get("found") and obj.get("x") is not None:
                        racket_u = float(obj["x"])
                if obj["found"]:
                    point = (round(obj["x"]), round(obj["y"]))
                    cv2.circle(frame, point, 4, color, -1)
                    cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            for track in data[cam].get("tracks", []):
                if track.get("bbox"):
                    x, y, w, h = map(int, track["bbox"])
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (180, 180, 0), 1)
                    cv2.putText(
                        frame,
                        f"ID {track.get('track_id')}",
                        (x, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (180, 180, 0),
                        1,
                    )

            self._draw_prediction(frame, cam, stamp_ns, racket_u)
            cv2.putText(frame, cam, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        height = min(frame.shape[0] for frame in frames)
        resized = [
            cv2.resize(frame, (round(frame.shape[1] * height / frame.shape[0]), height))
            for frame in frames
        ]
        dashboard = np.hstack(resized)
        self._draw_status_banner(dashboard)

        if self.rt.get("record_video", True):
            if self.writer is None:
                self.writer = cv2.VideoWriter(
                    str(self.root / "tracking_dashboard.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(self.rt.get("dashboard_fps", 30)),
                    (dashboard.shape[1], dashboard.shape[0]),
                )
                if not self.writer.isOpened():
                    raise RuntimeError("Failed to open dashboard video writer")
            self.writer.write(dashboard)

        if self.show:
            try:
                cv2.imshow("IBVS ball and racket tracking", dashboard)
                cv2.waitKey(1)
            except cv2.error as error:
                self.get_logger().error(
                    f"HighGUI failed; continuing CSV/MP4 without window: {error}"
                )
                self.show = False

    def destroy_node(self):
        if self.writer is not None:
            self.writer.release()
        for handle in self._handles:
            if not handle.closed:
                handle.flush()
                handle.close()
        if self.show and self.highgui_available:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        return super().destroy_node()


def main():
    rclpy.init()
    node = None
    try:
        node = DisplayNode()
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
