"""Interactive stereo ROI selector and timestamped manual-IBVS experiment logger.

Records manual target-reaching diagnostics (`target_reach_diagnostics.csv`),
canonical UR joint states (`joint_transition.csv`), commanded joint velocities
(`qdot_cmd_transition.csv`), and end-effector 3D poses (`ee_pose_transition.csv`).
This node never commands robot motion.
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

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

DIAGNOSTIC_FIELDS = [
    "time_ns",
    "active",
    "fresh",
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
    "jacobian_residual_px",
    "processing_ms",
    "samples",
    "excitation_rank",
    "loaded_calibration",
    "required_cam_ibvs",
    "valid_cameras",
    "active_cameras",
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


def _pair_error_px(point_u, point_v, target_u, target_v) -> float | None:
    vals = (point_u, point_v, target_u, target_v)
    if any(v is None for v in vals):
        return None
    arr = np.asarray(vals, dtype=float)
    if not np.isfinite(arr).all():
        return None
    return float(np.hypot(arr[2] - arr[0], arr[3] - arr[1]))


class TargetDisplay(Node):
    def __init__(self):
        super().__init__("display_target_reach_node")

        config_path = Path(
            self.declare_parameter(
                "config_path", "/workspace/src/mpc_pkg/config/ibvs.yaml"
            ).value
        )
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.root = Path(cfg["runtime"]["output_root"])
        self.root.mkdir(parents=True, exist_ok=True)

        self.bridge = CvBridge()
        self.images: list[np.ndarray] | None = None
        self.target: dict[str, dict[str, float]] | None = None
        self.last_joint: dict | None = None
        self.last_pose: dict | None = None
        self._handles: list = []

        self.diagnostics = self._open_csv("target_reach_diagnostics.csv", DIAGNOSTIC_FIELDS)
        self.joint_log = self._open_csv("joint_transition.csv", JOINT_FIELDS)
        self.pose_log = self._open_csv("ee_pose_transition.csv", POSE_FIELDS)
        self.qdot_cmd_log = self._open_csv("qdot_cmd_transition.csv", QDOT_CMD_FIELDS)

        self.pub = self.create_publisher(String, "/ibvs/manual_target", 10)
        self.create_subscription(
            SynchronizedImages,
            cfg["runtime"]["input_topic"],
            self.on_image,
            qos_profile_sensor_data,
        )
        self.create_subscription(String, "/ibvs/control_status", self.on_status, 10)
        self.create_subscription(
            JointState, "/q_robot", self.on_joint, qos_profile_sensor_data
        )
        self.create_subscription(PoseStamped, "/robot_ee_pose", self.on_pose, 10)
        self.create_subscription(
            Float64MultiArray, "/robot_qdot_cmd", self.on_qdot_cmd, 10
        )

        self.create_timer(0.1, self.gui_tick)
        self.create_timer(0.5, self._flush_all)

        self.get_logger().info(
            f"TargetDisplay logging to {self.root}. "
            "Press 's' to select both ROIs, 'q' to close window."
        )
        if not os.environ.get("DISPLAY"):
            self.get_logger().warning(
                "DISPLAY unavailable; GUI cannot open; CSV logging continues."
            )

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
    def _stamp_ns(msg) -> int:
        return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

    def on_joint(self, msg: JointState) -> None:
        """Log all six UR joints in canonical order."""
        if len(msg.position) != 6:
            return
        if msg.name:
            if len(msg.name) != 6 or any(name not in msg.name for name in JOINTS):
                self.get_logger().warning("JointState lacks canonical UR joint names")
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
        self.last_joint = row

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
        self.last_pose = row

    def on_qdot_cmd(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 6:
            return
        cmd = [float(v) for v in msg.data]
        if not np.isfinite(cmd).all():
            return
        row = {"receive_ns": time.time_ns()}
        row.update({f"qdot_cmd{i + 1}_rad_s": cmd[i] for i in range(6)})
        self.qdot_cmd_log.writerow(row)

    def on_status(self, msg: String) -> None:
        """Persist image coordinates, target coordinates, errors, and RLS diagnostics."""
        try:
            data = json.loads(msg.data)
            point = data.get("racket_pixels") or [None] * 4
            target = data.get("target_pixels") or [None] * 4
            if len(point) != 4 or len(target) != 4:
                raise ValueError("Expected four image coordinates")

            self.diagnostics.writerow({
                "time_ns": time.time_ns(),
                "active": data.get("active"),
                "fresh": data.get("fresh"),
                "cam1_u": point[0],
                "cam1_v": point[1],
                "cam2_u": point[2],
                "cam2_v": point[3],
                "target_cam1_u": target[0],
                "target_cam1_v": target[1],
                "target_cam2_u": target[2],
                "target_cam2_v": target[3],
                "error_px": data.get("error_px"),
                "cam1_error_px": _pair_error_px(point[0], point[1], target[0], target[1]),
                "cam2_error_px": _pair_error_px(point[2], point[3], target[2], target[3]),
                "jacobian_residual_px": data.get("jacobian_residual_px"),
                "processing_ms": data.get("processing_ms"),
                "samples": data.get("samples"),
                "excitation_rank": data.get("excitation_rank"),
                "loaded_calibration": data.get("loaded_calibration"),
                "required_cam_ibvs": data.get("required_cam_ibvs"),
                "valid_cameras": "|".join(data.get("valid_cameras") or []),
                "active_cameras": "|".join(data.get("active_cameras") or []),
            })
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            self.get_logger().warning(f"Diagnostic log error: {exc}")

    def on_image(self, msg: SynchronizedImages) -> None:
        if msg.source != "ximea":
            return
        try:
            self.images = [
                self.bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
                for img in (msg.image1, msg.image2)
            ]
        except Exception as exc:
            self.get_logger().warning(f"Image conversion error: {exc}")

    def gui_tick(self) -> None:
        if self.images is None or not os.environ.get("DISPLAY"):
            return
        try:
            frames = [frame.copy() for frame in self.images]
            if self.target:
                for name, frame in zip(CAMERAS, frames):
                    if name in self.target:
                        p = self.target[name]
                        cv2.drawMarker(
                            frame,
                            (round(p["x"]), round(p["y"])),
                            (255, 0, 255),
                            cv2.MARKER_CROSS,
                            20,
                            2,
                        )
            combined = np.hstack(frames)
            cv2.putText(
                combined,
                "s: select target ROIs | q: close",
                (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("IBVS manual target", combined)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                selected = {}
                for name, frame in zip(CAMERAS, frames):
                    window = f"Select {name} target; ENTER confirms"
                    x, y, w, h = cv2.selectROI(window, frame, False, False)
                    cv2.destroyWindow(window)
                    if w <= 0 or h <= 0:
                        self.get_logger().warning("Target selection canceled")
                        return
                    selected[name] = {"x": x + w / 2.0, "y": y + h / 2.0}
                self.target = selected
                self.pub.publish(String(data=json.dumps(selected)))
            elif key == ord("q"):
                cv2.destroyAllWindows()
                self.images = None
        except cv2.error as exc:
            self.get_logger().error(f"GUI error: {exc}")
            self.images = None

    def destroy_node(self):
        for handle in self._handles:
            if not handle.closed:
                handle.flush()
                handle.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        return super().destroy_node()


def main():
    rclpy.init()
    node = None
    try:
        node = TargetDisplay()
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
