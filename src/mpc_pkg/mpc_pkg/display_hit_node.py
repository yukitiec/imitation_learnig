"""Timestamped robot & hitting-IBVS telemetry logger for `hit_ibvs.launch.py`.

Runs alongside `ibvs_display_node` (which writes `tracking.csv`,
`adaptive_prediction.csv`, and `tracking_dashboard.mp4`) without filename
collisions. Persists:
  - `hit_diagnostics.csv`      : `/ibvs_hit/control_status` (phases, racket/target
                                 pixels, per-camera & combined pixel errors, gates)
  - `joint_transition.csv`     : `/q_robot` canonical 6-DOF joint angles & velocities
  - `ee_pose_transition.csv`   : `/robot_ee_pose` Cartesian end-effector pose
  - `qdot_cmd_transition.csv`  : `/robot_qdot_cmd` commanded joint velocities

This node is read-only and never commands robot motion.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

HIT_DIAGNOSTIC_FIELDS = [
    "time_ns",
    "phase",
    "reason",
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
    "holding_committed_target",
    "target_commit_remaining_ms",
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
QDOT_CMD_FIELDS = ["receive_ns"] + [f"qdot_cmd{i + 1}_rad_s" for i in range(6)]


def _pair_error_px(point_u, point_v, target_u, target_v) -> float | None:
    vals = (point_u, point_v, target_u, target_v)
    if any(v is None for v in vals):
        return None
    arr = np.asarray(vals, dtype=float)
    if not np.isfinite(arr).all():
        return None
    return float(np.hypot(arr[2] - arr[0], arr[3] - arr[1]))


class HitDisplayNode(Node):
    def __init__(self):
        super().__init__("display_hit_node")

        config_path = Path(
            self.declare_parameter(
                "config_path", "/workspace/src/mpc_pkg/config/ibvs.yaml"
            ).value
        )
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.root = Path(cfg["runtime"]["output_root"])
        self.root.mkdir(parents=True, exist_ok=True)

        self._handles: list = []
        self.hit_diag_log = self._open_csv("hit_diagnostics.csv", HIT_DIAGNOSTIC_FIELDS)
        self.joint_log = self._open_csv("joint_transition.csv", JOINT_FIELDS)
        self.pose_log = self._open_csv("ee_pose_transition.csv", POSE_FIELDS)
        self.qdot_cmd_log = self._open_csv("qdot_cmd_transition.csv", QDOT_CMD_FIELDS)

        self.create_subscription(String, "/ibvs_hit/control_status", self.on_hit_status, 10)
        self.create_subscription(
            JointState, "/q_robot", self.on_joint, qos_profile_sensor_data
        )
        self.create_subscription(PoseStamped, "/robot_ee_pose", self.on_pose, 10)
        self.create_subscription(
            Float64MultiArray, "/robot_qdot_cmd", self.on_qdot_cmd, 10
        )

        # Periodic flush guarantees telemetry survives Ctrl+C or unexpected shutdown.
        self.create_timer(0.5, self._flush_all)
        self.get_logger().info(
            f"HitDisplayNode logging robot & hit diagnostics to {self.root}"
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

    def on_qdot_cmd(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 6:
            return
        cmd = [float(v) for v in msg.data]
        if not np.isfinite(cmd).all():
            return
        row = {"receive_ns": time.time_ns()}
        row.update({f"qdot_cmd{i + 1}_rad_s": cmd[i] for i in range(6)})
        self.qdot_cmd_log.writerow(row)

    def on_hit_status(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            racket = data.get("racket_pixels") or [None] * 4
            target = data.get("target_pixels") or [None] * 4
            if len(racket) != 4:
                racket = [None] * 4
            if len(target) != 4:
                target = [None] * 4

            cam1_err = _pair_error_px(racket[0], racket[1], target[0], target[1])
            cam2_err = _pair_error_px(racket[2], racket[3], target[2], target[3])

            self.hit_diag_log.writerow({
                "time_ns": time.time_ns(),
                "phase": data.get("phase"),
                "reason": data.get("reason"),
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
                "cam1_error_px": cam1_err,
                "cam2_error_px": cam2_err,
                "prediction_enabled": data.get("prediction_enabled"),
                "prediction_accepted": data.get("prediction_accepted"),
                "prediction_reason": data.get("prediction_reason"),
                "holding_committed_target": data.get("holding_committed_target"),
                "target_commit_remaining_ms": data.get("target_commit_remaining_ms"),
                "control_processing_ms": data.get("control_processing_ms"),
                "loaded_calibration": data.get("loaded_calibration"),
                "jacobian_ready": data.get("jacobian_ready"),
            })
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            self.get_logger().warning(f"Hit diagnostic log error: {exc}")

    def destroy_node(self):
        for handle in self._handles:
            if not handle.closed:
                handle.flush()
                handle.close()
        return super().destroy_node()


def main():
    rclpy.init()
    node = None
    try:
        node = HitDisplayNode()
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
