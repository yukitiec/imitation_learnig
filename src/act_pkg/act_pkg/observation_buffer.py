from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from cam_pkg.msg import SynchronizedImages

DOF = 6


@dataclass(frozen=True)
class ObservationSnapshot:
    stamp_ns: int
    state: np.ndarray
    left_rgb: np.ndarray
    right_rgb: np.ndarray
    ee_pose: np.ndarray | None
    ee_twist: np.ndarray | None
    force_torque: np.ndarray | None
    image_age_sec: float
    state_age_sec: float

@dataclass
class _TimedValue:
    stamp_ns: int
    value: np.ndarray

class ObservationBuffer:
    """Thread-safe latest-observation buffer with freshness validation."""

    def __init__(
        self,
        node: rclpy.node.Node,
        *,
        image_size: tuple[int, int],
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        use_ee_pose: bool,
        use_ee_twist: bool,
        use_ft: bool,
    ) -> None:
        self._node = node
        self._bridge = CvBridge()
        self._height, self._width = image_size
        self._maximum_image_age_sec = maximum_image_age_sec
        self._maximum_state_age_sec = maximum_state_age_sec
        self._use_ee_pose = use_ee_pose
        self._use_ee_twist = use_ee_twist
        self._use_ft = use_ft
        self._lock = RLock()
        self._images: tuple[int, np.ndarray, np.ndarray] | None = None
        self._state: _TimedValue | None = None
        self._pose: _TimedValue | None = None
        self._twist: _TimedValue | None = None
        self._wrench: _TimedValue | None = None

        sensor_qos = rclpy.qos.qos_profile_sensor_data
        self._subscriptions = [
            node.create_subscription(
                SynchronizedImages,
                "/camera/synchronized_images",
                self._image_callback,
                10,
            ),
            node.create_subscription(
                JointState, "/q_robot", self._state_callback, sensor_qos
            ),
            node.create_subscription(
                PoseStamped, "/robot_ee_pose", self._pose_callback, sensor_qos
            ),
            node.create_subscription(
                TwistStamped, "/robot_ee_twist", self._twist_callback, sensor_qos
            ),
            node.create_subscription(
                Float64MultiArray, "/ur_ft", self._wrench_callback, sensor_qos
            ),
        ]

    @staticmethod
    def _stamp_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _image_callback(self, message: SynchronizedImages) -> None:
        try:
            left = self._bridge.imgmsg_to_cv2(message.image1, desired_encoding="rgb8")
            right = self._bridge.imgmsg_to_cv2(message.image2, desired_encoding="rgb8")
            left = cv2.resize(left, (self._width, self._height), interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, (self._width, self._height), interpolation=cv2.INTER_AREA)
            stamp_ns = self._stamp_ns(message.header.stamp)
            if stamp_ns <= 0 or left.size == 0 or right.size == 0:
                raise ValueError("invalid synchronized image pair")
            with self._lock:
                self._images = (stamp_ns, left.copy(), right.copy())
        except Exception as error:  # ROS callback must remain alive.
            self._node.get_logger().error(f"Image conversion failed: {error}")

    def _state_callback(self, message: JointState) -> None:
        if len(message.position) < DOF:
            return
        value = np.asarray(message.position[:DOF], dtype=np.float32)
        if not np.all(np.isfinite(value)):
            return
        stamp_ns = self._stamp_ns(message.header.stamp)
        if stamp_ns <= 0:
            stamp_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            self._state = _TimedValue(stamp_ns, value)

    def _pose_callback(self, message: PoseStamped) -> None:
        p, q = message.pose.position, message.pose.orientation
        value = np.asarray([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float32)
        if np.all(np.isfinite(value)):
            with self._lock:
                self._pose = _TimedValue(self._stamp_ns(message.header.stamp), value)

    def _twist_callback(self, message: TwistStamped) -> None:
        linear, angular = message.twist.linear, message.twist.angular
        value = np.asarray(
            [linear.x, linear.y, linear.z, angular.x, angular.y, angular.z],
            dtype=np.float32,
        )
        if np.all(np.isfinite(value)):
            with self._lock:
                self._twist = _TimedValue(self._stamp_ns(message.header.stamp), value)

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) < DOF:
            return
        value = np.asarray(message.data[:DOF], dtype=np.float32)
        if np.all(np.isfinite(value)):
            with self._lock:
                self._wrench = _TimedValue(
                    self._node.get_clock().now().nanoseconds, value
                )

    def _optional_value(
        self, sample: _TimedValue | None, required: bool, now_ns: int, name: str
    ) -> np.ndarray | None:
        if not required:
            return None
        if sample is None:
            raise RuntimeError(f"{name} unavailable")
        age = (now_ns - sample.stamp_ns) * 1e-9
        if age < 0.0 or age > self._maximum_state_age_sec:
            raise RuntimeError(f"{name} stale: {age:.4f} s")
        return sample.value.copy()

    def snapshot(self) -> ObservationSnapshot:
        now_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            images = self._images
            state = self._state
            pose = self._pose
            twist = self._twist
            wrench = self._wrench

        if images is None:
            raise RuntimeError("camera pair unavailable")
        if state is None:
            raise RuntimeError("robot state unavailable")

        image_stamp_ns, left, right = images
        image_age = (now_ns - image_stamp_ns) * 1e-9
        state_age = (now_ns - state.stamp_ns) * 1e-9
        if image_age < 0.0 or image_age > self._maximum_image_age_sec:
            raise RuntimeError(f"camera pair stale: {image_age:.4f} s")
        if state_age < 0.0 or state_age > self._maximum_state_age_sec:
            raise RuntimeError(f"robot state stale: {state_age:.4f} s")

        return ObservationSnapshot(
            stamp_ns=max(image_stamp_ns, state.stamp_ns),
            state=state.value.copy(),
            left_rgb=left,
            right_rgb=right,
            ee_pose=self._optional_value(pose, self._use_ee_pose, now_ns, "EE pose"),
            ee_twist=self._optional_value(
                twist, self._use_ee_twist, now_ns, "EE twist"
            ),
            force_torque=self._optional_value(wrench, self._use_ft, now_ns, "wrench"),
            image_age_sec=image_age,
            state_age_sec=state_age,
        )
