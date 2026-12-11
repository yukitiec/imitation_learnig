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


@dataclass(frozen=True)
class _TimedValue:
    stamp_ns: int
    value: np.ndarray


@dataclass(frozen=True)
class _TimedImages:
    stamp_ns: int
    left_rgb: np.ndarray
    right_rgb: np.ndarray


class ObservationBuffer:
    """Latest-value ACT buffer with sensor QoS and strict freshness checks.

    ``image_size`` is always ``(width, height)``. Optional modalities are
    subscribed only when enabled, reducing unnecessary DDS and callback load.
    """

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
        width, height = map(int, image_size)
        if width <= 0 or height <= 0:
            raise ValueError("image_size must be positive (width, height)")
        for name, value in {
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        self._node = node
        self._bridge = CvBridge()
        self._width = width
        self._height = height
        self._maximum_image_age_sec = float(maximum_image_age_sec)
        self._maximum_state_age_sec = float(maximum_state_age_sec)
        self._use_ee_pose = bool(use_ee_pose)
        self._use_ee_twist = bool(use_ee_twist)
        self._use_ft = bool(use_ft)
        self._lock = RLock()
        self._images: _TimedImages | None = None
        self._state: _TimedValue | None = None
        self._pose: _TimedValue | None = None
        self._twist: _TimedValue | None = None
        self._wrench: _TimedValue | None = None
        self._last_image_error_ns = 0

        sensor_qos = rclpy.qos.qos_profile_sensor_data
        subscriptions = [
            node.create_subscription(
                SynchronizedImages,
                "/camera/synchronized_images",
                self._image_callback,
                sensor_qos,
            ),
            node.create_subscription(
                JointState, "/q_robot", self._state_callback, sensor_qos
            ),
        ]
        if self._use_ee_pose:
            subscriptions.append(
                node.create_subscription(
                    PoseStamped, "/robot_ee_pose", self._pose_callback, sensor_qos
                )
            )
        if self._use_ee_twist:
            subscriptions.append(
                node.create_subscription(
                    TwistStamped, "/robot_ee_twist", self._twist_callback, sensor_qos
                )
            )
        if self._use_ft:
            subscriptions.append(
                node.create_subscription(
                    Float64MultiArray, "/ur_ft", self._wrench_callback, sensor_qos
                )
            )
        self._subscriptions = tuple(subscriptions)

    @staticmethod
    def _stamp_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    @staticmethod
    def _age_sec(now_ns: int, stamp_ns: int, name: str) -> float:
        age = (now_ns - stamp_ns) * 1.0e-9
        if not np.isfinite(age) or age < 0.0:
            raise RuntimeError(f"{name} has invalid age: {age:.6f} s")
        return age

    def _valid_stamp_or_receive_time(self, stamp: Any, name: str) -> int:
        stamp_ns = self._stamp_ns(stamp)
        if stamp_ns > 0:
            return stamp_ns
        receive_ns = self._node.get_clock().now().nanoseconds
        self._node.get_logger().warning(
            f"{name} has no source timestamp; using callback receipt time"
        )
        return receive_ns

    def _image_callback(self, message: SynchronizedImages) -> None:
        try:
            stamp_ns = self._stamp_ns(message.header.stamp)
            if stamp_ns <= 0:
                raise ValueError("synchronized image stamp is not positive")
            left = self._bridge.imgmsg_to_cv2(message.image1, desired_encoding="rgb8")
            right = self._bridge.imgmsg_to_cv2(message.image2, desired_encoding="rgb8")
            if left.size == 0 or right.size == 0:
                raise ValueError("empty synchronized image")
            if left.shape[:2] != (self._height, self._width):
                left = cv2.resize(
                    left, (self._width, self._height), interpolation=cv2.INTER_AREA
                )
            if right.shape[:2] != (self._height, self._width):
                right = cv2.resize(
                    right, (self._width, self._height), interpolation=cv2.INTER_AREA
                )
            expected = (self._height, self._width, 3)
            if left.shape != expected or right.shape != expected:
                raise ValueError(
                    f"invalid RGB image shapes: {left.shape}, {right.shape}; expected {expected}"
                )
            with self._lock:
                self._images = _TimedImages(
                    stamp_ns,
                    np.ascontiguousarray(left).copy(),
                    np.ascontiguousarray(right).copy(),
                )
        except Exception as error:
            now_ns = self._node.get_clock().now().nanoseconds
            if now_ns - self._last_image_error_ns >= 1_000_000_000:
                self._last_image_error_ns = now_ns
                self._node.get_logger().error(f"Image conversion failed: {error}")

    def _state_callback(self, message: JointState) -> None:
        if len(message.position) < DOF:
            return
        value = np.asarray(message.position[:DOF], dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "q_robot")
        with self._lock:
            self._state = _TimedValue(stamp_ns, value.copy())

    def _pose_callback(self, message: PoseStamped) -> None:
        position, orientation = message.pose.position, message.pose.orientation
        value = np.asarray(
            [position.x, position.y, position.z, orientation.x, orientation.y,
             orientation.z, orientation.w],
            dtype=np.float32,
        )
        if not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "EE pose")
        with self._lock:
            self._pose = _TimedValue(stamp_ns, value.copy())

    def _twist_callback(self, message: TwistStamped) -> None:
        linear, angular = message.twist.linear, message.twist.angular
        value = np.asarray(
            [linear.x, linear.y, linear.z, angular.x, angular.y, angular.z],
            dtype=np.float32,
        )
        if not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "EE twist")
        with self._lock:
            self._twist = _TimedValue(stamp_ns, value.copy())

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) != DOF:
            return
        value = np.asarray(message.data, dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        with self._lock:
            self._wrench = _TimedValue(
                self._node.get_clock().now().nanoseconds, value.copy()
            )

    def _required_value(
        self,
        sample: _TimedValue | None,
        required: bool,
        now_ns: int,
        name: str,
    ) -> tuple[np.ndarray | None, float | None]:
        if not required:
            return None, None
        if sample is None:
            raise RuntimeError(f"{name} unavailable")
        age = self._age_sec(now_ns, sample.stamp_ns, name)
        if age > self._maximum_state_age_sec:
            raise RuntimeError(f"{name} stale: {age:.4f} s")
        return sample.value.copy(), age

    def snapshot(self) -> ObservationSnapshot:
        now_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            images = self._images
            state = self._state
            pose = self._pose
            twist = self._twist
            wrench = self._wrench
            if images is not None:
                image_stamp_ns = images.stamp_ns
                left = images.left_rgb.copy()
                right = images.right_rgb.copy()
            else:
                image_stamp_ns = 0
                left = right = None
            state_copy = None if state is None else state.value.copy()
            state_stamp_ns = 0 if state is None else state.stamp_ns

        if left is None or right is None:
            raise RuntimeError("camera pair unavailable")
        if state_copy is None:
            raise RuntimeError("robot state unavailable")
        image_age = self._age_sec(now_ns, image_stamp_ns, "camera pair")
        state_age = self._age_sec(now_ns, state_stamp_ns, "robot state")
        if image_age > self._maximum_image_age_sec:
            raise RuntimeError(f"camera pair stale: {image_age:.4f} s")
        if state_age > self._maximum_state_age_sec:
            raise RuntimeError(f"robot state stale: {state_age:.4f} s")

        pose_value, pose_age = self._required_value(
            pose, self._use_ee_pose, now_ns, "EE pose"
        )
        twist_value, twist_age = self._required_value(
            twist, self._use_ee_twist, now_ns, "EE twist"
        )
        wrench_value, wrench_age = self._required_value(
            wrench, self._use_ft, now_ns, "wrench"
        )
        modality_ages = [state_age]
        modality_ages.extend(
            age for age in (pose_age, twist_age, wrench_age) if age is not None
        )
        return ObservationSnapshot(
            stamp_ns=max(image_stamp_ns, state_stamp_ns),
            state=state_copy,
            left_rgb=left,
            right_rgb=right,
            ee_pose=pose_value,
            ee_twist=twist_value,
            force_torque=wrench_value,
            image_age_sec=image_age,
            state_age_sec=max(modality_ages),
        )
