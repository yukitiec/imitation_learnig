from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import RLock
from typing import Any

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from act_pkg.observation_buffer import ObservationSnapshot
from cam_pkg.msg import SynchronizedImages

DOF = 6
STATE_DIM = 12


@dataclass(frozen=True)
class ForceCalibrationConfig:
    samples: int = 60
    clip_force_newton: float = 200.0
    clip_torque_newton_meter: float = 20.0
    maximum_std_force_newton: float = 0.5
    maximum_std_torque_newton_meter: float = 0.05

    def validate(self) -> None:
        if self.samples < 10:
            raise ValueError("force calibration requires at least 10 samples")
        for name, value in {
            "clip_force_newton": self.clip_force_newton,
            "clip_torque_newton_meter": self.clip_torque_newton_meter,
            "maximum_std_force_newton": self.maximum_std_force_newton,
            "maximum_std_torque_newton_meter": self.maximum_std_torque_newton_meter,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class _TimedArray:
    stamp_ns: int
    value: np.ndarray


@dataclass(frozen=True)
class _TimedImages:
    stamp_ns: int
    left_rgb: np.ndarray
    right_rgb: np.ndarray


class ForceObservationBuffer:
    """Thread-safe 12D force observation buffer with stationary bias calibration."""

    def __init__(
        self,
        node: rclpy.node.Node,
        *,
        image_size: tuple[int, int],
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        calibration: ForceCalibrationConfig,
        wrench_topic: str = "/ur_ft",
        callback_group=None,
    ) -> None:
        calibration.validate()
        width, height = map(int, image_size)
        if width <= 0 or height <= 0:
            raise ValueError("image_size must be positive (width, height)")
        for name, value in {
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not wrench_topic.startswith("/"):
            raise ValueError("wrench_topic must be absolute")

        self._node = node
        self._bridge = CvBridge()
        self._width = width
        self._height = height
        self._maximum_image_age_sec = float(maximum_image_age_sec)
        self._maximum_state_age_sec = float(maximum_state_age_sec)
        self._calibration = calibration
        self._lock = RLock()
        self._images: _TimedImages | None = None
        self._q_robot: _TimedArray | None = None
        self._raw_wrench: _TimedArray | None = None
        self._calibration_samples: deque[np.ndarray] = deque(maxlen=calibration.samples)
        self._bias: np.ndarray | None = None
        self._last_unstable_warning_ns = 0
        self._last_image_error_ns = 0

        sensor_qos = rclpy.qos.qos_profile_sensor_data
        self._subscriptions = (
            node.create_subscription(
                SynchronizedImages,
                "/camera/synchronized_images",
                self._image_callback,
                sensor_qos,
                callback_group=callback_group,
            ),
            node.create_subscription(
                JointState,
                "/q_robot",
                self._state_callback,
                sensor_qos,
                callback_group=callback_group,
            ),
            node.create_subscription(
                Float64MultiArray,
                wrench_topic,
                self._wrench_callback,
                sensor_qos,
                callback_group=callback_group,
            ),
        )

    @staticmethod
    def _stamp_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    @staticmethod
    def _age_sec(now_ns: int, stamp_ns: int, name: str) -> float:
        age = (now_ns - stamp_ns) * 1.0e-9
        if not np.isfinite(age) or age < 0.0:
            raise RuntimeError(f"{name} has invalid age: {age:.6f} s")
        return age

    @property
    def calibrated(self) -> bool:
        with self._lock:
            return self._bias is not None

    @property
    def calibration_progress(self) -> tuple[int, int]:
        with self._lock:
            return len(self._calibration_samples), self._calibration.samples

    @property
    def calibration_bias(self) -> np.ndarray | None:
        with self._lock:
            return None if self._bias is None else self._bias.copy()

    def reset_calibration(self) -> None:
        with self._lock:
            self._calibration_samples.clear()
            self._bias = None
            self._raw_wrench = None
            self._last_unstable_warning_ns = 0
        self._node.get_logger().warning(
            "F/T calibration reset; inference is blocked until recalibration."
        )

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
                left = cv2.resize(left, (self._width, self._height), interpolation=cv2.INTER_AREA)
            if right.shape[:2] != (self._height, self._width):
                right = cv2.resize(right, (self._width, self._height), interpolation=cv2.INTER_AREA)
            expected = (self._height, self._width, 3)
            if left.shape != expected or right.shape != expected:
                raise ValueError(f"invalid RGB image shapes: {left.shape}, {right.shape}")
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
        stamp_ns = self._stamp_ns(message.header.stamp)
        if stamp_ns <= 0:
            stamp_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            self._q_robot = _TimedArray(stamp_ns, value.copy())

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) != DOF:
            return
        value = np.asarray(message.data, dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        stamp_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            self._raw_wrench = _TimedArray(stamp_ns, value.copy())
            if self._bias is not None:
                return
            self._calibration_samples.append(value.copy())
            if len(self._calibration_samples) < self._calibration.samples:
                return
            window = np.stack(tuple(self._calibration_samples), axis=0)
            std = window.std(axis=0, dtype=np.float64)
            stationary = bool(
                np.all(std[:3] <= self._calibration.maximum_std_force_newton)
                and np.all(std[3:] <= self._calibration.maximum_std_torque_newton_meter)
            )
            if stationary:
                self._bias = window.mean(axis=0, dtype=np.float64).astype(np.float32)
                self._node.get_logger().info(
                    f"F/T calibration complete: bias={self._bias.tolist()}, std={std.tolist()}"
                )
            elif stamp_ns - self._last_unstable_warning_ns >= 1_000_000_000:
                self._last_unstable_warning_ns = stamp_ns
                self._node.get_logger().warning(
                    f"F/T calibration window is not stationary: std={std.tolist()}"
                )

    def snapshot(self) -> ObservationSnapshot:
        now_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            images = self._images
            q_robot = self._q_robot
            raw_wrench = self._raw_wrench
            bias = None if self._bias is None else self._bias.copy()
            calibration_count = len(self._calibration_samples)
            if images is None:
                image_stamp_ns = 0
                left = right = None
            else:
                image_stamp_ns = images.stamp_ns
                left = images.left_rgb.copy()
                right = images.right_rgb.copy()
            q_value = None if q_robot is None else q_robot.value.copy()
            q_stamp_ns = 0 if q_robot is None else q_robot.stamp_ns
            wrench_value = None if raw_wrench is None else raw_wrench.value.copy()
            wrench_stamp_ns = 0 if raw_wrench is None else raw_wrench.stamp_ns

        if left is None or right is None:
            raise RuntimeError("camera pair unavailable")
        if q_value is None:
            raise RuntimeError("robot state unavailable")
        if wrench_value is None:
            raise RuntimeError("F/T sample unavailable")
        if bias is None:
            raise RuntimeError(
                f"F/T calibration incomplete: {calibration_count}/{self._calibration.samples}"
            )
        image_age = self._age_sec(now_ns, image_stamp_ns, "camera pair")
        state_age = self._age_sec(now_ns, q_stamp_ns, "robot state")
        wrench_age = self._age_sec(now_ns, wrench_stamp_ns, "F/T sample")
        if image_age > self._maximum_image_age_sec:
            raise RuntimeError(f"camera pair stale: {image_age:.4f} s")
        if state_age > self._maximum_state_age_sec:
            raise RuntimeError(f"robot state stale: {state_age:.4f} s")
        if wrench_age > self._maximum_state_age_sec:
            raise RuntimeError(f"F/T sample stale: {wrench_age:.4f} s")

        calibrated_ft = wrench_value - bias
        calibrated_ft[:3] = np.clip(
            calibrated_ft[:3],
            -self._calibration.clip_force_newton,
            self._calibration.clip_force_newton,
        )
        calibrated_ft[3:] = np.clip(
            calibrated_ft[3:],
            -self._calibration.clip_torque_newton_meter,
            self._calibration.clip_torque_newton_meter,
        )
        state = np.concatenate((q_value, calibrated_ft), axis=0).astype(np.float32, copy=False)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise RuntimeError(f"Invalid force-conditioned state: {state.shape}")
        return ObservationSnapshot(
            stamp_ns=max(image_stamp_ns, q_stamp_ns, wrench_stamp_ns),
            state=state,
            left_rgb=left,
            right_rgb=right,
            ee_pose=None,
            ee_twist=None,
            force_torque=calibrated_ft.astype(np.float32, copy=False),
            image_age_sec=image_age,
            state_age_sec=max(state_age, wrench_age),
        )
