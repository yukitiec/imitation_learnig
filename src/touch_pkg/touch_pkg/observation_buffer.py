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
        finite_positive = {
            "clip_force_newton": self.clip_force_newton,
            "clip_torque_newton_meter": self.clip_torque_newton_meter,
            "maximum_std_force_newton": self.maximum_std_force_newton,
            "maximum_std_torque_newton_meter": self.maximum_std_torque_newton_meter,
        }
        for name, value in finite_positive.items():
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
    """Single-subscription, thread-safe buffer for force-conditioned ACT.

    This class owns exactly one subscription for each required modality:
    synchronized images, q_robot, and raw F/T. All three are copied atomically
    under one lock when a snapshot is made. F/T freshness is checked against the
    exact sample that is bias-corrected and concatenated into observation.state.

    The returned 12D state remains in physical units:
    ``[q_robot(6), calibrated_ft(6)]``. LeRobot applies checkpoint statistics.
    """

    def __init__(
        self,
        node: rclpy.node.Node,
        *,
        image_size: tuple[int, int],
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        calibration: ForceCalibrationConfig,
        wrench_topic: str = "/ur_ft",
    ) -> None:
        calibration.validate()
        width, height = (int(image_size[0]), int(image_size[1]))
        if width <= 0 or height <= 0:
            raise ValueError("image_size must be positive [width, height]")
        for name, value in {
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not wrench_topic or not wrench_topic.startswith("/"):
            raise ValueError("wrench_topic must be an absolute ROS topic")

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
        self._calibration_samples: deque[np.ndarray] = deque(
            maxlen=calibration.samples
        )
        self._bias: np.ndarray | None = None
        self._last_unstable_warning_ns = 0

        sensor_qos = rclpy.qos.qos_profile_sensor_data
        self._subscriptions = (
            node.create_subscription(
                SynchronizedImages,
                "/camera/synchronized_images",
                self._image_callback,
                10,
            ),
            node.create_subscription(
                JointState,
                "/q_robot",
                self._state_callback,
                sensor_qos,
            ),
            node.create_subscription(
                Float64MultiArray,
                wrench_topic,
                self._wrench_callback,
                sensor_qos,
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
        """Reset only F/T calibration while retaining camera and robot state."""
        with self._lock:
            self._calibration_samples.clear()
            self._bias = None
            self._raw_wrench = None
            self._last_unstable_warning_ns = 0
        self._node.get_logger().warning(
            "F/T calibration reset; inference remains blocked until recalibrated."
        )

    def _image_callback(self, message: SynchronizedImages) -> None:
        try:
            left = self._bridge.imgmsg_to_cv2(
                message.image1, desired_encoding="rgb8"
            )
            right = self._bridge.imgmsg_to_cv2(
                message.image2, desired_encoding="rgb8"
            )
            left = cv2.resize(
                left, (self._width, self._height), interpolation=cv2.INTER_AREA
            )
            right = cv2.resize(
                right, (self._width, self._height), interpolation=cv2.INTER_AREA
            )
            stamp_ns = self._stamp_ns(message.header.stamp)
            if stamp_ns <= 0:
                raise ValueError("synchronized image stamp is not positive")
            if left.shape != (self._height, self._width, 3):
                raise ValueError(f"invalid left image shape: {left.shape}")
            if right.shape != (self._height, self._width, 3):
                raise ValueError(f"invalid right image shape: {right.shape}")
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError("image pair contains non-finite values")
            with self._lock:
                self._images = _TimedImages(
                    stamp_ns=stamp_ns,
                    left_rgb=np.ascontiguousarray(left).copy(),
                    right_rgb=np.ascontiguousarray(right).copy(),
                )
        except Exception as error:  # Keep the ROS callback alive.
            self._node.get_logger().error(f"Image conversion failed: {error}")

    def _state_callback(self, message: JointState) -> None:
        if len(message.position) < DOF:
            self._node.get_logger().warning(
                f"Ignoring q_robot with {len(message.position)} positions; need {DOF}."
            )
            return
        value = np.asarray(message.position[:DOF], dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            self._node.get_logger().warning("Ignoring invalid q_robot sample.")
            return
        stamp_ns = self._stamp_ns(message.header.stamp)
        if stamp_ns <= 0:
            # JointState from the established UR driver should be stamped. A
            # receive-time fallback keeps deployment functional while making the
            # freshness semantics explicit.
            stamp_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            self._q_robot = _TimedArray(stamp_ns, value.copy())

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) != DOF:
            self._node.get_logger().warning(
                f"Ignoring F/T vector with length {len(message.data)}; need {DOF}."
            )
            return
        value = np.asarray(message.data, dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            self._node.get_logger().warning("Ignoring invalid F/T sample.")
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
            standard_deviation = window.std(axis=0, dtype=np.float64)
            force_stationary = bool(
                np.all(
                    standard_deviation[:3]
                    <= self._calibration.maximum_std_force_newton
                )
            )
            torque_stationary = bool(
                np.all(
                    standard_deviation[3:]
                    <= self._calibration.maximum_std_torque_newton_meter
                )
            )
            if force_stationary and torque_stationary:
                self._bias = window.mean(axis=0, dtype=np.float64).astype(np.float32)
                self._node.get_logger().info(
                    "F/T calibration complete: "
                    f"bias={self._bias.tolist()}, "
                    f"std={standard_deviation.tolist()}"
                )
                return

            # The deque is a sliding window. Throttle warnings to 1 Hz to avoid
            # flooding logs at a 500 Hz sensor rate.
            if stamp_ns - self._last_unstable_warning_ns >= 1_000_000_000:
                self._last_unstable_warning_ns = stamp_ns
                self._node.get_logger().warning(
                    "F/T calibration window is not stationary: "
                    f"std={standard_deviation.tolist()}"
                )

    def snapshot(self) -> ObservationSnapshot:
        """Return one atomically copied and freshness-validated observation."""
        now_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            images = self._images
            q_robot = self._q_robot
            raw_wrench = self._raw_wrench
            bias = None if self._bias is None else self._bias.copy()
            calibration_count = len(self._calibration_samples)
            if images is not None:
                image_stamp_ns = images.stamp_ns
                left_rgb = images.left_rgb.copy()
                right_rgb = images.right_rgb.copy()
            else:
                image_stamp_ns = 0
                left_rgb = right_rgb = None
            q_copy = None if q_robot is None else q_robot.value.copy()
            q_stamp_ns = 0 if q_robot is None else q_robot.stamp_ns
            wrench_copy = (
                None if raw_wrench is None else raw_wrench.value.copy()
            )
            wrench_stamp_ns = 0 if raw_wrench is None else raw_wrench.stamp_ns

        if left_rgb is None or right_rgb is None:
            raise RuntimeError("camera pair unavailable")
        if q_copy is None:
            raise RuntimeError("robot state unavailable")
        if wrench_copy is None:
            raise RuntimeError("F/T sample unavailable")
        if bias is None:
            raise RuntimeError(
                "F/T calibration incomplete: "
                f"{calibration_count}/{self._calibration.samples}"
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

        calibrated_ft = wrench_copy - bias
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
        state = np.concatenate((q_copy, calibrated_ft), axis=0).astype(
            np.float32, copy=False
        )
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise RuntimeError(
                f"Invalid force-conditioned observation.state: {state.shape}"
            )

        return ObservationSnapshot(
            stamp_ns=max(image_stamp_ns, q_stamp_ns, wrench_stamp_ns),
            state=state,
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            ee_pose=None,
            ee_twist=None,
            force_torque=calibrated_ft.astype(np.float32, copy=False),
            image_age_sec=image_age,
            # ObservationSnapshot has one state-age field. Report the oldest of
            # q_robot and F/T because both are required by the 12D state.
            state_age_sec=max(state_age, wrench_age),
        )
