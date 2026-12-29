"""Thread-safe 12D Force-ACT sensor buffer with stationary F/T calibration and DIS flow.

Design notes:
  - Consumes 6D joint positions (``/q_robot``), 6D filtered TCP wrench (``/ur_ft``),
    and synchronized stereo images (``/camera/synchronized_images``).
  - Stationary F/T bias calibration runs on the incoming ``/ur_ft`` stream before
    clipping and concatenation into the 12D ``observation.state = [q_robot, cal_ft]``.
    LeRobot's saved preprocessor (or ``FlowPolicy``'s embedded normalizer) then
    normalizes the 12D state and RGB/DIS images.
  - Camera, joint-state, and wrench subscriptions should run in separate
    ``MutuallyExclusiveCallbackGroup`` instances with ``depth=1`` BEST_EFFORT QoS:
      * Camera frames execute strictly in arrival order (preventing DIS history wipes)
        and drop stale frames instead of queueing behind OpenCV DIS.
      * 500 Hz ``/q_robot`` and ``/ur_ft`` callbacks never wait on DIS computation.
  - A camera blackout gap guard clears stale DIS history after extended stream pauses
    so reconnected cameras never compute optical flow against outdated frames.
  - Also reused directly by ``diffusion_pkg`` and ``flow_pkg`` force modes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock
from time import monotonic_ns, perf_counter
from typing import Any

import cv2
import numpy as np
from cam_pkg.msg import SynchronizedImages
from cv_bridge import CvBridge
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from act_pkg.optflow import DISConfig, DISProcessor, VALID_IMAGE_METHODS

JOINT_DOF = 6
WRENCH_DOF = 6
STATE_DOF = JOINT_DOF + WRENCH_DOF
DEFAULT_CLOCK_SKEW_TOLERANCE_SEC = 0.02


@dataclass(frozen=True)
class ForceCalibrationConfig:
    """Stationary bias calibration and physical clipping limits for 6D TCP wrench."""

    samples: int = 60
    clip_force_newton: float = 200.0
    clip_torque_newton_meter: float = 20.0
    maximum_std_force_newton: float = 0.5
    maximum_std_torque_newton_meter: float = 0.05

    def validate(self) -> None:
        if self.samples < 10:
            raise ValueError("F/T calibration requires at least 10 samples")
        for value in (
            self.clip_force_newton,
            self.clip_torque_newton_meter,
            self.maximum_std_force_newton,
            self.maximum_std_torque_newton_meter,
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("Invalid force calibration limit: must be finite and positive")


@dataclass(frozen=True)
class ForceObservationSnapshot:
    """Immutable snapshot of synchronized stereo RGB/DIS, 6D joints, and calibrated 6D F/T.

    Attribute names match ``act_pkg.observation_buffer.ObservationSnapshot`` so
    ``AsyncACTPolicyAdapter``, ``AsyncDP``, and ``AsyncFlow`` consume it via duck typing.
    """

    stamp_ns: int
    state: np.ndarray                         # Shape (12,), float32: [q_robot(6), cal_ft(6)]
    left_rgb: np.ndarray                      # Shape (H, W, 3), uint8
    right_rgb: np.ndarray                     # Shape (H, W, 3), uint8
    force_torque: np.ndarray                  # Shape (6,), float32: calibrated & clipped F/T
    image_age_sec: float = 0.0
    state_age_sec: float = 0.0
    wrench_age_sec: float = 0.0
    left_flow: np.ndarray | None = None       # Shape (H, W, 3), uint8 (DIS mode only)
    right_flow: np.ndarray | None = None      # Shape (H, W, 3), uint8 (DIS mode only)
    receipt_ns: int | None = None             # Monotonic receipt timestamp for Eq. (4)
    image_stamp_ns: int = 0
    state_stamp_ns: int = 0
    wrench_stamp_ns: int = 0
    dis_compute_ms: float = 0.0
    flow_mean_intensity: float = 0.0


class ForceObservationBuffer:
    """Latest-state, synchronized-camera, calibrated-wrench buffer for Force policies."""

    def __init__(
        self,
        node: Any,
        *,
        image_size: tuple[int, int],
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        calibration: ForceCalibrationConfig,
        wrench_topic: str = "/ur_ft",
        image_processing_method: str = "none",
        dis_config: DISConfig | None = None,
        callback_group: Any = None,
        image_callback_group: Any = None,
        state_callback_group: Any = None,
        wrench_callback_group: Any = None,
        clock_skew_tolerance_sec: float = DEFAULT_CLOCK_SKEW_TOLERANCE_SEC,
    ) -> None:
        calibration.validate()
        if not wrench_topic.startswith("/"):
            raise ValueError(f"wrench_topic must be an absolute ROS topic, got {wrench_topic!r}")

        self._node = node
        self._bridge = CvBridge()

        # Isolate OpenCV DIS processing (_dis_lock) from fast latest-payload swaps (_data_lock).
        self._dis_lock = Lock()
        self._data_lock = Lock()

        if len(image_size) != 2:
            raise ValueError(f"image_size must be [width, height], got {image_size}")
        self._width, self._height = int(image_size[0]), int(image_size[1])
        self._max_image_age_sec = float(maximum_image_age_sec)
        self._max_state_age_sec = float(maximum_state_age_sec)
        self._clock_skew_tolerance_sec = max(0.0, float(clock_skew_tolerance_sec))

        if (
            min(self._width, self._height) <= 0
            or not np.isfinite(self._max_image_age_sec)
            or not np.isfinite(self._max_state_age_sec)
            or min(self._max_image_age_sec, self._max_state_age_sec) <= 0.0
        ):
            raise ValueError("Invalid image size or sensor freshness limit")

        # Reset DIS history if camera timestamps pause beyond a genuine blackout gap.
        self._dis_max_gap_ns = round(max(0.25, 2.5 * self._max_image_age_sec) * 1.0e9)

        mode = str(image_processing_method).lower()
        if mode not in VALID_IMAGE_METHODS:
            raise ValueError(
                f"image_processing_method must be one of {VALID_IMAGE_METHODS}, got {mode!r}"
            )
        self._mode = mode
        self._dis_config = dis_config or DISConfig(enabled=(mode == "dis"))

        # Retain baseline_frames + 1 pairs so history[0] is exactly baseline_frames ago.
        self._history: deque[tuple[int, np.ndarray, np.ndarray]] = deque(
            maxlen=self._dis_config.baseline_frames + 1
        )
        self._last_image_stamp_ns: int | None = None
        self._dis_processors: tuple[DISProcessor, DISProcessor] | tuple[()] = (
            (DISProcessor(self._dis_config), DISProcessor(self._dis_config))
            if self._mode == "dis"
            else ()
        )

        # Stationary F/T bias calibration state (protected by _data_lock).
        self._calibration = calibration
        self._calibration_samples: deque[np.ndarray] = deque(maxlen=calibration.samples)
        self._bias: np.ndarray | None = None
        self._last_calibration_std: np.ndarray | None = None

        # Latest validated sensor payloads (protected by _data_lock).
        self._latest_images: tuple[
            int,                                      # img_stamp_ns (ROS clock)
            int,                                      # img_receipt_ns (monotonic clock)
            np.ndarray,                               # left_rgb (uint8 HWC)
            np.ndarray,                               # right_rgb (uint8 HWC)
            tuple[np.ndarray, np.ndarray] | None,     # (left_flow, right_flow)
            float,                                    # dis_compute_ms
            float,                                    # flow_mean_intensity
        ] | None = None
        self._latest_state: tuple[int, int, np.ndarray] | None = None
        self._latest_wrench: tuple[int, int, np.ndarray] | None = None

        # Depth=1 best-effort QoS prevents stale sensor backlog buildup.
        latest_only_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        img_group = image_callback_group if image_callback_group is not None else callback_group
        st_group = state_callback_group if state_callback_group is not None else callback_group
        ft_group = wrench_callback_group if wrench_callback_group is not None else callback_group

        self._subscriptions = (
            node.create_subscription(
                SynchronizedImages,
                "/camera/synchronized_images",
                self._image_callback,
                latest_only_qos,
                callback_group=img_group,
            ),
            node.create_subscription(
                JointState,
                "/q_robot",
                self._state_callback,
                latest_only_qos,
                callback_group=st_group,
            ),
            node.create_subscription(
                Float64MultiArray,
                wrench_topic,
                self._wrench_callback,
                latest_only_qos,
                callback_group=ft_group,
            ),
        )

    @staticmethod
    def _stamp_to_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    @property
    def calibration_progress(self) -> tuple[int, int]:
        with self._data_lock:
            return len(self._calibration_samples), self._calibration.samples

    @property
    def calibrated(self) -> bool:
        with self._data_lock:
            return self._bias is not None

    @property
    def calibration_bias(self) -> np.ndarray | None:
        with self._data_lock:
            return None if self._bias is None else self._bias.copy()

    def reset_dis_history(self) -> None:
        """Clear accumulated DIS frame history without disturbing active subscriptions."""
        with self._dis_lock:
            self._history.clear()
            self._last_image_stamp_ns = None

    def reset_calibration(self) -> None:
        """Clear stationary F/T bias; inference remains blocked until recalibration finishes."""
        with self._data_lock:
            self._calibration_samples.clear()
            self._bias = None
            self._last_calibration_std = None
            self._latest_wrench = None
        self._node.get_logger().warning(
            "F/T calibration reset; inference blocked until stationary recalibration completes."
        )

    def _decode_rgb(self, image_msg: Any) -> np.ndarray:
        rgb = self._bridge.imgmsg_to_cv2(image_msg, desired_encoding="rgb8")
        if rgb.shape[:2] != (self._height, self._width):
            rgb = cv2.resize(
                rgb,
                (self._width, self._height),
                interpolation=cv2.INTER_AREA,
            )
        if rgb.shape != (self._height, self._width, 3) or rgb.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 RGB {(self._height, self._width, 3)}, "
                f"got shape={rgb.shape} dtype={rgb.dtype}"
            )
        return np.ascontiguousarray(rgb).copy()

    def _image_callback(self, message: SynchronizedImages) -> None:
        receipt = monotonic_ns()
        try:
            stamp_ns = self._stamp_to_ns(message.header.stamp)
            if stamp_ns <= 0:
                raise ValueError("Missing or non-positive synchronized camera timestamp")

            left_rgb = self._decode_rgb(message.image1)
            right_rgb = self._decode_rgb(message.image2)

            dis_ms = 0.0
            flow_mean = 0.0
            with self._dis_lock:
                if self._last_image_stamp_ns is not None:
                    gap_ns = stamp_ns - self._last_image_stamp_ns
                    if gap_ns == 0:
                        return
                    if gap_ns < 0 or gap_ns > self._dis_max_gap_ns:
                        self._history.clear()
                self._last_image_stamp_ns = stamp_ns
                self._history.append((stamp_ns, left_rgb, right_rgb))

                flow_pair: tuple[np.ndarray, np.ndarray] | None = None
                if self._mode == "dis" and len(self._history) == self._history.maxlen:
                    dis_start = perf_counter()
                    _, baseline_left, baseline_right = self._history[0]
                    left_flow = self._dis_processors[0].process(baseline_left, left_rgb)
                    right_flow = self._dis_processors[1].process(baseline_right, right_rgb)
                    dis_ms = (perf_counter() - dis_start) * 1000.0
                    flow_mean = 0.5 * (float(left_flow.mean()) + float(right_flow.mean()))
                    flow_pair = (left_flow, right_flow)

            with self._data_lock:
                if self._latest_images is None or stamp_ns >= self._latest_images[0]:
                    self._latest_images = (
                        stamp_ns,
                        receipt,
                        left_rgb,
                        right_rgb,
                        flow_pair,
                        dis_ms,
                        flow_mean,
                    )
        except Exception as error:
            self._node.get_logger().warning(f"Force ACT camera/DIS processing failed: {error}")

    def _state_callback(self, message: JointState) -> None:
        if len(message.position) < JOINT_DOF:
            return
        joints = np.asarray(message.position[:JOINT_DOF], dtype=np.float32)
        if not np.isfinite(joints).all():
            return

        receipt = monotonic_ns()
        stamp_ns = self._stamp_to_ns(message.header.stamp)
        if stamp_ns <= 0:
            stamp_ns = self._node.get_clock().now().nanoseconds

        with self._data_lock:
            self._latest_state = (stamp_ns, receipt, joints.copy())

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) != WRENCH_DOF:
            return
        wrench = np.asarray(message.data, dtype=np.float32)
        if not np.isfinite(wrench).all():
            return

        receipt = monotonic_ns()
        stamp_ns = self._node.get_clock().now().nanoseconds
        completed_bias: np.ndarray | None = None

        with self._data_lock:
            self._latest_wrench = (stamp_ns, receipt, wrench.copy())
            if self._bias is None:
                self._calibration_samples.append(wrench.copy())
                if len(self._calibration_samples) >= self._calibration.samples:
                    window = np.stack(self._calibration_samples, axis=0)
                    std = window.std(axis=0, dtype=np.float64)
                    self._last_calibration_std = std
                    force_ok = bool(np.all(std[:3] <= self._calibration.maximum_std_force_newton))
                    torque_ok = bool(
                        np.all(std[3:] <= self._calibration.maximum_std_torque_newton_meter)
                    )
                    if force_ok and torque_ok:
                        self._bias = window.mean(axis=0, dtype=np.float64).astype(np.float32)
                        completed_bias = self._bias.copy()

        if completed_bias is not None:
            bias_str = np.array2string(completed_bias, precision=3, suppress_small=True)
            self._node.get_logger().info(
                f"F/T stationary bias calibration completed | bias={bias_str}"
            )

    def snapshot(self) -> ForceObservationSnapshot:
        """Return a fresh, validated 12D Force-ACT snapshot or raise RuntimeError."""
        with self._data_lock:
            image_entry = self._latest_images
            state_entry = self._latest_state
            wrench_entry = self._latest_wrench
            bias = None if self._bias is None else self._bias.copy()
            cal_count = len(self._calibration_samples)
            cal_std = (
                None if self._last_calibration_std is None else self._last_calibration_std.copy()
            )
            # Sample the ROS clock inside _data_lock so 500 Hz updates cannot outpace now_ros_ns.
            now_ros_ns = self._node.get_clock().now().nanoseconds

        missing = [
            name
            for name, entry in (
                ("/camera/synchronized_images", image_entry),
                ("/q_robot", state_entry),
                ("wrench", wrench_entry),
            )
            if entry is None
        ]
        if missing:
            raise RuntimeError(f"Waiting for sensor stream(s): {', '.join(missing)}")

        if bias is None:
            if cal_std is not None:
                raise RuntimeError(
                    f"F/T stationary calibration waiting for quiet window "
                    f"({cal_count}/{self._calibration.samples}, "
                    f"max_f_std={float(cal_std[:3].max()):.3f}N/"
                    f"{self._calibration.maximum_std_force_newton:.3f}N, "
                    f"max_t_std={float(cal_std[3:].max()):.4f}Nm/"
                    f"{self._calibration.maximum_std_torque_newton_meter:.4f}Nm)"
                )
            raise RuntimeError(
                f"F/T calibration collecting samples ({cal_count}/{self._calibration.samples})"
            )

        assert image_entry is not None and state_entry is not None and wrench_entry is not None
        (
            img_stamp_ns,
            img_receipt_ns,
            left_rgb,
            right_rgb,
            flow_pair,
            dis_ms,
            flow_mean,
        ) = image_entry
        state_stamp_ns, state_receipt_ns, joints = state_entry
        wrench_stamp_ns, _wrench_receipt_ns, raw_wrench = wrench_entry

        if self._mode == "dis" and flow_pair is None:
            raise RuntimeError(
                f"DIS optical-flow history warming up "
                f"(need {self._dis_config.baseline_frames + 1} frames)"
            )

        image_age_sec = (now_ros_ns - img_stamp_ns) * 1.0e-9
        state_age_sec = (now_ros_ns - state_stamp_ns) * 1.0e-9
        wrench_age_sec = (now_ros_ns - wrench_stamp_ns) * 1.0e-9

        min_age = min(image_age_sec, state_age_sec, wrench_age_sec)
        if min_age < -self._clock_skew_tolerance_sec:
            raise RuntimeError(
                f"Future sensor timestamp beyond skew tolerance: "
                f"image_age={image_age_sec:.3f}s, state_age={state_age_sec:.3f}s, "
                f"wrench_age={wrench_age_sec:.3f}s"
            )
        image_age_sec = max(0.0, image_age_sec)
        state_age_sec = max(0.0, state_age_sec)
        wrench_age_sec = max(0.0, wrench_age_sec)

        if (
            image_age_sec > self._max_image_age_sec
            or state_age_sec > self._max_state_age_sec
            or wrench_age_sec > self._max_state_age_sec
        ):
            raise RuntimeError(
                f"Stale sensor data: image_age={image_age_sec:.3f}s "
                f"(limit={self._max_image_age_sec:.3f}s), "
                f"state_age={state_age_sec:.3f}s, wrench_age={wrench_age_sec:.3f}s "
                f"(limit={self._max_state_age_sec:.3f}s)"
            )

        # Bias-zero and physically clip F/T before concatenating into 12D observation.state.
        calibrated_ft = (raw_wrench - bias).astype(np.float32)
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
        state_12d = np.concatenate((joints, calibrated_ft)).astype(np.float32)

        left_flow, right_flow = (
            (None, None) if flow_pair is None else (flow_pair[0].copy(), flow_pair[1].copy())
        )
        receipt_ns = img_receipt_ns if img_receipt_ns > 0 else state_receipt_ns

        return ForceObservationSnapshot(
            stamp_ns=max(img_stamp_ns, state_stamp_ns, wrench_stamp_ns),
            state=state_12d,
            left_rgb=left_rgb.copy(),
            right_rgb=right_rgb.copy(),
            force_torque=calibrated_ft.copy(),
            image_age_sec=image_age_sec,
            state_age_sec=max(state_age_sec, wrench_age_sec),
            wrench_age_sec=wrench_age_sec,
            left_flow=left_flow,
            right_flow=right_flow,
            receipt_ns=receipt_ns,
            image_stamp_ns=img_stamp_ns,
            state_stamp_ns=max(state_stamp_ns, wrench_stamp_ns),
            wrench_stamp_ns=wrench_stamp_ns,
            dis_compute_ms=dis_ms,
            flow_mean_intensity=flow_mean,
        )