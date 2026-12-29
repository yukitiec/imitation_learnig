"""Thread-safe ROS 2 sensor buffer with optional real-time DIS optical flow.

Design notes:
  - Baseline ACT consumes 6D robot joint angles (``/q_robot``) and synchronized
    stereo images (``/camera/synchronized_images``).
  - Camera and joint-state subscriptions should run in separate
    ``MutuallyExclusiveCallbackGroup`` instances with ``depth=1`` SensorData QoS:
      * Camera callbacks execute strictly in arrival order (preventing DIS
        history resets from concurrent out-of-order threads) and drop old frames
        rather than building backlog.
      * High-rate 500 Hz ``/q_robot`` callbacks never wait on OpenCV DIS.
  - ``snapshot()`` reads the ROS clock *inside* ``_data_lock`` and tolerates small
    inter-node clock skew so 500 Hz state updates cannot trigger false future-timestamp
    errors.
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

from .optflow import DISConfig, DISProcessor, VALID_IMAGE_METHODS

JOINT_DOF = 6
DEFAULT_CLOCK_SKEW_TOLERANCE_SEC = 0.02


@dataclass(frozen=True)
class ObservationSnapshot:
    """Immutable snapshot of synchronized visual and proprioceptive observations."""

    stamp_ns: int
    state: np.ndarray
    left_rgb: np.ndarray
    right_rgb: np.ndarray
    ee_pose: np.ndarray | None = None
    ee_twist: np.ndarray | None = None
    force_torque: np.ndarray | None = None
    image_age_sec: float = 0.0
    state_age_sec: float = 0.0
    left_flow: np.ndarray | None = None
    right_flow: np.ndarray | None = None
    receipt_ns: int | None = None
    image_stamp_ns: int = 0
    state_stamp_ns: int = 0
    dis_compute_ms: float = 0.0
    flow_mean_intensity: float = 0.0


class ObservationBuffer:
    """Latest-state, synchronized-camera buffer for baseline ACT deployment."""

    def __init__(
        self,
        node: Any,
        *,
        image_size: tuple[int, int],
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        use_ee_pose: bool = False,
        use_ee_twist: bool = False,
        use_ft: bool = False,
        image_processing_method: str = "none",
        dis_config: DISConfig | None = None,
        callback_group: Any = None,
        image_callback_group: Any = None,
        state_callback_group: Any = None,
        clock_skew_tolerance_sec: float = DEFAULT_CLOCK_SKEW_TOLERANCE_SEC,
    ) -> None:
        if use_ee_pose or use_ee_twist or use_ft:
            raise ValueError(
                "Baseline ACT runtime supports only 6D q_robot; "
                "use touch_pkg for wrench/auxiliary sensor conditioning."
            )

        self._node = node
        self._bridge = CvBridge()

        # _dis_lock serializes DIS history/OpenCV engines; _data_lock guards only fast swaps.
        self._dis_lock = Lock()
        self._data_lock = Lock()

        if len(image_size) != 2:
            raise ValueError(f"image_size must be [width, height], got {image_size}")
        self._width, self._height = int(image_size[0]), int(image_size[1])
        if self._width <= 0 or self._height <= 0:
            raise ValueError(f"image_size entries must be positive, got {image_size}")

        self._max_image_age_sec = float(maximum_image_age_sec)
        self._max_state_age_sec = float(maximum_state_age_sec)
        if self._max_image_age_sec <= 0.0 or self._max_state_age_sec <= 0.0:
            raise ValueError("maximum_image_age_sec and maximum_state_age_sec must be positive")
        self._clock_skew_tolerance_sec = max(0.0, float(clock_skew_tolerance_sec))

        mode = str(image_processing_method).lower()
        if mode not in VALID_IMAGE_METHODS:
            raise ValueError(
                f"image_processing_method must be one of {VALID_IMAGE_METHODS}, got {mode!r}"
            )
        self._mode = mode
        self._dis_config = dis_config or DISConfig(enabled=(mode == "dis"))

        # Maintain baseline_frames + 1 frames so history[0] is exactly baseline_frames ago.
        self._history: deque[tuple[int, np.ndarray, np.ndarray]] = deque(
            maxlen=self._dis_config.baseline_frames + 1
        )
        self._last_image_stamp_ns: int | None = None
        self._dis_processors: tuple[DISProcessor, DISProcessor] | tuple[()] = (
            (DISProcessor(self._dis_config), DISProcessor(self._dis_config))
            if self._mode == "dis"
            else ()
        )

        # Latest validated payloads protected by _data_lock.
        self._latest_images: tuple[
            int,                                      # img_stamp_ns (ROS clock)
            int,                                      # img_receipt_ns (monotonic clock)
            np.ndarray,                               # left_rgb
            np.ndarray,                               # right_rgb
            tuple[np.ndarray, np.ndarray] | None,     # (left_flow, right_flow)
            float,                                    # dis_compute_ms
            float,                                    # flow_mean_intensity
        ] | None = None
        self._latest_state: tuple[int, int, np.ndarray] | None = None

        # Depth=1 best-effort QoS prevents stale camera frame backlogs during DIS computation.
        latest_only_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        img_group = image_callback_group if image_callback_group is not None else callback_group
        st_group = state_callback_group if state_callback_group is not None else callback_group

        self._subscriptions = [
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
        ]

    @staticmethod
    def _stamp_to_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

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
                raise ValueError("Missing or non-positive synchronized image timestamp")

            left_rgb = self._decode_rgb(message.image1)
            right_rgb = self._decode_rgb(message.image2)

            dis_ms = 0.0
            flow_mean = 0.0
            with self._dis_lock:
                if self._last_image_stamp_ns is not None and stamp_ns <= self._last_image_stamp_ns:
                    # Only clear history on a genuine backward clock jump; ignore duplicates.
                    if stamp_ns == self._last_image_stamp_ns:
                        return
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
                # Never overwrite a newer camera pair with an older one.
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
            self._node.get_logger().warning(f"Camera/DIS processing failed: {error}")

    def _state_callback(self, message: JointState) -> None:
        if len(message.position) < JOINT_DOF:
            return
        state = np.asarray(message.position[:JOINT_DOF], dtype=np.float32)
        if not np.isfinite(state).all():
            return

        receipt = monotonic_ns()
        stamp_ns = self._stamp_to_ns(message.header.stamp)
        if stamp_ns <= 0:
            stamp_ns = self._node.get_clock().now().nanoseconds

        with self._data_lock:
            self._latest_state = (stamp_ns, receipt, state.copy())

    def snapshot(self) -> ObservationSnapshot:
        """Return a fresh, validated observation snapshot or raise RuntimeError."""
        with self._data_lock:
            image_entry = self._latest_images
            state_entry = self._latest_state
            # Sample the ROS clock *inside* the lock so a concurrent 500 Hz /q_robot update
            # cannot produce a timestamp newer than now_ros_ns.
            now_ros_ns = self._node.get_clock().now().nanoseconds

        if image_entry is None and state_entry is None:
            raise RuntimeError("Waiting for /camera/synchronized_images and /q_robot")
        if image_entry is None:
            raise RuntimeError("Waiting for /camera/synchronized_images")
        if state_entry is None:
            raise RuntimeError("Waiting for /q_robot")

        (
            img_stamp_ns,
            img_receipt_ns,
            left_rgb,
            right_rgb,
            flow_pair,
            dis_ms,
            flow_mean,
        ) = image_entry
        state_stamp_ns, state_receipt_ns, q_robot = state_entry

        if self._mode == "dis" and flow_pair is None:
            raise RuntimeError(
                f"DIS optical-flow history warming up "
                f"(need {self._dis_config.baseline_frames + 1} frames)"
            )

        image_age_sec = (now_ros_ns - img_stamp_ns) * 1.0e-9
        state_age_sec = (now_ros_ns - state_stamp_ns) * 1.0e-9

        # Tolerate tiny inter-process ROS clock skew, but reject genuinely future stamps.
        if (
            image_age_sec < -self._clock_skew_tolerance_sec
            or state_age_sec < -self._clock_skew_tolerance_sec
        ):
            raise RuntimeError(
                f"Future sensor timestamp beyond skew tolerance: "
                f"image_age={image_age_sec:.3f}s, state_age={state_age_sec:.3f}s"
            )
        image_age_sec = max(0.0, image_age_sec)
        state_age_sec = max(0.0, state_age_sec)

        if image_age_sec > self._max_image_age_sec or state_age_sec > self._max_state_age_sec:
            raise RuntimeError(
                f"Stale sensor data: image_age={image_age_sec:.3f}s "
                f"(limit={self._max_image_age_sec:.3f}s), "
                f"state_age={state_age_sec:.3f}s (limit={self._max_state_age_sec:.3f}s)"
            )

        left_flow, right_flow = (
            (None, None) if flow_pair is None else (flow_pair[0].copy(), flow_pair[1].copy())
        )

        # Anchor plan timing to image receipt time (primary observation origin), bounded by
        # state receipt time so source_ns stays aligned with the camera pair.
        receipt_ns = img_receipt_ns if img_receipt_ns > 0 else state_receipt_ns

        return ObservationSnapshot(
            stamp_ns=max(img_stamp_ns, state_stamp_ns),
            state=q_robot.copy(),
            left_rgb=left_rgb.copy(),
            right_rgb=right_rgb.copy(),
            image_age_sec=image_age_sec,
            state_age_sec=state_age_sec,
            left_flow=left_flow,
            right_flow=right_flow,
            receipt_ns=receipt_ns,
            image_stamp_ns=img_stamp_ns,
            state_stamp_ns=state_stamp_ns,
            dis_compute_ms=dis_ms,
            flow_mean_intensity=flow_mean,
        )