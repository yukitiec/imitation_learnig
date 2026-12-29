"""Thread-safe ROS 2 sensor buffer with optional real-time DIS optical flow.

Design notes:
  - Baseline ACT consumes 6D robot joint angles (``/q_robot``) and synchronized
    stereo images (``/camera/synchronized_images``).
  - When ``image_processing_method == 'dis'``, optical flow is computed against the
    frame captured exactly ``dis_baseline_frames`` pairs earlier. Inference is blocked
    until that history exists rather than feeding fabricated zero-flow frames.
  - DIS computation is isolated under ``_dis_lock`` so high-rate ``/q_robot`` callbacks
    and ``snapshot()`` calls never stall during optical-flow calculation.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock
from time import monotonic_ns
from typing import Any

import cv2
import numpy as np
import rclpy
from cam_pkg.msg import SynchronizedImages
from cv_bridge import CvBridge
from sensor_msgs.msg import JointState

from .optflow import DISConfig, DISProcessor, VALID_IMAGE_METHODS

JOINT_DOF = 6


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
    ) -> None:
        if use_ee_pose or use_ee_twist or use_ft:
            raise ValueError(
                "Baseline ACT runtime supports only 6D q_robot; "
                "use touch_pkg for wrench/auxiliary sensor conditioning."
            )

        self._node = node
        self._bridge = CvBridge()

        # Separate locks: _dis_lock serializes OpenCV DIS engines and camera history;
        # _data_lock protects only fast reference swaps for latest images and joint state.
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

        mode = str(image_processing_method).lower()
        if mode not in VALID_IMAGE_METHODS:
            raise ValueError(
                f"image_processing_method must be one of {VALID_IMAGE_METHODS}, got {mode!r}"
            )
        self._mode = mode
        self._dis_config = dis_config or DISConfig(enabled=(mode == "dis"))

        # Maintain baseline_frames + 1 entries so history[0] is exactly baseline_frames ago.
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
            int,
            int,
            np.ndarray,
            np.ndarray,
            tuple[np.ndarray, np.ndarray] | None,
        ] | None = None
        self._latest_state: tuple[int, int, np.ndarray] | None = None

        qos = rclpy.qos.qos_profile_sensor_data
        self._subscriptions = [
            node.create_subscription(
                SynchronizedImages,
                "/camera/synchronized_images",
                self._image_callback,
                qos,
                callback_group=callback_group,
            ),
            node.create_subscription(
                JointState,
                "/q_robot",
                self._state_callback,
                qos,
                callback_group=callback_group,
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

            # Serialize history updates and OpenCV DIS computation without blocking /q_robot.
            with self._dis_lock:
                if self._last_image_stamp_ns is not None and stamp_ns <= self._last_image_stamp_ns:
                    # Clock discontinuity or out-of-order camera frame: reset DIS baseline history.
                    self._history.clear()
                self._last_image_stamp_ns = stamp_ns
                self._history.append((stamp_ns, left_rgb, right_rgb))

                flow_pair: tuple[np.ndarray, np.ndarray] | None = None
                if self._mode == "dis" and len(self._history) == self._history.maxlen:
                    _, baseline_left, baseline_right = self._history[0]
                    flow_pair = (
                        self._dis_processors[0].process(baseline_left, left_rgb),
                        self._dis_processors[1].process(baseline_right, right_rgb),
                    )

            with self._data_lock:
                self._latest_images = (stamp_ns, receipt, left_rgb, right_rgb, flow_pair)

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
        now_ros_ns = self._node.get_clock().now().nanoseconds

        with self._data_lock:
            image_entry = self._latest_images
            state_entry = self._latest_state

        if image_entry is None or state_entry is None:
            raise RuntimeError("Waiting for synchronized camera frames and /q_robot state")

        img_stamp_ns, img_receipt_ns, left_rgb, right_rgb, flow_pair = image_entry
        state_stamp_ns, state_receipt_ns, q_robot = state_entry

        if self._mode == "dis" and flow_pair is None:
            raise RuntimeError("DIS optical-flow history is still warming up")

        image_age_sec = (now_ros_ns - img_stamp_ns) * 1.0e-9
        state_age_sec = (now_ros_ns - state_stamp_ns) * 1.0e-9

        if image_age_sec < 0.0 or state_age_sec < 0.0:
            raise RuntimeError(
                f"Future sensor timestamp detected: image_age={image_age_sec:.3f}s, "
                f"state_age={state_age_sec:.3f}s"
            )
        if image_age_sec > self._max_image_age_sec or state_age_sec > self._max_state_age_sec:
            raise RuntimeError(
                f"Stale sensor data: image_age={image_age_sec:.3f}s "
                f"(limit={self._max_image_age_sec:.3f}s), "
                f"state_age={state_age_sec:.3f}s (limit={self._max_state_age_sec:.3f}s)"
            )

        left_flow, right_flow = (
            (None, None) if flow_pair is None else (flow_pair[0].copy(), flow_pair[1].copy())
        )

        # Anchor receipt_ns to image receipt time (the primary visual observation timestamp)
        # bounded by state receipt time so the plan never predates its sensor origin.
        receipt_ns = max(img_receipt_ns, state_receipt_ns)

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
        )