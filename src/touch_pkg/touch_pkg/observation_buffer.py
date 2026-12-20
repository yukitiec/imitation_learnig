"""Calibrated 12D force observations with synchronized optional DIS images.

Force calibration is performed before policy normalization. Optical flow is
computed from synchronized RGB pairs using the same DISProcessor as conversion.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from threading import RLock
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from cam_pkg.msg import SynchronizedImages
from act_pkg.observation_buffer import ObservationSnapshot
from act_pkg.optflow import DISConfig, DISProcessor


@dataclass(frozen=True)
class ForceCalibrationConfig:
    samples: int = 60
    clip_force_newton: float = 200.0
    clip_torque_newton_meter: float = 20.0
    maximum_std_force_newton: float = 0.5
    maximum_std_torque_newton_meter: float = 0.05

    def validate(self):
        if self.samples < 10:
            raise ValueError('F/T calibration requires at least ten samples')
        for value in (self.clip_force_newton, self.clip_torque_newton_meter,
                      self.maximum_std_force_newton, self.maximum_std_torque_newton_meter):
            if not np.isfinite(value) or value <= 0:
                raise ValueError('Invalid force calibration limit')


class ForceObservationBuffer:
    def __init__(self, node, *, image_size, maximum_image_age_sec,
                 maximum_state_age_sec, calibration, wrench_topic='/ur_ft',
                 image_processing_method='none', dis_config=None, callback_group=None):
        calibration.validate()
        if not wrench_topic.startswith('/'):
            raise ValueError('wrench_topic must be absolute')
        self._node = node
        self._bridge = CvBridge()
        self._lock = RLock()
        self._width, self._height = map(int, image_size)
        self._image_age = float(maximum_image_age_sec)
        self._state_age = float(maximum_state_age_sec)
        if (min(self._width, self._height) <= 0 or
                not np.isfinite(self._image_age) or not np.isfinite(self._state_age) or
                min(self._image_age, self._state_age) <= 0):
            raise ValueError('Invalid image size or freshness limit')
        if image_processing_method not in ('none', 'dis'):
            raise ValueError('image_processing_method must be none or dis')
        self._mode = image_processing_method
        self._dis = dis_config or DISConfig(enabled=self._mode == 'dis')
        self._history = deque(maxlen=self._dis.baseline_frames + 1)
        self._processors = ((DISProcessor(self._dis), DISProcessor(self._dis))
                            if self._mode == 'dis' else ())
        self._calibration = calibration
        self._calibration_samples = deque(maxlen=calibration.samples)
        self._bias = None
        self._images = None
        self._state = None
        self._wrench = None
        qos = rclpy.qos.qos_profile_sensor_data
        self._subscriptions = (
            node.create_subscription(SynchronizedImages, '/camera/synchronized_images',
                                     self._image_callback, qos, callback_group=callback_group),
            node.create_subscription(JointState, '/q_robot', self._state_callback,
                                     qos, callback_group=callback_group),
            node.create_subscription(Float64MultiArray, wrench_topic, self._wrench_callback,
                                     qos, callback_group=callback_group),
        )

    @staticmethod
    def _stamp(stamp):
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    @property
    def calibration_progress(self):
        with self._lock:
            return len(self._calibration_samples), self._calibration.samples

    @property
    def calibrated(self):
        with self._lock:
            return self._bias is not None

    @property
    def calibration_bias(self):
        with self._lock:
            return None if self._bias is None else self._bias.copy()

    def reset_calibration(self):
        with self._lock:
            self._calibration_samples.clear()
            self._bias = None
            self._wrench = None
        self._node.get_logger().warning('F/T calibration reset; inference blocked until recalibrated')

    def _image_callback(self, message):
        try:
            stamp = self._stamp(message.header.stamp)
            if stamp <= 0:
                raise ValueError('Missing synchronized camera timestamp')
            images = []
            for raw in (message.image1, message.image2):
                rgb = self._bridge.imgmsg_to_cv2(raw, desired_encoding='rgb8')
                if rgb.shape[:2] != (self._height, self._width):
                    rgb = cv2.resize(rgb, (self._width, self._height),
                                     interpolation=cv2.INTER_AREA)
                if rgb.shape != (self._height, self._width, 3):
                    raise ValueError('Invalid synchronized RGB image')
                images.append(np.ascontiguousarray(rgb).copy())
            with self._lock:
                if self._images is not None and stamp <= self._images[0]:
                    self._history.clear()
                self._history.append((stamp, *images))
                flow = None
                if self._mode == 'dis' and len(self._history) == self._history.maxlen:
                    previous = self._history[0]
                    flow = (self._processors[0].process(previous[1], images[0]),
                            self._processors[1].process(previous[2], images[1]))
                self._images = (stamp, images[0], images[1], flow)
        except Exception as error:
            self._node.get_logger().warning(f'Force ACT camera/DIS processing failed: {error}')

    def _state_callback(self, message):
        if len(message.position) < 6:
            return
        value = np.asarray(message.position[:6], dtype=np.float32)
        if not np.isfinite(value).all():
            return
        stamp = self._stamp(message.header.stamp) or self._node.get_clock().now().nanoseconds
        with self._lock:
            self._state = (stamp, value.copy())

    def _wrench_callback(self, message):
        if len(message.data) != 6:
            return
        value = np.asarray(message.data, dtype=np.float32)
        if not np.isfinite(value).all():
            return
        stamp = self._node.get_clock().now().nanoseconds
        with self._lock:
            self._wrench = (stamp, value.copy())
            if self._bias is not None:
                return
            self._calibration_samples.append(value.copy())
            if len(self._calibration_samples) < self._calibration.samples:
                return
            window = np.stack(self._calibration_samples)
            std = window.std(axis=0, dtype=np.float64)
            if (np.all(std[:3] <= self._calibration.maximum_std_force_newton) and
                    np.all(std[3:] <= self._calibration.maximum_std_torque_newton_meter)):
                self._bias = window.mean(axis=0, dtype=np.float64).astype(np.float32)
                self._node.get_logger().info('F/T stationary bias calibration completed')

    def snapshot(self):
        now = self._node.get_clock().now().nanoseconds
        with self._lock:
            if self._images is None or self._state is None or self._wrench is None:
                raise RuntimeError('Waiting for synchronized cameras, robot state and F/T')
            if self._bias is None:
                raise RuntimeError('F/T calibration incomplete')
            image_stamp, left, right, flow = self._images
            state_stamp, joints = self._state
            wrench_stamp, wrench = self._wrench
            bias = self._bias.copy()
            left, right, joints, wrench = (left.copy(), right.copy(), joints.copy(), wrench.copy())
            if self._mode == 'dis' and flow is None:
                raise RuntimeError('DIS history warming up')
            lf, rf = ((None, None) if flow is None else (flow[0].copy(), flow[1].copy()))
        ia = (now - image_stamp) * 1e-9
        sa = (now - state_stamp) * 1e-9
        wa = (now - wrench_stamp) * 1e-9
        if (min(ia, sa, wa) < 0 or ia > self._image_age or
                sa > self._state_age or wa > self._state_age):
            raise RuntimeError('Stale or future force-conditioned observation')
        ft = wrench - bias
        ft[:3] = np.clip(ft[:3], -self._calibration.clip_force_newton,
                         self._calibration.clip_force_newton)
        ft[3:] = np.clip(ft[3:], -self._calibration.clip_torque_newton_meter,
                         self._calibration.clip_torque_newton_meter)
        state = np.concatenate((joints, ft)).astype(np.float32)
        return ObservationSnapshot(max(image_stamp, state_stamp, wrench_stamp),
                                   state, left, right, force_torque=ft,
                                   image_age_sec=ia, state_age_sec=max(sa, wa),
                                   left_flow=lf, right_flow=rf)
