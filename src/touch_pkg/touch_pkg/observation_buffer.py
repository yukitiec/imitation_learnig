from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from threading import RLock

import numpy as np
import rclpy
from std_msgs.msg import Float64MultiArray

from act_pkg.observation_buffer import ObservationBuffer, ObservationSnapshot

DOF = 6


@dataclass(frozen=True)
class ForceCalibrationConfig:
    samples: int = 60
    clip_force_newton: float = 200.0
    clip_torque_newton_meter: float = 20.0
    maximum_std_force_newton: float = 0.5
    maximum_std_torque_newton_meter: float = 0.05


class ForceObservationBuffer:
    """ACT observation buffer plus startup F/T bias calibration.

    The first unique `/ur_ft` samples are accepted only if their calibration
    window is stationary. Policy snapshots are blocked until calibration is
    complete. The returned state is exactly `[q_robot, calibrated_ft]` and stays
    in physical units; LeRobot applies checkpoint normalization.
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
        image_processing_method: str = "none",
        dis_config=None,
        callback_group=None,
    ) -> None:
        if calibration.samples < 10:
            raise ValueError("force calibration requires at least 10 samples")
        self._node = node
        self._configuration = calibration
        self._lock = RLock()
        self._samples: deque[np.ndarray] = deque(maxlen=calibration.samples)
        self._bias: np.ndarray | None = None
        self._last_ft: np.ndarray | None = None
        self._base = ObservationBuffer(
            node,
            image_size=image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            use_ee_pose=False,
            use_ee_twist=False,
            use_ft=False,
            image_processing_method=image_processing_method,
            dis_config=dis_config,
            callback_group=callback_group,
        )
        self._calibration_subscription = node.create_subscription(
            Float64MultiArray,
            wrench_topic,
            self._wrench_callback,
            rclpy.qos.qos_profile_sensor_data,
            callback_group=callback_group,
        )

    @property
    def calibrated(self) -> bool:
        with self._lock:
            return self._bias is not None

    @property
    def calibration_progress(self) -> tuple[int, int]:
        with self._lock:
            return len(self._samples), self._configuration.samples

    def reset_calibration(self) -> None:
        with self._lock:
            self._samples.clear()
            self._bias = None
            self._last_ft = None

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        value = np.asarray(message.data, dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        with self._lock:
            self._last_ft = value.copy()
            if self._bias is not None:
                return
            self._samples.append(value.copy())
            if len(self._samples) != self._configuration.samples:
                return
            window = np.stack(self._samples)
            std = window.std(axis=0)
            force_ok = np.all(std[:3] <= self._configuration.maximum_std_force_newton)
            torque_ok = np.all(
                std[3:] <= self._configuration.maximum_std_torque_newton_meter
            )
            if force_ok and torque_ok:
                self._bias = window.mean(axis=0).astype(np.float32)
                self._node.get_logger().info(
                    f"F/T calibration complete: bias={self._bias.tolist()}"
                )
            else:
                # Sliding window remains active until a stationary interval is seen.
                self._node.get_logger().warning(
                    "F/T calibration window is not stationary: "
                    f"std={std.tolist()}"
                )

    def snapshot(self) -> ObservationSnapshot:
        base = self._base.snapshot()
        with self._lock:
            bias = None if self._bias is None else self._bias.copy()
            raw = None if self._last_ft is None else self._last_ft.copy()
        if bias is None:
            count, required = self.calibration_progress
            raise RuntimeError(f"F/T calibration incomplete: {count}/{required}")
        if raw is None:
            raise RuntimeError("No F/T sample received")
        if base.state.shape != (DOF,):
            raise RuntimeError(f"Expected q_robot shape (6,), got {base.state.shape}")
        ft = raw - bias
        ft[:3] = np.clip(
            ft[:3],
            -self._configuration.clip_force_newton,
            self._configuration.clip_force_newton,
        )
        ft[3:] = np.clip(
            ft[3:],
            -self._configuration.clip_torque_newton_meter,
            self._configuration.clip_torque_newton_meter,
        )
        state = np.concatenate((base.state.astype(np.float32), ft)).astype(np.float32)
        if state.shape != (12,) or not np.isfinite(state).all():
            raise RuntimeError("Invalid force-conditioned observation.state")
        return replace(base, state=state, force_torque=ft)
