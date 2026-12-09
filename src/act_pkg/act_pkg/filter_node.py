from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

DOF = 6


@dataclass
class FirstOrderLowPass:
    """Stateful first-order low-pass filter for a regularly sampled vector."""

    cutoff_hz: float
    value: np.ndarray
    initialized: bool = False

    def reset(self) -> None:
        self.value.fill(0.0)
        self.initialized = False

    def update(self, sample: np.ndarray, dt: float) -> np.ndarray:
        if not self.initialized:
            self.value = sample.copy()
            self.initialized = True
            return self.value.copy()

        alpha = 1.0 - np.exp(-2.0 * np.pi * self.cutoff_hz * dt)
        self.value += alpha * (sample - self.value)
        return self.value.copy()


class ACTCommandFilterNode(Node):
    """Validate and condition ACT velocity predictions before the UR driver."""

    def __init__(self) -> None:
        super().__init__("act_command_filter_node")

        self.control_rate_hz = float(
            self.declare_parameter("control_rate_hz", 100.0).value
        )
        # Five nominal periods at 20 Hz. This tolerates ordinary inference and
        # scheduler jitter while still stopping promptly on a lost command stream.
        self.command_timeout_sec = float(
            self.declare_parameter("command_timeout_sec", 0.25).value
        )
        self.cutoff_hz = float(
            self.declare_parameter("action_lowpass_hz", 20.0).value
        )
        self.velocity_limit = self._six_positive_parameter(
            "maximum_joint_velocity", [0.25, 0.25, 0.25, 0.5, 0.5, 0.5]
        )
        self.acceleration_limit = self._six_positive_parameter(
            "maximum_joint_acceleration", [0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
        )
        self.start_armed = bool(
            self.declare_parameter("start_armed", False).value
        )
        self._validate_parameters()

        self.filter = FirstOrderLowPass(
            self.cutoff_hz, np.zeros(DOF, dtype=np.float64)
        )
        self.latest_raw = np.zeros(DOF, dtype=np.float64)
        self.previous_command = np.zeros(DOF, dtype=np.float64)
        self.latest_raw_time_ns: int | None = None
        self.last_control_time_ns = self.get_clock().now().nanoseconds
        self.armed = False
        self.stop_latched = False

        self.command_publisher = self.create_publisher(
            Float64MultiArray, "/robot_qdot_cmd", 10
        )
        self.status_publisher = self.create_publisher(
            String, "/learning_controller/filter_status", 10
        )
        self.armed_publisher = self.create_publisher(
            Bool, "/learning_controller/armed", 10
        )
        self.raw_subscription = self.create_subscription(
            Float64MultiArray, "/learned_qdot_raw", self._raw_callback, 10
        )
        self.arm_service = self.create_service(
            SetBool, "/learning_controller/arm", self._arm_callback
        )
        self.reset_service = self.create_service(
            Trigger, "/learning_controller/reset_stop", self._reset_callback
        )
        self.timer = self.create_timer(1.0 / self.control_rate_hz, self._control)

        self._publish_zero()
        self._publish_state("DISARMED")
        self.get_logger().warning(
            "ACT command filter started DISARMED. It provides finite-value, "
            "watchdog, low-pass, velocity, and acceleration limits only."
        )
        if self.start_armed:
            self.get_logger().warning(
                "start_armed=true was requested, but automatic arming is disabled "
                "until a fresh valid ACT command has been received."
            )

    def _validate_parameters(self) -> None:
        if not np.isfinite(self.control_rate_hz) or self.control_rate_hz <= 0.0:
            raise ValueError("control_rate_hz must be finite and positive")
        if not np.isfinite(self.command_timeout_sec) or self.command_timeout_sec <= 0.0:
            raise ValueError("command_timeout_sec must be finite and positive")
        nyquist_hz = 0.5 * self.control_rate_hz
        if not np.isfinite(self.cutoff_hz) or not 0.0 < self.cutoff_hz < nyquist_hz:
            raise ValueError(
                f"action_lowpass_hz must lie in (0, {nyquist_hz}) for "
                f"control_rate_hz={self.control_rate_hz}"
            )

    def _six_positive_parameter(self, name: str, default: list[float]) -> np.ndarray:
        value = np.asarray(self.declare_parameter(name, default).value, dtype=np.float64)
        if value.shape != (DOF,) or not np.all(np.isfinite(value)) or np.any(value <= 0.0):
            raise ValueError(f"{name} must contain six finite positive values")
        return value

    def _raw_callback(self, message: Float64MultiArray) -> None:
        value = np.asarray(message.data, dtype=np.float64)
        if value.shape != (DOF,) or not np.all(np.isfinite(value)):
            self._latch_stop("invalid /learned_qdot_raw")
            return
        self.latest_raw = value.copy()
        self.latest_raw_time_ns = self.get_clock().now().nanoseconds

    def _latest_command_age(self, now_ns: int | None = None) -> float | None:
        if self.latest_raw_time_ns is None:
            return None
        if now_ns is None:
            now_ns = self.get_clock().now().nanoseconds
        return (now_ns - self.latest_raw_time_ns) * 1.0e-9

    def _arm_callback(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        if not request.data:
            self._disarm("DISARMED")
            response.success = True
            response.message = "ACT command filter disarmed."
            return response

        if self.stop_latched:
            response.success = False
            response.message = "Cannot arm while stop is latched; reset first."
            return response

        command_age_sec = self._latest_command_age()
        if command_age_sec is None:
            response.success = False
            response.message = "Cannot arm before a valid ACT command is received."
            return response
        if (
            not np.isfinite(command_age_sec)
            or command_age_sec < 0.0
            or command_age_sec > self.command_timeout_sec
        ):
            response.success = False
            response.message = (
                "Cannot arm because the latest ACT command is stale: "
                f"{command_age_sec:.4f} s."
            )
            return response

        self.filter.reset()
        self.previous_command.fill(0.0)
        self.last_control_time_ns = self.get_clock().now().nanoseconds
        self.armed = True
        self._publish_state("ARMED", command_age_ms=command_age_sec * 1000.0)
        response.success = True
        response.message = "ACT command filter armed."
        return response

    def _reset_callback(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self.stop_latched = False
        self.latest_raw_time_ns = None
        self._disarm("STOP_RESET_DISARMED")
        response.success = True
        response.message = "Filter stop reset; controller remains disarmed."
        return response

    def _disarm(self, state: str) -> None:
        self.armed = False
        self.filter.reset()
        self.previous_command.fill(0.0)
        self._publish_zero()
        self._publish_state(state)

    def _latch_stop(self, reason: str) -> None:
        if not self.stop_latched:
            self.get_logger().error(f"ACT FILTER STOP LATCHED: {reason}")
        self.stop_latched = True
        self.armed = False
        self.filter.reset()
        self.previous_command.fill(0.0)
        self._publish_zero()
        self._publish_state("STOP_LATCHED", reason=reason)

    def _control(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        nominal_dt = 1.0 / self.control_rate_hz
        dt = float(
            np.clip(
                (now_ns - self.last_control_time_ns) * 1.0e-9,
                0.25 * nominal_dt,
                2.0 * nominal_dt,
            )
        )
        self.last_control_time_ns = now_ns

        if not self.armed or self.stop_latched:
            self._publish_zero()
            return

        command_age_sec = self._latest_command_age(now_ns)
        if command_age_sec is None:
            self._latch_stop("no ACT command")
            return
        if (
            not np.isfinite(command_age_sec)
            or command_age_sec < 0.0
            or command_age_sec > self.command_timeout_sec
        ):
            self._latch_stop(
                f"ACT command watchdog timeout: {command_age_sec:.4f} s"
            )
            return

        filtered = self.filter.update(self.latest_raw, dt)
        velocity_limited = np.clip(filtered, -self.velocity_limit, self.velocity_limit)
        maximum_delta = self.acceleration_limit * dt
        command = np.clip(
            velocity_limited,
            self.previous_command - maximum_delta,
            self.previous_command + maximum_delta,
        )
        command = np.clip(command, -self.velocity_limit, self.velocity_limit)
        if not np.all(np.isfinite(command)):
            self._latch_stop("non-finite filtered command")
            return

        self.previous_command = command.copy()
        self._publish_command(command)
        self._publish_state(
            "ARMED_RUNNING",
            command_age_ms=command_age_sec * 1000.0,
            raw_clipped=bool(np.any(np.abs(self.latest_raw) > self.velocity_limit)),
        )

    def _publish_command(self, command: np.ndarray) -> None:
        message = Float64MultiArray()
        message.data = command.tolist()
        self.command_publisher.publish(message)

    def _publish_zero(self) -> None:
        self._publish_command(np.zeros(DOF, dtype=np.float64))

    def _publish_state(self, state: str, **fields: Any) -> None:
        status = String()
        status.data = json.dumps(
            {"state": state, **fields}, sort_keys=True, allow_nan=False
        )
        self.status_publisher.publish(status)

        armed = Bool()
        armed.data = self.armed and not self.stop_latched
        self.armed_publisher.publish(armed)


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: ACTCommandFilterNode | None = None
    try:
        node = ACTCommandFilterNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
