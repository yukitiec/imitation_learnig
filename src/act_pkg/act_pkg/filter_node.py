from __future__ import annotations

import json
from dataclasses import dataclass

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

        # RC low-pass discretized with a variable-time-step exponential update.
        alpha = 1.0 - np.exp(-2.0 * np.pi * self.cutoff_hz * dt)
        self.value += alpha * (sample - self.value)
        return self.value.copy()


class ACTCommandFilterNode(Node):
    """Validate and condition ACT velocity predictions before the UR driver.

    The node remains DISARMED at startup. While disarmed, stale, or faulted, it
    publishes zero velocity. It is intentionally not an obstacle/collision or
    singularity safety system; those protections remain independent layers.
    """

    def __init__(self) -> None:
        super().__init__("act_command_filter_node")

        self.control_rate_hz = float(self.declare_parameter("control_rate_hz", 100.0).value)
        self.command_timeout_sec = float(
            self.declare_parameter("command_timeout_sec", 0.10).value
        )
        self.cutoff_hz = float(self.declare_parameter("action_lowpass_hz", 20.0).value)
        self.velocity_limit = self._six_positive_parameter(
            "maximum_joint_velocity", [0.25, 0.25, 0.25, 0.5, 0.5, 0.5]
        )
        self.acceleration_limit = self._six_positive_parameter(
            "maximum_joint_acceleration", [0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
        )
        self.start_armed = bool(self.declare_parameter("start_armed", False).value)

        if self.control_rate_hz <= 0.0:
            raise ValueError("control_rate_hz must be positive")
        if self.command_timeout_sec <= 0.0:
            raise ValueError("command_timeout_sec must be positive")
        nyquist = 0.5 * self.control_rate_hz
        if not 0.0 < self.cutoff_hz < nyquist:
            raise ValueError(
                f"action_lowpass_hz must lie in (0, {nyquist}) for "
                f"control_rate_hz={self.control_rate_hz}"
            )

        self.filter = FirstOrderLowPass(self.cutoff_hz, np.zeros(DOF, dtype=np.float64))
        self.latest_raw = np.zeros(DOF, dtype=np.float64)
        self.previous_command = np.zeros(DOF, dtype=np.float64)
        self.latest_raw_time_ns: int | None = None
        self.last_control_time_ns = self.get_clock().now().nanoseconds
        self.armed = self.start_armed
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
        self._publish_state("ARMED" if self.armed else "DISARMED")
        self.get_logger().warning(
            "ACT command filter started %s. This node only provides finite-value, "
            "watchdog, low-pass, velocity, and acceleration limits.",
            "ARMED" if self.armed else "DISARMED",
        )

    def _six_positive_parameter(self, name: str, default: list[float]) -> np.ndarray:
        value = np.asarray(self.declare_parameter(name, default).value, dtype=np.float64)
        if value.shape != (DOF,) or np.any(~np.isfinite(value)) or np.any(value <= 0.0):
            raise ValueError(f"{name} must contain six finite positive values")
        return value

    def _raw_callback(self, message: Float64MultiArray) -> None:
        value = np.asarray(message.data, dtype=np.float64)
        if value.shape != (DOF,) or np.any(~np.isfinite(value)):
            self._latch_stop("invalid /learned_qdot_raw")
            return
        self.latest_raw = value
        self.latest_raw_time_ns = self.get_clock().now().nanoseconds

    def _arm_callback(self, request: SetBool.Request, response: SetBool.Response):
        if request.data:
            if self.stop_latched:
                response.success = False
                response.message = "Cannot arm while stop is latched; reset first."
                return response
            if self.latest_raw_time_ns is None:
                response.success = False
                response.message = "Cannot arm before a valid ACT command is received."
                return response
            self.filter.reset()
            self.previous_command.fill(0.0)
            self.armed = True
            self._publish_state("ARMED")
            response.success = True
            response.message = "ACT command filter armed."
            return response

        self.armed = False
        self.filter.reset()
        self.previous_command.fill(0.0)
        self._publish_zero()
        self._publish_state("DISARMED")
        response.success = True
        response.message = "ACT command filter disarmed."
        return response

    def _reset_callback(self, _request: Trigger.Request, response: Trigger.Response):
        self.armed = False
        self.stop_latched = False
        self.latest_raw_time_ns = None
        self.filter.reset()
        self.previous_command.fill(0.0)
        self._publish_zero()
        self._publish_state("STOP_RESET_DISARMED")
        response.success = True
        response.message = "Filter stop reset; controller remains disarmed."
        return response

    def _latch_stop(self, reason: str) -> None:
        if not self.stop_latched:
            self.get_logger().error("ACT FILTER STOP LATCHED: %s", reason)
        self.stop_latched = True
        self.armed = False
        self.filter.reset()
        self.previous_command.fill(0.0)
        self._publish_zero()
        self._publish_state("STOP_LATCHED", reason=reason)

    def _control(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        nominal_dt = 1.0 / self.control_rate_hz
        dt = np.clip((now_ns - self.last_control_time_ns) * 1e-9, 0.25 * nominal_dt, 2.0 * nominal_dt)
        self.last_control_time_ns = now_ns

        if not self.armed or self.stop_latched:
            self._publish_zero()
            return
        if self.latest_raw_time_ns is None:
            self._latch_stop("no ACT command")
            return
        command_age = (now_ns - self.latest_raw_time_ns) * 1e-9
        if not np.isfinite(command_age) or command_age < 0.0 or command_age > self.command_timeout_sec:
            self._latch_stop(f"ACT command watchdog timeout: {command_age:.4f} s")
            return

        # Filter first, then enforce hard velocity and per-cycle acceleration bounds.
        filtered = self.filter.update(self.latest_raw, float(dt))
        velocity_limited = np.clip(filtered, -self.velocity_limit, self.velocity_limit)
        maximum_delta = self.acceleration_limit * dt
        command = np.clip(
            velocity_limited,
            self.previous_command - maximum_delta,
            self.previous_command + maximum_delta,
        )
        command = np.clip(command, -self.velocity_limit, self.velocity_limit)
        if np.any(~np.isfinite(command)):
            self._latch_stop("non-finite filtered command")
            return

        self.previous_command = command
        self._publish_command(command)
        self._publish_state(
            "ARMED_RUNNING",
            command_age_ms=command_age * 1000.0,
            raw_clipped=bool(np.any(np.abs(self.latest_raw) > self.velocity_limit)),
        )

    def _publish_command(self, command: np.ndarray) -> None:
        message = Float64MultiArray()
        message.data = command.tolist()
        self.command_publisher.publish(message)

    def _publish_zero(self) -> None:
        self._publish_command(np.zeros(DOF, dtype=np.float64))

    def _publish_state(self, state: str, **fields) -> None:
        status = String()
        status.data = json.dumps({"state": state, **fields}, sort_keys=True)
        self.status_publisher.publish(status)
        armed = Bool()
        armed.data = self.armed and not self.stop_latched
        self.armed_publisher.publish(armed)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = ACTCommandFilterNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
