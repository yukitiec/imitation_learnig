"""Safety conditioning and arming filter between ACT inference and UR5e driver.

Implements Eq. (15): qdot_cmd = F(qdot_raw), providing:
  - Explicit arm/disarm and latched-stop service state machine
  - Monotonic-clock command freshness watchdog
  - First-order low-pass filtering
  - Per-joint velocity and acceleration clamping
  - Continuous 100 Hz /learning_controller/armed heartbeat for ur_driver_node
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from time import monotonic_ns
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

DOF = 6


@dataclass
class FirstOrderLowPass:
    """Stateful first-order exponential low-pass filter for a 6D vector."""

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
    """Validate, filter, and rate-limit raw ACT joint velocity commands."""

    def __init__(self) -> None:
        super().__init__("act_command_filter_node")

        self.control_rate_hz = float(self.declare_parameter("control_rate_hz", 100.0).value)
        self.command_timeout_sec = float(
            self.declare_parameter("command_timeout_sec", 0.25).value
        )
        self.cutoff_hz = float(self.declare_parameter("action_lowpass_hz", 20.0).value)
        self.velocity_limit = self._declare_positive_dof_param(
            "maximum_joint_velocity", [0.25, 0.25, 0.25, 0.5, 0.5, 0.5]
        )
        self.acceleration_limit = self._declare_positive_dof_param(
            "maximum_joint_acceleration", [0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
        )
        self.start_armed = bool(self.declare_parameter("start_armed", False).value)
        self._validate_parameters()

        self.filter = FirstOrderLowPass(self.cutoff_hz, np.zeros(DOF, dtype=np.float64))
        self.latest_raw = np.zeros(DOF, dtype=np.float64)
        self.previous_command = np.zeros(DOF, dtype=np.float64)
        self.latest_raw_time_ns: int | None = None
        self.last_control_time_ns: int = monotonic_ns()

        self.armed = False
        self.stop_latched = False

        self.command_publisher = self.create_publisher(Float64MultiArray, "/robot_qdot_cmd", 10)
        self.status_publisher = self.create_publisher(
            String, "/learning_controller/filter_status", 10
        )
        self.armed_publisher = self.create_publisher(Bool, "/learning_controller/armed", 10)

        self.raw_subscription = self.create_subscription(
            Float64MultiArray, "/learned_qdot_raw", self._on_raw_command, 10
        )
        self.arm_service = self.create_service(
            SetBool, "/learning_controller/arm", self._handle_arm
        )
        self.reset_service = self.create_service(
            Trigger, "/learning_controller/reset_stop", self._handle_reset_stop
        )
        self.timer = self.create_timer(1.0 / self.control_rate_hz, self._on_control_tick)

        self._publish_zero()
        self._publish_state("DISARMED")
        self.get_logger().warning(
            "ACT command filter started DISARMED. Enforces finite-value, watchdog, "
            "low-pass, joint velocity, and joint acceleration limits."
        )
        if self.start_armed:
            self.get_logger().warning(
                "start_armed=true was requested, but automatic arming is deliberately "
                "disabled until explicit service arming with a fresh command stream."
            )

    def _validate_parameters(self) -> None:
        if not np.isfinite(self.control_rate_hz) or self.control_rate_hz <= 0.0:
            raise ValueError("control_rate_hz must be finite and positive")
        if not np.isfinite(self.command_timeout_sec) or self.command_timeout_sec <= 0.0:
            raise ValueError("command_timeout_sec must be finite and positive")
        nyquist_hz = 0.5 * self.control_rate_hz
        if not np.isfinite(self.cutoff_hz) or not (0.0 < self.cutoff_hz < nyquist_hz):
            raise ValueError(
                f"action_lowpass_hz ({self.cutoff_hz}) must lie in (0, {nyquist_hz})"
            )

    def _declare_positive_dof_param(self, name: str, default: list[float]) -> np.ndarray:
        values = np.asarray(self.declare_parameter(name, default).value, dtype=np.float64)
        if values.shape != (DOF,) or not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(f"{name} must contain {DOF} finite positive numbers")
        return values

    def _on_raw_command(self, message: Float64MultiArray) -> None:
        vector = np.asarray(message.data, dtype=np.float64)
        if vector.shape != (DOF,) or not np.all(np.isfinite(vector)):
            self._latch_stop("invalid /learned_qdot_raw payload")
            return
        self.latest_raw = vector.copy()
        self.latest_raw_time_ns = monotonic_ns()

    def _latest_command_age_sec(self, now_ns: int | None = None) -> float | None:
        if self.latest_raw_time_ns is None:
            return None
        current_ns = monotonic_ns() if now_ns is None else now_ns
        return (current_ns - self.latest_raw_time_ns) * 1.0e-9

    def _handle_arm(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        if not request.data:
            self._disarm("DISARMED")
            response.success = True
            response.message = "ACT command filter disarmed."
            return response

        if self.stop_latched:
            response.success = False
            response.message = (
                "Cannot arm while stop is latched; call /learning_controller/reset_stop first."
            )
            return response

        age_sec = self._latest_command_age_sec()
        if age_sec is None:
            response.success = False
            response.message = "Cannot arm before a valid /learned_qdot_raw message is received."
            return response
        if not np.isfinite(age_sec) or age_sec < 0.0 or age_sec > self.command_timeout_sec:
            response.success = False
            response.message = f"Cannot arm because latest ACT command is stale ({age_sec:.4f} s)."
            return response

        self.filter.reset()
        self.previous_command.fill(0.0)
        self.last_control_time_ns = monotonic_ns()
        self.armed = True
        self._publish_state("ARMED", command_age_ms=age_sec * 1000.0)
        response.success = True
        response.message = (
            "ACT command filter armed. Call /ur_driver/set_enabled {data: true} "
            "to start physical UR5e velocity streaming."
        )
        return response

    def _handle_reset_stop(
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

    def _on_control_tick(self) -> None:
        now_ns = monotonic_ns()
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
            # Keep /learning_controller/armed fresh for ur_driver_node even while disarmed.
            self._publish_armed_flag()
            return

        age_sec = self._latest_command_age_sec(now_ns)
        if age_sec is None:
            self._latch_stop("no /learned_qdot_raw command received")
            return
        if not np.isfinite(age_sec) or age_sec < 0.0 or age_sec > self.command_timeout_sec:
            self._latch_stop(f"ACT command watchdog timeout ({age_sec:.4f} s)")
            return

        filtered = self.filter.update(self.latest_raw, dt)
        vel_clamped = np.clip(filtered, -self.velocity_limit, self.velocity_limit)
        max_delta = self.acceleration_limit * dt
        command = np.clip(
            vel_clamped,
            self.previous_command - max_delta,
            self.previous_command + max_delta,
        )
        command = np.clip(command, -self.velocity_limit, self.velocity_limit)

        if not np.all(np.isfinite(command)):
            self._latch_stop("non-finite filtered command")
            return

        self.previous_command = command.copy()
        self._publish_command(command)
        self._publish_state(
            "ARMED_RUNNING",
            command_age_ms=round(age_sec * 1000.0, 2),
            raw_norm=round(float(np.linalg.norm(self.latest_raw)), 4),
            cmd_norm=round(float(np.linalg.norm(command)), 4),
            raw_clipped=bool(np.any(np.abs(self.latest_raw) > self.velocity_limit)),
        )

    def _publish_command(self, command: np.ndarray) -> None:
        message = Float64MultiArray()
        message.data = command.tolist()
        self.command_publisher.publish(message)

    def _publish_zero(self) -> None:
        self._publish_command(np.zeros(DOF, dtype=np.float64))

    def _publish_armed_flag(self) -> None:
        armed_msg = Bool()
        armed_msg.data = self.armed and not self.stop_latched
        self.armed_publisher.publish(armed_msg)

    def _publish_state(self, state: str, **fields: Any) -> None:
        status = String()
        status.data = json.dumps({"state": state, **fields}, sort_keys=True, allow_nan=False)
        self.status_publisher.publish(status)
        self._publish_armed_flag()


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