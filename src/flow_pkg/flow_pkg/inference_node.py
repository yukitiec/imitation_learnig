"""ROS 2 AsyncFlow runtime node: RGB/DIS, AMP ODE sampling, raw-only velocity output.

Safety boundary:
  - This node publishes ONLY raw 6D joint velocities (``/learned_qdot_raw``),
    uncertainty (``/learning_uncertainty``), and JSON diagnostics
    (``/learning_controller/status``).
  - The independent ACT command filter (``act_runner filter``) remains solely
    responsible for arming, watchdogs, velocity/acceleration limits, and
    commanding ``ur_driver_node``.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from threading import Lock
from typing import Any

import numpy as np
import rclpy
import torch
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from act_pkg.optflow import DISConfig
from touch_pkg.observation_buffer import ForceCalibrationConfig

from .observation_buffer import buffer_status, make_observation_buffer
from .policy_adapter import AsyncFlowPolicyAdapter


class FlowInferenceNode(Node):
    """60 Hz asynchronous Flow Matching inference publisher."""

    def __init__(self) -> None:
        super().__init__("flow_inference_node")

        self._sensor_group = ReentrantCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._lock = Lock()

        # Core policy and execution parameters.
        paths = list(self.declare_parameter("checkpoints", Parameter.Type.STRING_ARRAY).value)
        if not paths:
            raise ValueError("At least one Flow checkpoint is required")

        self.policy_mode = str(self.declare_parameter("policy_mode", "baseline").value)
        device = str(self.declare_parameter("device", "cuda").value)
        self.executor_threads = int(self.declare_parameter("executor_threads", 4).value)
        torch_num_threads = int(self.declare_parameter("torch_num_threads", 2).value)

        rate_hz = float(self.declare_parameter("inference_rate_hz", 60.0).value)
        prefetch_remaining = int(self.declare_parameter("prefetch_remaining", 4).value)
        plan_action_steps = int(self.declare_parameter("plan_action_steps", 0).value)
        num_inference_steps = int(self.declare_parameter("num_inference_steps", 0).value)
        use_amp = bool(self.declare_parameter("use_amp", True).value)
        amp_dtype = str(self.declare_parameter("amp_dtype", "auto").value)
        warmup_iters = int(self.declare_parameter("warmup_iters", 3).value)

        expected_latency = float(
            self.declare_parameter("expected_sampling_latency_sec", 0.08).value
        )
        prefetch_margin = float(self.declare_parameter("prefetch_margin_sec", 0.02).value)
        blend_steps = int(self.declare_parameter("blend_steps", 3).value)
        max_transition_jump = float(self.declare_parameter("max_transition_jump", 0.5).value)
        self.max_sampling = float(
            self.declare_parameter("maximum_sampling_latency_sec", 0.45).value
        )
        max_plan_age = float(self.declare_parameter("maximum_plan_age_sec", 0.60).value)

        # Sensor & image processing parameters.
        image_age = float(self.declare_parameter("maximum_image_age_sec", 0.10).value)
        state_age = float(self.declare_parameter("maximum_state_age_sec", 0.05).value)
        self.physically_disabled = bool(
            self.declare_parameter("physically_disabled", True).value
        )
        image_size = tuple(
            int(v) for v in self.declare_parameter("image_size", [512, 512]).value
        )
        image_mode = str(
            self.declare_parameter("image_processing_method", "none").value
        ).lower()
        dis_config = DISConfig(
            enabled=(image_mode == "dis"),
            baseline_frames=int(self.declare_parameter("dis_baseline_frames", 3).value),
            preset=str(self.declare_parameter("dis_preset", "ULTRAFAST").value),
            max_visual_motion_px=float(
                self.declare_parameter("dis_max_visual_motion_px", 40.0).value
            ),
        )

        if (
            self.executor_threads < 2
            or torch_num_threads < 1
            or not np.isfinite(rate_hz)
            or rate_hz <= 0.0
            or not np.isfinite(self.max_sampling)
            or self.max_sampling <= 0.0
            or len(image_size) != 2
            or min(image_size) <= 0
        ):
            raise ValueError("Invalid FlowInferenceNode runtime limits")

        # Limit PyTorch CPU threads to avoid starving OpenCV DIS / /ur_ft callbacks.
        torch.set_num_threads(torch_num_threads)

        calibration = ForceCalibrationConfig(
            samples=int(self.declare_parameter("ft_calibration_samples", 60).value),
            clip_force_newton=float(
                self.declare_parameter("clip_force_newton", 200.0).value
            ),
            clip_torque_newton_meter=float(
                self.declare_parameter("clip_torque_newton_meter", 20.0).value
            ),
            maximum_std_force_newton=float(
                self.declare_parameter("calibration_max_force_std", 0.5).value
            ),
            maximum_std_torque_newton_meter=float(
                self.declare_parameter("calibration_max_torque_std", 0.05).value
            ),
        )
        wrench_topic = str(self.declare_parameter("wrench_topic", "/ur_ft").value)
        reset_service_name = str(
            self.declare_parameter("reset_service_name", "/flow_policy/reset").value
        )

        # Build adapter (including GPU warmup) BEFORE starting the 60 Hz timer.
        self.adapter = AsyncFlowPolicyAdapter(
            paths,
            policy_mode=self.policy_mode,
            device=device,
            prefetch_remaining=prefetch_remaining,
            image_processing_method=image_mode,
            action_rate_hz=rate_hz,
            maximum_plan_age_sec=max_plan_age,
            maximum_sampling_latency_sec=self.max_sampling,
            expected_sampling_latency_sec=expected_latency,
            prefetch_margin_sec=prefetch_margin,
            blend_steps=blend_steps,
            max_transition_jump=max_transition_jump,
            plan_action_steps=plan_action_steps,
            num_inference_steps=num_inference_steps,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            warmup_iters=warmup_iters,
            maximum_observation_gap_sec=image_age,
            logger=self.get_logger().info,
        )

        self.buffer = make_observation_buffer(
            self,
            state_mode=self.policy_mode,
            image_size=image_size,
            maximum_image_age_sec=image_age,
            maximum_state_age_sec=state_age,
            wrench_topic=wrench_topic,
            calibration=calibration,
            image_processing_method=image_mode,
            dis_config=dis_config,
            callback_group=self._sensor_group,
        )

        self.raw_pub = self.create_publisher(Float64MultiArray, "/learned_qdot_raw", 10)
        self.std_pub = self.create_publisher(Float64MultiArray, "/learning_uncertainty", 10)
        self.status_pub = self.create_publisher(String, "/learning_controller/status", 10)
        self.reset_srv = self.create_service(
            Trigger,
            reset_service_name,
            self._reset,
            callback_group=self._service_group,
        )
        self.timer = self.create_timer(
            1.0 / rate_hz,
            self._infer,
            callback_group=self._timer_group,
        )
        self.get_logger().warning(
            "Flow publishes raw velocity only; keep the command filter disarmed during tests"
        )

    def _status(self, state: str, **fields: Any) -> None:
        payload = {
            "state": state,
            "policy_mode": self.policy_mode,
            **buffer_status(self.buffer, self.policy_mode),
            **fields,
        }
        msg = String()
        msg.data = json.dumps(payload, allow_nan=False)
        self.status_pub.publish(msg)

    def _reset(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        del request
        with self._lock:
            self.adapter.reset()
            if hasattr(self.buffer, "reset_calibration"):
                self.buffer.reset_calibration()
        response.success = True
        response.message = "Flow plans, history, and force calibration reset"
        self._status("RESET")
        return response

    def _infer(self) -> None:
        try:
            # Keep advancing the action scheduler even if one sensor frame is momentarily unavailable.
            obs_error: str | None = None
            try:
                observation = self.buffer.snapshot()
            except RuntimeError as exc:
                observation = None
                obs_error = str(exc)

            with self._lock:
                result = self.adapter.tick(observation)

            telemetry = {
                k: v for k, v in result.items() if k not in ("action", "uncertainty")
            }
            telemetry["obs_ready"] = observation is not None
            if obs_error is not None:
                telemetry["obs_error"] = obs_error

            if result["action"] is None:
                self._status("PREFILLING_OR_HANDOFF_MISSED", **telemetry)
                return

            for publisher, value in (
                (self.raw_pub, result["action"]),
                (self.std_pub, result["uncertainty"]),
            ):
                vector = np.asarray(value, dtype=np.float64)
                if vector.shape != (6,) or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid 6D action or uncertainty vector: {vector}")
                message = Float64MultiArray()
                message.data = vector.tolist()
                publisher.publish(message)

            if (
                result.get("sampling_overrun", False)
                or result["sampling_latency_sec"] > self.max_sampling
            ):
                self._status("SAMPLING_OVERRUN", **telemetry)
            else:
                state_label = (
                    "INFERENCE_OK_DISABLED"
                    if self.physically_disabled
                    else "INFERENCE_OK_RAW_ONLY"
                )
                self._status(state_label, **telemetry)
        except Exception as error:
            self._status("INFERENCE_BLOCKED", reason=str(error))
            self.get_logger().warning(f"Flow inference blocked: {error}")

    def destroy_node(self) -> bool:
        if hasattr(self, "timer") and self.timer is not None:
            self.timer.cancel()
        with self._lock:
            self.adapter.close()
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: FlowInferenceNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        node = FlowInferenceNode()
        executor = MultiThreadedExecutor(num_threads=node.executor_threads)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=5.0)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()