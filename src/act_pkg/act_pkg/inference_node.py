"""ROS 2 AsyncACT runtime node: RGB/DIS, AMP chunking, raw-only velocity output.

Safety boundary:
  - This node publishes ONLY raw 6D joint velocities (``/learned_qdot_raw``),
    uncertainty (``/learning_uncertainty``), and JSON diagnostics
    (``/learning_controller/status``).
  - The separate ``act_command_filter_node`` (``act_runner filter``) remains
    solely responsible for arming, watchdogs, low-pass filtering, and physical
    joint velocity/acceleration limits.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from threading import Lock
from time import monotonic
from typing import Any

import numpy as np
import rclpy
import torch
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from .async_core import ACTION_DOF
from .observation_buffer import ObservationBuffer
from .optflow import DISConfig
from .policy_adapter import AsyncACTPolicyAdapter


class ACTInferenceNode(Node):
    """60 Hz asynchronous baseline ACT inference publisher."""

    def __init__(self) -> None:
        super().__init__("act_inference_node")

        # Separate mutually-exclusive groups:
        #   - _image_group: serializes /camera/synchronized_images so DIS never races out of order
        #   - _state_group: runs 500 Hz /q_robot independently of OpenCV DIS
        #   - _timer_group: drives the 60 Hz action scheduler clock
        #   - _service_group: handles policy reset requests
        self._image_group = MutuallyExclusiveCallbackGroup()
        self._state_group = MutuallyExclusiveCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._adapter_lock = Lock()

        checkpoints = list(
            self.declare_parameter("checkpoints", Parameter.Type.STRING_ARRAY).value
        )
        if not checkpoints:
            raise ValueError("Parameter 'checkpoints' must contain at least one path")

        self.policy_mode = str(self.declare_parameter("policy_mode", "baseline").value)
        if self.policy_mode != "baseline":
            raise ValueError(
                f"act_pkg supports only policy_mode='baseline', got {self.policy_mode!r}; "
                "use touch_pkg for force-conditioned or force-dreaming ACT."
            )

        device = str(self.declare_parameter("device", "cuda").value)
        self.executor_threads = int(self.declare_parameter("executor_threads", 4).value)
        torch_num_threads = int(self.declare_parameter("torch_num_threads", 2).value)

        rate_hz = float(self.declare_parameter("inference_rate_hz", 60.0).value)
        prefetch_remaining = int(self.declare_parameter("prefetch_remaining", 2).value)
        plan_action_steps = int(self.declare_parameter("plan_action_steps", 0).value)
        nominal_action_steps = int(self.declare_parameter("nominal_action_steps", 0).value)
        use_amp = bool(self.declare_parameter("use_amp", True).value)
        amp_dtype = str(self.declare_parameter("amp_dtype", "auto").value)
        warmup_iters = int(self.declare_parameter("warmup_iters", 3).value)

        expected_latency = float(
            self.declare_parameter("expected_sampling_latency_sec", 0.02).value
        )
        prefetch_margin = float(self.declare_parameter("prefetch_margin_sec", 0.02).value)
        blend_steps = int(self.declare_parameter("blend_steps", 3).value)
        max_transition_jump = float(self.declare_parameter("max_transition_jump", 0.5).value)
        self.max_sampling_latency_sec = float(
            self.declare_parameter("maximum_sampling_latency_sec", 0.15).value
        )
        max_plan_age = float(self.declare_parameter("maximum_plan_age_sec", 0.60).value)
        self.physically_disabled = bool(
            self.declare_parameter("physically_disabled", True).value
        )

        image_size_param = self.declare_parameter("image_size", [512, 512]).value
        image_size = (int(image_size_param[0]), int(image_size_param[1]))
        max_image_age_sec = float(self.declare_parameter("maximum_image_age_sec", 0.10).value)
        max_state_age_sec = float(self.declare_parameter("maximum_state_age_sec", 0.05).value)
        image_mode = str(self.declare_parameter("image_processing_method", "none").value).lower()
        reset_service_name = str(
            self.declare_parameter("reset_service_name", "/act_policy/reset").value
        )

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
            or not np.isfinite(self.max_sampling_latency_sec)
            or self.max_sampling_latency_sec <= 0.0
            or len(image_size) != 2
            or min(image_size) <= 0
        ):
            raise ValueError("Invalid ACTInferenceNode runtime limits")

        # Limit PyTorch CPU threads to avoid starving OpenCV DIS / 500 Hz /q_robot callbacks.
        torch.set_num_threads(torch_num_threads)

        self.get_logger().info(
            f"Initializing AsyncACT ({image_mode} mode, rate={rate_hz:.1f} Hz, "
            f"device={device}, use_amp={use_amp}/{amp_dtype}) and running warmup..."
        )
        # Build adapter (including GPU warmup) BEFORE starting the 60 Hz timer.
        self.adapter = AsyncACTPolicyAdapter(
            checkpoints,
            device=device,
            prefetch_remaining=prefetch_remaining,
            image_processing_method=image_mode,
            action_rate_hz=rate_hz,
            maximum_plan_age_sec=max_plan_age,
            maximum_sampling_latency_sec=self.max_sampling_latency_sec,
            expected_sampling_latency_sec=expected_latency,
            prefetch_margin_sec=prefetch_margin,
            blend_steps=blend_steps,
            max_transition_jump=max_transition_jump,
            plan_action_steps=plan_action_steps,
            nominal_action_steps=nominal_action_steps,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            warmup_iters=warmup_iters,
            maximum_observation_gap_sec=max_image_age_sec,
            expected_state_dim=ACTION_DOF,
            logger=self.get_logger().info,
        )

        self.buffer = ObservationBuffer(
            self,
            image_size=image_size,
            maximum_image_age_sec=max_image_age_sec,
            maximum_state_age_sec=max_state_age_sec,
            image_processing_method=image_mode,
            dis_config=dis_config,
            image_callback_group=self._image_group,
            state_callback_group=self._state_group,
        )

        self._logged_first_action = False
        self._last_obs_warn_time = 0.0

        self.raw_pub = self.create_publisher(Float64MultiArray, "/learned_qdot_raw", 10)
        self.std_pub = self.create_publisher(Float64MultiArray, "/learning_uncertainty", 10)
        self.status_pub = self.create_publisher(String, "/learning_controller/status", 10)

        self.reset_srv = self.create_service(
            Trigger,
            reset_service_name,
            self._handle_reset,
            callback_group=self._service_group,
        )
        self.timer = self.create_timer(
            1.0 / rate_hz,
            self._on_timer_tick,
            callback_group=self._timer_group,
        )

        self.get_logger().warning(
            "AsyncACT inference node ready (publishes raw velocities only; "
            "keep act_command_filter_node disarmed during validation)."
        )

    def _publish_status(self, state: str, **fields: Any) -> None:
        payload = {
            "state": state,
            "policy_mode": self.policy_mode,
            "ft_calibrated": True,
            **fields,
        }
        message = String()
        message.data = json.dumps(payload, allow_nan=False)
        self.status_pub.publish(message)

    @staticmethod
    def _publish_vector(publisher: Any, value: np.ndarray) -> None:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (ACTION_DOF,) or not np.isfinite(vector).all():
            raise RuntimeError(f"Invalid 6D output vector: shape={vector.shape}")
        message = Float64MultiArray()
        message.data = vector.tolist()
        publisher.publish(message)

    def _handle_reset(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        with self._adapter_lock:
            self.adapter.reset()
            self._logged_first_action = False
        response.success = True
        response.message = "AsyncACT plans, history, and scheduler reset"
        self._publish_status("RESET")
        return response

    def _on_timer_tick(self) -> None:
        try:
            obs_error: str | None = None
            try:
                observation = self.buffer.snapshot()
            except RuntimeError as exc:
                observation = None
                obs_error = str(exc)
                now_mono = monotonic()
                if now_mono - self._last_obs_warn_time >= 1.0:
                    self._last_obs_warn_time = now_mono
                    self.get_logger().warning(f"Observation unavailable: {obs_error}")

            with self._adapter_lock:
                result = self.adapter.tick(observation)

            telemetry: dict[str, Any] = {
                key: val
                for key, val in result.items()
                if key not in ("action", "uncertainty")
            }
            telemetry["obs_ready"] = observation is not None
            if obs_error is not None:
                telemetry["obs_error"] = obs_error
            elif observation is not None:
                telemetry["image_age_ms"] = round(observation.image_age_sec * 1000.0, 2)
                telemetry["state_age_ms"] = round(observation.state_age_sec * 1000.0, 2)
                telemetry["dis_compute_ms"] = round(observation.dis_compute_ms, 2)
                telemetry["flow_mean_intensity"] = round(observation.flow_mean_intensity, 2)

            if result["action"] is None:
                self._publish_status("PREFILLING_OR_HANDOFF_MISSED", **telemetry)
                return

            if not self._logged_first_action:
                self._logged_first_action = True
                q_str = (
                    np.array2string(observation.state, precision=3, suppress_small=True)
                    if observation is not None
                    else "N/A"
                )
                act_str = np.array2string(result["action"], precision=4, suppress_small=True)
                self.get_logger().info(
                    f"First ACT action published | q_robot={q_str} | "
                    f"qdot_raw={act_str} | raw_norm={result['raw_action_l2_norm']:.4f} | "
                    f"phys_norm={result['physical_action_l2_norm']:.4f} | "
                    f"plan={result['plan_action_steps']}/{result['max_plan_action_steps']} | "
                    f"amp={result['amp_dtype']} | "
                    f"latency_ms={result['last_sampling_latency_sec'] * 1000.0:.1f} | "
                    f"flow_mean={telemetry.get('flow_mean_intensity', 0.0):.2f}"
                )

            self._publish_vector(self.raw_pub, result["action"])
            self._publish_vector(self.std_pub, result["uncertainty"])

            if (
                result.get("sampling_overrun", False)
                or result["sampling_latency_sec"] > self.max_sampling_latency_sec
            ):
                self._publish_status("SAMPLING_OVERRUN", **telemetry)
            else:
                ok_state = (
                    "INFERENCE_OK_DISABLED"
                    if self.physically_disabled
                    else "INFERENCE_OK_RAW_ONLY"
                )
                self._publish_status(ok_state, **telemetry)

        except Exception as error:
            self._publish_status("INFERENCE_BLOCKED", reason=str(error))
            self.get_logger().warning(f"ACT inference blocked: {error}")

    def destroy_node(self) -> bool:
        if hasattr(self, "timer") and self.timer is not None:
            self.timer.cancel()
        with self._adapter_lock:
            self.adapter.close()
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: ACTInferenceNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        node = ACTInferenceNode()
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