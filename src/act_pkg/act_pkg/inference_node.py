"""ROS 2 AsyncACT inference node: RGB/DIS buffering, async GPU inference, smoothstep output.

This node publishes raw joint-velocity predictions to ``/learned_qdot_raw``.
The separate ``act_command_filter_node`` owns arming, watchdogs, low-pass
filtering, and physical joint velocity/acceleration limits.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from threading import Lock
from time import monotonic

import numpy as np
import rclpy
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
    """Publishes timestamp-aligned, smoothstep-blended raw ACT velocity commands."""

    def __init__(self) -> None:
        super().__init__("act_inference_node")

        # Separate mutually-exclusive groups:
        #   - _image_group: serializes /camera/synchronized_images so DIS never races out of order
        #   - _state_group: runs 500 Hz /q_robot independently of DIS processing
        #   - _timer_group: drives the 60 Hz AsyncDP action scheduler clock
        #   - _service_group: handles /act_policy/reset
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

        device = str(self.declare_parameter("device", "cuda").value)
        self.executor_threads = int(self.declare_parameter("executor_threads", 4).value)
        rate_hz = float(self.declare_parameter("inference_rate_hz", 60.0).value)
        prefetch_remaining = int(self.declare_parameter("prefetch_remaining", 1).value)
        self.max_sampling_latency_sec = float(
            self.declare_parameter("maximum_sampling_latency_sec", 0.15).value
        )
        self.physically_disabled = bool(
            self.declare_parameter("physically_disabled", True).value
        )

        image_size_param = self.declare_parameter("image_size", [512, 512]).value
        image_size = (int(image_size_param[0]), int(image_size_param[1]))
        max_image_age_sec = float(self.declare_parameter("maximum_image_age_sec", 0.10).value)
        max_state_age_sec = float(self.declare_parameter("maximum_state_age_sec", 0.05).value)
        image_mode = str(self.declare_parameter("image_processing_method", "none").value).lower()

        dis_config = DISConfig(
            enabled=(image_mode == "dis"),
            baseline_frames=int(self.declare_parameter("dis_baseline_frames", 3).value),
            preset=str(self.declare_parameter("dis_preset", "ULTRAFAST").value),
            max_visual_motion_px=float(
                self.declare_parameter("dis_max_visual_motion_px", 40.0).value
            ),
        )

        if self.executor_threads < 2:
            raise ValueError(f"executor_threads must be >= 2, got {self.executor_threads}")
        if not np.isfinite(rate_hz) or rate_hz <= 0.0:
            raise ValueError(f"inference_rate_hz must be finite and positive, got {rate_hz}")
        if not np.isfinite(self.max_sampling_latency_sec) or self.max_sampling_latency_sec <= 0.0:
            raise ValueError("maximum_sampling_latency_sec must be finite and positive")

        self.get_logger().info(
            f"Initializing AsyncACT ({image_mode} mode, rate={rate_hz:.1f} Hz, device={device}) "
            "and running CUDA warmup..."
        )
        self.adapter = AsyncACTPolicyAdapter(
            checkpoints,
            device=device,
            prefetch_remaining=prefetch_remaining,
            image_processing_method=image_mode,
            action_rate_hz=rate_hz,
            expected_state_dim=ACTION_DOF,
            maximum_plan_age_sec=float(
                self.declare_parameter("maximum_plan_age_sec", 0.25).value
            ),
            expected_sampling_latency_sec=float(
                self.declare_parameter("expected_sampling_latency_sec", 0.08).value
            ),
            prefetch_margin_sec=float(
                self.declare_parameter("prefetch_margin_sec", 0.02).value
            ),
            blend_steps=int(self.declare_parameter("blend_steps", 3).value),
            max_transition_jump=float(
                self.declare_parameter("max_transition_jump", 0.5).value
            ),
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
            "/act_policy/reset",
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
            "arm act_command_filter_node and enable ur_driver_node to move robot)."
        )

    def _publish_status(self, state: str, **fields: object) -> None:
        message = String()
        message.data = json.dumps({"state": state, **fields}, allow_nan=False)
        self.status_pub.publish(message)

    @staticmethod
    def _publish_vector(publisher: object, value: np.ndarray) -> None:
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
        response.message = "AsyncACT plans and scheduler reset"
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

            telemetry = {
                key: val
                for key, val in result.items()
                if key not in ("action", "uncertainty")
            }
            if obs_error is not None:
                telemetry["observation_error"] = obs_error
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
                    f"latency_ms={result['last_sampling_latency_sec'] * 1000.0:.1f} | "
                    f"flow_mean={telemetry.get('flow_mean_intensity', 0.0):.2f}"
                )

            self._publish_vector(self.raw_pub, result["action"])
            self._publish_vector(self.std_pub, result["uncertainty"])

            if result["sampling_latency_sec"] > self.max_sampling_latency_sec:
                self._publish_status("SAMPLING_OVERRUN", **telemetry)

            ok_state = (
                "INFERENCE_OK_DISABLED" if self.physically_disabled else "INFERENCE_OK_RAW_ONLY"
            )
            self._publish_status(ok_state, **telemetry)

        except Exception as error:
            self._publish_status("INFERENCE_BLOCKED", reason=str(error))
            self.get_logger().warning(f"ACT inference blocked: {error}")

    def destroy_node(self) -> bool:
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