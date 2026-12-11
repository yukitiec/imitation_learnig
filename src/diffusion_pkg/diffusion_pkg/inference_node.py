from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from touch_pkg.observation_buffer import ForceCalibrationConfig
from .observation_buffer import make_observation_buffer
from .policy_adapter import AsyncDiffusionPolicyAdapter, POLICY_MODES

DOF = 6


class DiffusionInferenceNode(Node):
    """Asynchronous DP inference with independent sensor/timer/service groups."""

    def __init__(self) -> None:
        super().__init__("diffusion_inference_node")
        self._sensor_group = ReentrantCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._policy_lock = Lock()

        self.checkpoint_paths = self._declare_checkpoint_paths()
        self.policy_mode = str(self.declare_parameter("policy_mode", "baseline").value)
        self.device = str(self.declare_parameter("device", "cuda").value)
        self.executor_threads = int(self.declare_parameter("executor_threads", 4).value)
        self.inference_rate_hz = float(self.declare_parameter("inference_rate_hz", 20.0).value)
        self.prefetch_remaining = int(self.declare_parameter("prefetch_remaining", 3).value)
        self.maximum_sampling_latency_sec = float(
            self.declare_parameter("maximum_sampling_latency_sec", 0.15).value
        )
        maximum_image_age = float(self.declare_parameter("maximum_image_age_sec", 0.10).value)
        maximum_state_age = float(self.declare_parameter("maximum_state_age_sec", 0.05).value)
        self.physically_disabled = bool(self.declare_parameter("physically_disabled", True).value)
        image_size = self._declare_image_size()
        wrench_topic = str(self.declare_parameter("wrench_topic", "/ur_ft").value)
        calibration = self._declare_calibration()
        self._validate(maximum_image_age, maximum_state_age, wrench_topic)

        self.adapter = AsyncDiffusionPolicyAdapter(
            self.checkpoint_paths,
            policy_mode=self.policy_mode,
            device=self.device,
            prefetch_remaining=self.prefetch_remaining,
        )
        self.buffer = make_observation_buffer(
            self,
            state_mode=self.policy_mode,
            image_size=image_size,
            maximum_image_age_sec=maximum_image_age,
            maximum_state_age_sec=maximum_state_age,
            wrench_topic=wrench_topic,
            calibration=calibration,
            callback_group=self._sensor_group,
        )
        self.raw_publisher = self.create_publisher(Float64MultiArray, "/learned_qdot_raw", 10)
        self.uncertainty_publisher = self.create_publisher(Float64MultiArray, "/learning_uncertainty", 10)
        self.status_publisher = self.create_publisher(String, "/learning_controller/status", 10)
        self.reset_service = self.create_service(
            Trigger,
            "/diffusion_policy/reset",
            self._reset,
            callback_group=self._service_group,
        )
        self.last_snapshot_stamp_ns: int | None = None
        self.timer = self.create_timer(
            1.0 / self.inference_rate_hz,
            self._infer,
            callback_group=self._timer_group,
        )

        margin_ms = self.prefetch_remaining / self.inference_rate_hz * 1000.0
        self._publish_status("PREFILLING")
        self.get_logger().warning(
            "DP publishes /learned_qdot_raw only; keep the command filter disarmed during profiling."
        )
        self.get_logger().info(
            f"mode={self.policy_mode}, executor_threads={self.executor_threads}, "
            f"prefetch_remaining={self.prefetch_remaining}, "
            f"handoff_margin_ms={margin_ms:.1f}, DDIM_steps={self.adapter.num_inference_steps}"
        )

    def _declare_checkpoint_paths(self) -> tuple[str, ...]:
        parameter = self.declare_parameter(
            "checkpoints",
            Parameter.Type.STRING_ARRAY,
            descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING_ARRAY),
        )
        values = tuple(str(value).strip() for value in parameter.value)
        if not values or any(not value for value in values):
            raise ValueError("checkpoints must contain non-empty paths")
        missing = [value for value in values if not Path(value).expanduser().resolve().is_dir()]
        if missing:
            raise FileNotFoundError("Missing checkpoints: " + ", ".join(missing))
        return values

    def _declare_image_size(self) -> tuple[int, int]:
        values = list(self.declare_parameter("image_size", [512, 512]).value)
        if len(values) != 2 or any(int(value) <= 0 for value in values):
            raise ValueError("image_size must be [width, height]")
        return int(values[0]), int(values[1])

    def _declare_calibration(self) -> ForceCalibrationConfig:
        return ForceCalibrationConfig(
            samples=int(self.declare_parameter("ft_calibration_samples", 60).value),
            clip_force_newton=float(self.declare_parameter("clip_force_newton", 200.0).value),
            clip_torque_newton_meter=float(self.declare_parameter("clip_torque_newton_meter", 20.0).value),
            maximum_std_force_newton=float(self.declare_parameter("calibration_max_force_std", 0.5).value),
            maximum_std_torque_newton_meter=float(self.declare_parameter("calibration_max_torque_std", 0.05).value),
        )

    def _validate(self, image_age: float, state_age: float, wrench_topic: str) -> None:
        if self.policy_mode not in POLICY_MODES:
            raise ValueError(f"Invalid policy_mode: {self.policy_mode}")
        if self.executor_threads < 2:
            raise ValueError("executor_threads must be at least 2")
        for name, value in {
            "inference_rate_hz": self.inference_rate_hz,
            "maximum_sampling_latency_sec": self.maximum_sampling_latency_sec,
            "maximum_image_age_sec": image_age,
            "maximum_state_age_sec": state_age,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not wrench_topic.startswith("/"):
            raise ValueError("wrench_topic must be absolute")
        margin = self.prefetch_remaining / self.inference_rate_hz
        if self.maximum_sampling_latency_sec > margin:
            self.get_logger().warning(
                f"Sampling limit {self.maximum_sampling_latency_sec:.3f}s exceeds "
                f"look-ahead margin {margin:.3f}s; handoff gaps are possible."
            )

    def _publish_status(self, state: str, **fields: Any) -> None:
        message = String()
        message.data = json.dumps(
            {"state": state, "policy_mode": self.policy_mode, **fields},
            sort_keys=True,
            allow_nan=False,
        )
        self.status_publisher.publish(message)

    def _reset(self, request: Trigger.Request, response: Trigger.Response):
        del request
        with self._policy_lock:
            self.adapter.reset()
            self.last_snapshot_stamp_ns = None
            if hasattr(self.buffer, "reset_calibration"):
                self.buffer.reset_calibration()
        response.success = True
        response.message = "Asynchronous DP queues and calibration reset"
        self._publish_status("RESET")
        return response

    @staticmethod
    def _vector(value: Any, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (DOF,) or not np.isfinite(vector).all():
            raise RuntimeError(f"Invalid {name}: {vector.shape}")
        return vector

    def _infer(self) -> None:
        try:
            observation = self.buffer.snapshot()
            with self._policy_lock:
                if observation.stamp_ns == self.last_snapshot_stamp_ns:
                    return
                result = self.adapter.tick(observation)
                self.last_snapshot_stamp_ns = observation.stamp_ns

            latency = result.sampling_latency_sec
            if latency is not None and latency > self.maximum_sampling_latency_sec:
                self._publish_status(
                    "SAMPLING_OVERRUN",
                    sampling_latency_ms=latency * 1000.0,
                    queue_remaining=result.remaining,
                    worker_running=result.worker_running,
                )
            if result.action is None:
                self._publish_status(
                    "HANDOFF_MISSED" if result.handoff_missed else "PREFILLING",
                    queue_remaining=0,
                    worker_running=result.worker_running,
                    sampling_latency_ms=None if latency is None else latency * 1000.0,
                )
                return

            action = self._vector(result.action, "action")
            uncertainty = self._vector(result.uncertainty, "uncertainty")
            raw = Float64MultiArray()
            sigma = Float64MultiArray()
            raw.data = action.tolist()
            sigma.data = uncertainty.tolist()
            self.raw_publisher.publish(raw)
            self.uncertainty_publisher.publish(sigma)
            self._publish_status(
                "INFERENCE_OK_DISABLED" if self.physically_disabled else "INFERENCE_OK_RAW_ONLY",
                queue_remaining=result.remaining,
                worker_running=result.worker_running,
                sampling_latency_ms=None if latency is None else latency * 1000.0,
                image_age_ms=float(observation.image_age_sec) * 1000.0,
                state_age_ms=float(observation.state_age_sec) * 1000.0,
            )
        except Exception as error:
            fields: dict[str, Any] = {"reason": str(error)}
            if hasattr(self.buffer, "calibration_progress"):
                count, required = self.buffer.calibration_progress
                fields["calibration"] = f"{count}/{required}"
            self._publish_status("INFERENCE_BLOCKED", **fields)
            self.get_logger().warning(f"Inference blocked: {error}")

    def destroy_node(self):
        with self._policy_lock:
            self.adapter.close()
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: DiffusionInferenceNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        node = DiffusionInferenceNode()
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
