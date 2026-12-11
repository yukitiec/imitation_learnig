from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from touch_pkg.observation_buffer import ForceCalibrationConfig
from .observation_buffer import make_observation_buffer
from .policy_adapter import DiffusionPolicyAdapter, POLICY_MODES

DOF = 6


class DiffusionInferenceNode(Node):
    """Standalone raw-action producer for all three Diffusion Policy variants."""

    def __init__(self) -> None:
        super().__init__("diffusion_inference_node")
        self.checkpoint_paths = self._declare_checkpoint_paths()
        self.policy_mode = str(self.declare_parameter("policy_mode", "baseline").value)
        self.device = str(self.declare_parameter("device", "cuda").value)
        self.inference_rate_hz = float(self.declare_parameter("inference_rate_hz", 20.0).value)
        self.maximum_inference_age_sec = float(
            self.declare_parameter("maximum_inference_age_sec", 0.50).value
        )
        maximum_image_age = float(self.declare_parameter("maximum_image_age_sec", 0.10).value)
        maximum_state_age = float(self.declare_parameter("maximum_state_age_sec", 0.05).value)
        self.physically_disabled = bool(self.declare_parameter("physically_disabled", True).value)
        self.image_size = self._declare_image_size()
        wrench_topic = str(self.declare_parameter("wrench_topic", "/ur_ft").value)
        calibration = self._declare_calibration()
        self._validate(maximum_image_age, maximum_state_age, wrench_topic)

        self.adapter = DiffusionPolicyAdapter(
            self.checkpoint_paths,
            policy_mode=self.policy_mode,
            device=self.device,
        )
        self.buffer = make_observation_buffer(
            self,
            state_mode=self.policy_mode,
            image_size=self.image_size,
            maximum_image_age_sec=maximum_image_age,
            maximum_state_age_sec=maximum_state_age,
            wrench_topic=wrench_topic,
            calibration=calibration,
        )
        self.raw_publisher = self.create_publisher(Float64MultiArray, "/learned_qdot_raw", 10)
        self.uncertainty_publisher = self.create_publisher(Float64MultiArray, "/learning_uncertainty", 10)
        self.status_publisher = self.create_publisher(String, "/learning_controller/status", 10)
        self.reset_service = self.create_service(
            Trigger, "/diffusion_policy/reset", self._reset
        )
        self.last_snapshot_stamp_ns: int | None = None
        self.busy = False
        self.timer = self.create_timer(1.0 / self.inference_rate_hz, self._infer)
        self._publish_status("READY_PHYSICALLY_DISABLED" if self.physically_disabled else "READY_RAW_OUTPUT_ONLY")
        self.get_logger().warning(
            "Diffusion inference publishes /learned_qdot_raw only and never /robot_qdot_cmd."
        )
        self.get_logger().info(
            f"mode={self.policy_mode}, ensemble={len(self.checkpoint_paths)}, "
            f"denoising_steps={self.adapter.num_inference_steps}, "
            f"n_obs_steps={self.adapter.n_obs_steps}, n_action_steps={self.adapter.n_action_steps}"
        )

    def _declare_checkpoint_paths(self) -> tuple[str, ...]:
        parameter = self.declare_parameter(
            "checkpoints",
            Parameter.Type.STRING_ARRAY,
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING_ARRAY,
                description="Ordered local pretrained_model directories.",
            ),
        )
        values = tuple(str(value).strip() for value in parameter.value)
        if not values or any(not value for value in values):
            raise ValueError("checkpoints must contain non-empty paths")
        missing = [value for value in values if not Path(value).expanduser().resolve().is_dir()]
        if missing:
            raise FileNotFoundError("Missing checkpoint directories: " + ", ".join(missing))
        return values

    def _declare_image_size(self) -> tuple[int, int]:
        values = list(self.declare_parameter("image_size", [512, 512]).value)
        if len(values) != 2 or any(int(value) <= 0 for value in values):
            raise ValueError("image_size must be [positive width, positive height]")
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
            raise ValueError(f"policy_mode must be one of {POLICY_MODES}")
        for name, value in {
            "inference_rate_hz": self.inference_rate_hz,
            "maximum_inference_age_sec": self.maximum_inference_age_sec,
            "maximum_image_age_sec": image_age,
            "maximum_state_age_sec": state_age,
        }.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not self.device.strip():
            raise ValueError("device must not be empty")
        if not wrench_topic.startswith("/"):
            raise ValueError("wrench_topic must be absolute")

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
        self.adapter.reset()
        self.last_snapshot_stamp_ns = None
        if hasattr(self.buffer, "reset_calibration"):
            self.buffer.reset_calibration()
        response.success = True
        response.message = "Diffusion action/observation queues reset"
        self._publish_status("RESET")
        return response

    @staticmethod
    def _validated_vector(value: Any, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (DOF,) or not np.isfinite(vector).all():
            raise RuntimeError(f"{name} must be a finite vector of shape (6,), got {vector.shape}")
        return vector

    def _infer(self) -> None:
        if self.busy:
            self._publish_status("INFERENCE_BLOCKED", reason="previous inference still running")
            return
        self.busy = True
        try:
            observation = self.buffer.snapshot()
            if observation.stamp_ns == self.last_snapshot_stamp_ns:
                return
            if self.adapter.device.type == "cuda":
                torch = __import__("torch")
                torch.cuda.synchronize()
            started = time.perf_counter()
            action, uncertainty = self.adapter.predict(observation)
            if self.adapter.device.type == "cuda":
                torch.cuda.synchronize()
            latency = time.perf_counter() - started
            if not np.isfinite(latency) or latency > self.maximum_inference_age_sec:
                raise RuntimeError(
                    f"inference latency {latency:.4f}s exceeds {self.maximum_inference_age_sec:.4f}s"
                )
            action = self._validated_vector(action, "action")
            uncertainty = self._validated_vector(uncertainty, "uncertainty")
            raw, sigma = Float64MultiArray(), Float64MultiArray()
            raw.data, sigma.data = action.tolist(), uncertainty.tolist()
            self.raw_publisher.publish(raw)
            self.uncertainty_publisher.publish(sigma)
            self.last_snapshot_stamp_ns = observation.stamp_ns
            self._publish_status(
                "INFERENCE_OK_DISABLED" if self.physically_disabled else "INFERENCE_OK_RAW_ONLY",
                latency_ms=latency * 1000.0,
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
        finally:
            self.busy = False


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: DiffusionInferenceNode | None = None
    try:
        node = DiffusionInferenceNode()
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
