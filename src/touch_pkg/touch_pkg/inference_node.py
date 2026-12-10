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

from .observation_buffer import ForceCalibrationConfig, ForceObservationBuffer
from .policy_adapter import ForceACTPolicyAdapter

DOF = 6
DEFAULT_IMAGE_SIZE = (512, 512)
SUPPORTED_POLICY_MODES = ("force_conditioned", "force_dreaming")


class ForceACTInferenceNode(Node):
    """Publish validated raw predictions from Step 7 or Step 8 ACT policies.

    This node publishes only ``/learned_qdot_raw`` and ensemble uncertainty.
    The model-independent ``act_pkg`` filter remains responsible for arming,
    watchdogs, filtering, acceleration limiting, and ``/robot_qdot_cmd``.
    """

    def __init__(self) -> None:
        super().__init__("force_act_inference_node")

        self.checkpoint_paths = self._declare_checkpoint_paths()
        self.policy_mode = str(
            self.declare_parameter("policy_mode", "force_conditioned").value
        )
        self.device = str(self.declare_parameter("device", "cuda").value)
        self.inference_rate_hz = float(
            self.declare_parameter("inference_rate_hz", 20.0).value
        )
        self.image_size = self._declare_image_size()
        self.maximum_inference_age_sec = float(
            self.declare_parameter("maximum_inference_age_sec", 0.10).value
        )
        maximum_image_age_sec = float(
            self.declare_parameter("maximum_image_age_sec", 0.10).value
        )
        maximum_state_age_sec = float(
            self.declare_parameter("maximum_state_age_sec", 0.05).value
        )
        self.physically_disabled = bool(
            self.declare_parameter("physically_disabled", True).value
        )
        wrench_topic = str(
            self.declare_parameter("wrench_topic", "/ur_ft").value
        )
        calibration = self._declare_force_calibration()

        self._validate_configuration(
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            wrench_topic=wrench_topic,
            calibration=calibration,
        )

        self.adapter = ForceACTPolicyAdapter(
            [str(path) for path in self.checkpoint_paths],
            policy_mode=self.policy_mode,
            device=self.device,
        )
        self.buffer = ForceObservationBuffer(
            self,
            image_size=self.image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            calibration=calibration,
            wrench_topic=wrench_topic,
        )

        self.raw_publisher = self.create_publisher(
            Float64MultiArray, "/learned_qdot_raw", 10
        )
        self.uncertainty_publisher = self.create_publisher(
            Float64MultiArray, "/learning_uncertainty", 10
        )
        self.status_publisher = self.create_publisher(
            String, "/learning_controller/status", 10
        )
        self.reset_calibration_service = self.create_service(
            Trigger,
            "/force_policy/reset_calibration",
            self._reset_calibration,
        )

        self.last_snapshot_stamp_ns: int | None = None
        self.timer = self.create_timer(1.0 / self.inference_rate_hz, self._infer)

        initial_state = (
            "CALIBRATING_PHYSICALLY_DISABLED"
            if self.physically_disabled
            else "CALIBRATING_RAW_OUTPUT_ONLY"
        )
        calibration_count, calibration_required = self.buffer.calibration_progress
        self._publish_status(
            initial_state,
            policy_mode=self.policy_mode,
            calibration=f"{calibration_count}/{calibration_required}",
        )
        self.get_logger().warning(
            "Force ACT inference publishes /learned_qdot_raw only. "
            "It never publishes /robot_qdot_cmd."
        )
        self.get_logger().info(
            f"Loaded {len(self.checkpoint_paths)} checkpoint(s), "
            f"mode='{self.policy_mode}', device='{self.device}', "
            f"rate={self.inference_rate_hz:.2f} Hz."
        )

    def _declare_checkpoint_paths(self) -> tuple[Path, ...]:
        descriptor = ParameterDescriptor(
            type=ParameterType.PARAMETER_STRING_ARRAY,
            description=(
                "Ordered list of Step 7 or Step 8 ACT checkpoint directories. "
                "Step 8 entries may be checkpoint directories or pretrained_model."
            ),
        )
        parameter = self.declare_parameter(
            "checkpoints",
            Parameter.Type.STRING_ARRAY,
            descriptor=descriptor,
        )
        raw_checkpoints = list(parameter.value)
        if not raw_checkpoints:
            raise ValueError(
                "Parameter 'checkpoints' must contain at least one checkpoint directory."
            )

        paths: list[Path] = []
        missing: list[str] = []
        for raw_path in raw_checkpoints:
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError(
                    "Every entry in parameter 'checkpoints' must be a non-empty string."
                )
            path = Path(raw_path).expanduser().resolve()
            paths.append(path)
            if not path.is_dir():
                missing.append(str(path))
        if missing:
            raise FileNotFoundError(
                "The following checkpoint directories do not exist: "
                + ", ".join(missing)
            )
        return tuple(paths)

    def _declare_image_size(self) -> tuple[int, int]:
        parameter = self.declare_parameter(
            "image_size",
            list(DEFAULT_IMAGE_SIZE),
            descriptor=ParameterDescriptor(
                description="Inference image size as [width, height]."
            ),
        )
        values = list(parameter.value)
        if len(values) != 2:
            raise ValueError(
                "Parameter 'image_size' must have exactly two values: [width, height]."
            )
        width, height = int(values[0]), int(values[1])
        if width <= 0 or height <= 0:
            raise ValueError("Both image_size values must be positive.")
        return width, height

    def _declare_force_calibration(self) -> ForceCalibrationConfig:
        return ForceCalibrationConfig(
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

    def _validate_configuration(
        self,
        *,
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        wrench_topic: str,
        calibration: ForceCalibrationConfig,
    ) -> None:
        finite_positive = {
            "inference_rate_hz": self.inference_rate_hz,
            "maximum_inference_age_sec": self.maximum_inference_age_sec,
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
            "clip_force_newton": calibration.clip_force_newton,
            "clip_torque_newton_meter": calibration.clip_torque_newton_meter,
            "calibration_max_force_std": calibration.maximum_std_force_newton,
            "calibration_max_torque_std": calibration.maximum_std_torque_newton_meter,
        }
        for name, value in finite_positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"Parameter '{name}' must be finite and positive.")
        if calibration.samples < 10:
            raise ValueError("Parameter 'ft_calibration_samples' must be at least 10.")
        if self.policy_mode not in SUPPORTED_POLICY_MODES:
            raise ValueError(
                f"Parameter 'policy_mode' must be one of {SUPPORTED_POLICY_MODES}."
            )
        if not self.device.strip():
            raise ValueError("Parameter 'device' must not be empty.")
        if not wrench_topic.strip() or not wrench_topic.startswith("/"):
            raise ValueError("Parameter 'wrench_topic' must be an absolute ROS topic.")

    def _reset_calibration(self, request: Trigger.Request, response: Trigger.Response):
        del request
        self.buffer.reset_calibration()
        self.adapter.reset()
        self.last_snapshot_stamp_ns = None
        response.success = True
        response.message = "F/T calibration and policy action queues were reset."
        self._publish_status(
            "CALIBRATION_RESET",
            policy_mode=self.policy_mode,
            calibration="0/pending",
        )
        return response

    def _publish_status(self, state: str, **fields: Any) -> None:
        message = String()
        message.data = json.dumps(
            {"state": state, **fields}, sort_keys=True, allow_nan=False
        )
        self.status_publisher.publish(message)

    @staticmethod
    def _validated_vector(value: Any, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (DOF,):
            raise RuntimeError(
                f"{name} must have shape ({DOF},), received {vector.shape}"
            )
        if not np.all(np.isfinite(vector)):
            raise RuntimeError(f"{name} contains non-finite values")
        return vector

    def _infer(self) -> None:
        try:
            observation = self.buffer.snapshot()
            if observation.stamp_ns == self.last_snapshot_stamp_ns:
                return

            started = time.perf_counter()
            action, uncertainty = self.adapter.predict(observation)
            latency_sec = time.perf_counter() - started
            if (
                not np.isfinite(latency_sec)
                or latency_sec > self.maximum_inference_age_sec
            ):
                raise RuntimeError(
                    f"inference latency {latency_sec:.4f} s exceeds "
                    f"limit {self.maximum_inference_age_sec:.4f} s"
                )

            action_vector = self._validated_vector(action, "action")
            uncertainty_vector = self._validated_vector(
                uncertainty, "uncertainty"
            )
            raw_message = Float64MultiArray()
            raw_message.data = action_vector.tolist()
            uncertainty_message = Float64MultiArray()
            uncertainty_message.data = uncertainty_vector.tolist()
            self.raw_publisher.publish(raw_message)
            self.uncertainty_publisher.publish(uncertainty_message)
            self.last_snapshot_stamp_ns = observation.stamp_ns

            state = (
                "INFERENCE_OK_DISABLED"
                if self.physically_disabled
                else "INFERENCE_OK_RAW_ONLY"
            )
            self._publish_status(
                state,
                policy_mode=self.policy_mode,
                calibrated=True,
                latency_ms=latency_sec * 1000.0,
                image_age_ms=float(observation.image_age_sec) * 1000.0,
                state_age_ms=float(observation.state_age_sec) * 1000.0,
            )
        except Exception as error:  # Keep the timer alive after transient failures.
            count, required = self.buffer.calibration_progress
            reason = str(error)
            self._publish_status(
                "INFERENCE_BLOCKED",
                policy_mode=self.policy_mode,
                reason=reason,
                calibration=f"{count}/{required}",
            )
            self.get_logger().warning(f"Inference blocked: {reason}")


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: ForceACTInferenceNode | None = None
    try:
        node = ForceACTInferenceNode()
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
