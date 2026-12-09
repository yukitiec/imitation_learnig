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
from std_msgs.msg import Float64MultiArray, String
from rclpy.parameter import Parameter

from .observation_buffer import ObservationBuffer
from .policy_adapter import ACTPolicyAdapter


DOF = 6
DEFAULT_IMAGE_SIZE = (512, 512)


class ACTInferenceNode(Node):
    """Publish validated raw ACT predictions without commanding the robot.

    This node publishes only ``/learned_qdot_raw`` and uncertainty estimates.
    The separate command-filter node remains responsible for arming, watchdogs,
    filtering, acceleration limiting, and publishing ``/robot_qdot_cmd``.
    """

    def __init__(self) -> None:
        super().__init__("act_inference_node")

        self.checkpoint_paths = self._declare_checkpoint_paths()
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
        use_ee_pose = bool(self.declare_parameter("use_ee_pose", False).value)
        use_ee_twist = bool(self.declare_parameter("use_ee_twist", False).value)
        use_ft = bool(self.declare_parameter("use_ft", False).value)

        self._validate_configuration(
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
        )

        self.adapter = ACTPolicyAdapter(
            [str(path) for path in self.checkpoint_paths], self.device
        )
        self.buffer = ObservationBuffer(
            self,
            image_size=self.image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            use_ee_pose=use_ee_pose,
            use_ee_twist=use_ee_twist,
            use_ft=use_ft,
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

        self.last_snapshot_stamp_ns: int | None = None
        self.timer = self.create_timer(
            1.0 / self.inference_rate_hz, self._infer
        )

        initial_state = (
            "READY_PHYSICALLY_DISABLED"
            if self.physically_disabled
            else "READY_RAW_OUTPUT_ONLY"
        )
        self._publish_status(initial_state)
        self.get_logger().warning(
            "ACT inference publishes /learned_qdot_raw only. "
            "It never publishes /robot_qdot_cmd."
        )
        self.get_logger().info(
            f"Loaded {len(self.checkpoint_paths)} checkpoint(s) on "
            f"device '{self.device}' at {self.inference_rate_hz:.2f} Hz."
        )

    def _declare_checkpoint_paths(self) -> tuple[Path, ...]:
        descriptor = ParameterDescriptor(
            type=ParameterType.PARAMETER_STRING_ARRAY,
            description="Ordered list of ACT checkpoint directories.",
        )

        parameter = self.declare_parameter(
            "checkpoints",
            Parameter.Type.STRING_ARRAY,
            descriptor=descriptor,
        )

        raw_checkpoints = list(parameter.value)

        if not raw_checkpoints:
            raise ValueError(
                "Parameter 'checkpoints' must contain at least one "
                "checkpoint directory."
            )

        checkpoint_paths: list[Path] = []
        missing_paths: list[str] = []

        for raw_path in raw_checkpoints:
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError(
                    "Every entry in parameter 'checkpoints' must be "
                    "a non-empty string."
                )

            checkpoint_path = Path(raw_path).expanduser().resolve()
            checkpoint_paths.append(checkpoint_path)

            if not checkpoint_path.is_dir():
                missing_paths.append(str(checkpoint_path))

        if missing_paths:
            raise FileNotFoundError(
                "The following checkpoint directories do not exist: "
                + ", ".join(missing_paths)
            )

        return tuple(checkpoint_paths)

    def _declare_image_size(self) -> tuple[int, int]:
        parameter = self.declare_parameter(
            "image_size",
            [512, 512],
            descriptor=ParameterDescriptor(
                description="Inference image size as [width, height].",
            ),
        )

        values = list(parameter.value)

        if len(values) != 2:
            raise ValueError(
                "Parameter 'image_size' must contain exactly "
                "two integers: [width, height]."
            )

        width, height = int(values[0]), int(values[1])

        if width <= 0 or height <= 0:
            raise ValueError(
                "Both values in parameter 'image_size' must be positive."
            )

        return width, height

    def _validate_configuration(
        self,
        *,
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
    ) -> None:
        finite_positive = {
            "inference_rate_hz": self.inference_rate_hz,
            "maximum_inference_age_sec": self.maximum_inference_age_sec,
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }
        for name, value in finite_positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"Parameter '{name}' must be finite and positive.")

        if not self.device.strip():
            raise ValueError("Parameter 'device' must not be empty.")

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
                latency_ms=latency_sec * 1000.0,
                image_age_ms=float(observation.image_age_sec) * 1000.0,
                state_age_ms=float(observation.state_age_sec) * 1000.0,
            )
        except Exception as error:  # Keep the timer alive after transient failures.
            reason = str(error)
            self._publish_status("INFERENCE_BLOCKED", reason=reason)
            self.get_logger().warning(f"Inference blocked: {reason}")


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: ACTInferenceNode | None = None
    try:
        node = ACTInferenceNode()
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
