from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

from .observation_buffer import ObservationBuffer
from .policy_adapter import ACTPolicyAdapter

DOF = 6


class ACTInferenceNode(Node):
    """Publishes raw ACT predictions only; never commands the UR driver directly."""

    def __init__(self) -> None:
        super().__init__("act_inference_node")
        checkpoints = self.declare_parameter("checkpoints", []).value
        device = self.declare_parameter("device", "cuda").value
        rate_hz = float(self.declare_parameter("inference_rate_hz", 20.0).value)
        image_size = self.declare_parameter("image_size", [512, 512]).value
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
        use_pose = bool(self.declare_parameter("use_ee_pose", False).value)
        use_twist = bool(self.declare_parameter("use_ee_twist", False).value)
        use_ft = bool(self.declare_parameter("use_ft", False).value)

        if rate_hz <= 0.0 or len(image_size) != 2:
            raise ValueError("Invalid inference rate or image_size")
        if not checkpoints:
            raise ValueError("checkpoints parameter is empty")

        self.adapter = ACTPolicyAdapter(checkpoints, str(device))
        self.buffer = ObservationBuffer(
            self,
            image_size=(int(image_size[0]), int(image_size[1])),
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            use_ee_pose=use_pose,
            use_ee_twist=use_twist,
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
        self.last_snapshot_stamp_ns = -1
        self.timer = self.create_timer(1.0 / rate_hz, self._infer)
        self._publish_status("READY_PHYSICALLY_DISABLED" if self.physically_disabled else "READY_RAW_OUTPUT_ONLY")
        self.get_logger().warning(
            "ACT inference publishes /learned_qdot_raw only. It never publishes /robot_qdot_cmd."
        )

    def _publish_status(self, state: str, **fields) -> None:
        message = String()
        message.data = json.dumps({"state": state, **fields}, sort_keys=True)
        self.status_publisher.publish(message)

    def _infer(self) -> None:
        try:
            observation = self.buffer.snapshot()
            if observation.stamp_ns == self.last_snapshot_stamp_ns:
                return
            started = time.perf_counter()
            action, uncertainty = self.adapter.predict(observation)
            latency = time.perf_counter() - started
            if latency > self.maximum_inference_age_sec:
                raise RuntimeError(f"inference latency {latency:.4f} s exceeds limit")
            if np.any(~np.isfinite(action)) or np.any(~np.isfinite(uncertainty)):
                raise RuntimeError("non-finite policy output")

            raw = Float64MultiArray()
            raw.data = action.tolist()
            sigma = Float64MultiArray()
            sigma.data = uncertainty.tolist()
            self.raw_publisher.publish(raw)
            self.uncertainty_publisher.publish(sigma)
            self.last_snapshot_stamp_ns = observation.stamp_ns
            self._publish_status(
                "INFERENCE_OK_DISABLED" if self.physically_disabled else "INFERENCE_OK_RAW_ONLY",
                latency_ms=latency * 1000.0,
                image_age_ms=observation.image_age_sec * 1000.0,
                state_age_ms=observation.state_age_sec * 1000.0,
            )
        except Exception as error:
            self._publish_status("INFERENCE_BLOCKED", reason=str(error))
            self.get_logger().warning(f"Inference blocked: {error}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = ACTInferenceNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
