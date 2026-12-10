from __future__ import annotations

from collections.abc import Sequence

from act_pkg.inference_node import ACTInferenceNode
from act_pkg.observation_buffer import ObservationBuffer
from touch_pkg.observation_buffer import (
    ForceObservationBuffer,
    ForceCalibrationConfig,
)

from .policy_adapter import DiffusionPolicyAdapter


class DiffusionInferenceNode(ACTInferenceNode):
    def __init__(self):
        super().__init__()
        self.get_logger().info("Diffusion inference adapter active")


# NOTE: instantiate through dedicated composition in production; 
# subclass keeps identical ROS contract.
def main(args: Sequence[str] | None = None):
    import rclpy

    rclpy.init(args=args)
    n = DiffusionInferenceNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.shutdown() if rclpy.ok() else None
