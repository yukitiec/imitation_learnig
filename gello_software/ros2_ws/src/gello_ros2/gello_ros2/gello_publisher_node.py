#!/usr/bin/env python3

from __future__ import annotations

from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from std_msgs.msg import Float64MultiArray

from gello.agents.gello_agent import (
    DynamixelRobotConfig,
    GelloAgent,
)


class GelloPublisherNode(Node):
    """Read GELLO joint states and publish them as ROS 2 topics."""

    def __init__(self) -> None:
        super().__init__("gello_publisher")

        self.declare_parameter(
            "port",
            (
                "/dev/serial/by-id/"
                "usb-FTDI_USB__-__Serial_Converter_FTB8HNLG-if00-port0"
            ),
        )
        self.declare_parameter("publish_rate_hz", 30.0)
        self.declare_parameter("joint_ids", [1, 2, 3, 4, 5, 6])
        self.declare_parameter(
            "joint_offsets",
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        self.declare_parameter(
            "joint_signs",
            [1, -1, -1, -1, 1, 1],
        )
        self.declare_parameter("gripper_joint_id", 7)
        self.declare_parameter("gripper_open_degrees", 0)
        self.declare_parameter("gripper_closed_degrees", 0)
        self.declare_parameter(
            "start_joints",
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        )
        self.declare_parameter(
            "joint_names",
            [
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ],
        )

        self._port = (
            self.get_parameter("port")
            .get_parameter_value()
            .string_value
        )
        self._publish_rate_hz = (
            self.get_parameter("publish_rate_hz")
            .get_parameter_value()
            .double_value
        )
        self._joint_ids = list(
            self.get_parameter("joint_ids")
            .get_parameter_value()
            .integer_array_value
        )
        self._joint_offsets = list(
            self.get_parameter("joint_offsets")
            .get_parameter_value()
            .double_array_value
        )
        self._joint_signs = list(
            self.get_parameter("joint_signs")
            .get_parameter_value()
            .integer_array_value
        )
        self._joint_names = list(
            self.get_parameter("joint_names")
            .get_parameter_value()
            .string_array_value
        )

        gripper_joint_id = (
            self.get_parameter("gripper_joint_id")
            .get_parameter_value()
            .integer_value
        )
        gripper_open_degrees = (
            self.get_parameter("gripper_open_degrees")
            .get_parameter_value()
            .integer_value
        )
        gripper_closed_degrees = (
            self.get_parameter("gripper_closed_degrees")
            .get_parameter_value()
            .integer_value
        )

        start_joints = np.asarray(
            self.get_parameter("start_joints")
            .get_parameter_value()
            .double_array_value,
            dtype=np.float64,
        )

        self._validate_parameters(start_joints)

        dynamixel_config = DynamixelRobotConfig(
            joint_ids=self._joint_ids,
            joint_offsets=self._joint_offsets,
            joint_signs=self._joint_signs,
            gripper_config=(
                gripper_joint_id,
                gripper_open_degrees,
                gripper_closed_degrees,
            ),
        )

        self._agent: Optional[GelloAgent] = None

        try:
            self._agent = GelloAgent(
                port=self._port,
                dynamixel_config=dynamixel_config,
                start_joints=start_joints,
            )
        except Exception as error:
            self.get_logger().fatal(
                f"Failed to initialize GELLO on {self._port}: {error}"
            )
            raise

        self._q_publisher = self.create_publisher(
            Float64MultiArray,
            "/q_gello",
            10,
        )
        self._gripper_publisher = self.create_publisher(
            Float64,
            "/gripper_gello",
            10,
        )
        self._joint_state_publisher = self.create_publisher(
            JointState,
            "/gello/joint_states",
            10,
        )

        period = 1.0 / self._publish_rate_hz
        self._timer = self.create_timer(period, self._publish_state)

        self.get_logger().info(
            f"GELLO connected on {self._port}; "
            f"publishing at {self._publish_rate_hz:.1f} Hz."
        )

    def _validate_parameters(self, start_joints: np.ndarray) -> None:
        number_of_arm_joints = len(self._joint_ids)

        if self._publish_rate_hz <= 0.0:
            raise ValueError("publish_rate_hz must be greater than zero.")

        if len(self._joint_offsets) != number_of_arm_joints:
            raise ValueError(
                "joint_offsets must have the same length as joint_ids."
            )

        if len(self._joint_signs) != number_of_arm_joints:
            raise ValueError(
                "joint_signs must have the same length as joint_ids."
            )

        if any(sign not in (-1, 1) for sign in self._joint_signs):
            raise ValueError("Each joint sign must be either -1 or 1.")

        if len(self._joint_names) != number_of_arm_joints:
            raise ValueError(
                "joint_names must have the same length as joint_ids."
            )

        expected_state_length = number_of_arm_joints + 1
        if start_joints.size != expected_state_length:
            raise ValueError(
                "start_joints must contain six arm positions and one "
                "gripper value. "
                f"Expected {expected_state_length}, "
                f"received {start_joints.size}."
            )

    def _publish_state(self) -> None:
        if self._agent is None:
            return

        try:
            state = np.asarray(
                self._agent.act({}),
                dtype=np.float64,
            ).reshape(-1)
        except Exception as error:
            self.get_logger().error(
                f"Failed to read GELLO state: {error}",
                throttle_duration_sec=2.0,
            )
            return

        number_of_arm_joints = len(self._joint_ids)
        expected_state_length = number_of_arm_joints + 1

        if state.size != expected_state_length:
            self.get_logger().error(
                "Invalid GELLO state length: "
                f"expected {expected_state_length}, got {state.size}.",
                throttle_duration_sec=2.0,
            )
            return

        arm_positions = state[:number_of_arm_joints]
        gripper_position = float(state[-1])

        q_message = Float64MultiArray()
        q_message.data = arm_positions.tolist()
        self._q_publisher.publish(q_message)

        gripper_message = Float64()
        gripper_message.data = gripper_position
        self._gripper_publisher.publish(gripper_message)

        joint_state_message = JointState()
        joint_state_message.header.stamp = self.get_clock().now().to_msg()
        joint_state_message.name = self._joint_names
        joint_state_message.position = arm_positions.tolist()
        self._joint_state_publisher.publish(joint_state_message)

    def destroy_node(self) -> bool:
        self.get_logger().info("Stopping GELLO publisher.")
        self._agent = None
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node: Optional[GelloPublisherNode] = None

    try:
        node = GelloPublisherNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        if node is not None:
            node.get_logger().fatal(str(error))
        else:
            print(f"Failed to start GELLO publisher: {error}")
        raise
    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()