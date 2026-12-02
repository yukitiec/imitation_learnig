#!/usr/bin/env python3

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional, Sequence

import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


class MujocoRobotControlNode(Node):
    """Drive a simulated UR5e from GELLO joint-position commands."""

    def __init__(self) -> None:
        super().__init__("mujoco_robot_control")

        # --------------------------------------------------------------
        # Parameters
        # --------------------------------------------------------------
        self.declare_parameter(
            "xml_path",
            (
                "/gello/third_party/mujoco_menagerie/"
                "universal_robots_ur5e/ur5e.xml"
            ),
        )
        self.declare_parameter("command_topic", "/q_gello")
        self.declare_parameter("simulation_rate_hz", 500.0)
        self.declare_parameter("publish_rate_hz", 30.0)
        self.declare_parameter("command_timeout_sec", 1.0)
        self.declare_parameter("enable_viewer", True)
        self.declare_parameter("print_joint_state", False)
        self.declare_parameter("end_effector_site", "attachment_site")
        self.declare_parameter("command_limit_margin", 0.01)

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

        self.declare_parameter(
            "initial_joint_positions",
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )

        self._xml_path = Path(
            str(self.get_parameter("xml_path").value)
        ).expanduser().resolve()

        self._command_topic = str(
            self.get_parameter("command_topic").value
        )
        self._simulation_rate_hz = float(
            self.get_parameter("simulation_rate_hz").value
        )
        self._publish_rate_hz = float(
            self.get_parameter("publish_rate_hz").value
        )
        self._command_timeout_sec = float(
            self.get_parameter("command_timeout_sec").value
        )
        self._enable_viewer = bool(
            self.get_parameter("enable_viewer").value
        )
        self._print_joint_state = bool(
            self.get_parameter("print_joint_state").value
        )
        self._end_effector_site = str(
            self.get_parameter("end_effector_site").value
        )
        self._command_limit_margin = float(
            self.get_parameter("command_limit_margin").value
        )

        self._joint_names = list(
            self.get_parameter("joint_names").value
        )
        initial_positions = np.asarray(
            self.get_parameter("initial_joint_positions").value,
            dtype=np.float64,
        )

        self._validate_parameters(initial_positions)

        # --------------------------------------------------------------
        # Load the official MuJoCo Menagerie UR5e model
        # --------------------------------------------------------------
        if not self._xml_path.is_file():
            raise FileNotFoundError(
                f"UR5e MJCF does not exist: {self._xml_path}"
            )

        self.get_logger().info(
            f"Loading UR5e model from {self._xml_path}"
        )

        self._model = mujoco.MjModel.from_xml_path(
            self._xml_path.as_posix()
        )
        self._data = mujoco.MjData(self._model)

        self._arm_dofs = 6

        if self._model.nu < self._arm_dofs:
            raise RuntimeError(
                "The MuJoCo model must provide at least six actuators. "
                f"Found {self._model.nu}."
            )

        if self._model.nq < self._arm_dofs:
            raise RuntimeError(
                "The MuJoCo model must provide at least six joint "
                f"position variables. Found {self._model.nq}."
            )

        self._ee_site_id = mujoco.mj_name2id(
            self._model,
            mujoco.mjtObj.mjOBJ_SITE,
            self._end_effector_site,
        )

        if self._ee_site_id < 0:
            available_sites = [
                mujoco.mj_id2name(
                    self._model,
                    mujoco.mjtObj.mjOBJ_SITE,
                    index,
                )
                for index in range(self._model.nsite)
            ]

            raise RuntimeError(
                f"End-effector site '{self._end_effector_site}' "
                f"was not found. Available sites: {available_sites}"
            )

        # --------------------------------------------------------------
        # Initialize simulation
        # --------------------------------------------------------------
        self._state_lock = threading.Lock()
        self._viewer = None
        self._viewer_checked = False
        self._shutting_down = False
        self._received_command = False
        self._warned_about_timeout = False
        self._last_command_time = self.get_clock().now()

        mujoco.mj_resetData(self._model, self._data)

        self._data.qpos[: self._arm_dofs] = initial_positions
        self._joint_command = initial_positions.copy()

        if self._model.nu >= self._arm_dofs:
            self._data.ctrl[: self._arm_dofs] = initial_positions

        mujoco.mj_forward(self._model, self._data)

        self._joint_lower_limits, self._joint_upper_limits = (
            self._extract_joint_limits()
        )

        # --------------------------------------------------------------
        # ROS interfaces
        # --------------------------------------------------------------
        self._command_subscription = self.create_subscription(
            Float64MultiArray,
            self._command_topic,
            self._command_callback,
            10,
        )

        self._q_ur_publisher = self.create_publisher(
            Float64MultiArray,
            "/q_ur",
            10,
        )
        self._pose_ee_publisher = self.create_publisher(
            Float64MultiArray,
            "/pose_ee",
            10,
        )
        self._force_ee_publisher = self.create_publisher(
            Float64MultiArray,
            "/f_ee",
            10,
        )
        self._torque_ee_publisher = self.create_publisher(
            Float64MultiArray,
            "/tau_ee",
            10,
        )
        self._joint_state_publisher = self.create_publisher(
            JointState,
            "/joint_states",
            10,
        )

        self._simulation_timer = self.create_timer(
            1.0 / self._simulation_rate_hz,
            self._simulation_step,
        )
        self._publish_timer = self.create_timer(
            1.0 / self._publish_rate_hz,
            self._publish_robot_state,
        )

        self.get_logger().info(
            "MuJoCo UR5e robot-control node started."
        )
        self.get_logger().info(
            f"Subscribing to {self._command_topic}."
        )
        self.get_logger().info(
            f"Simulation rate: {self._simulation_rate_hz:.1f} Hz; "
            f"state publication rate: {self._publish_rate_hz:.1f} Hz."
        )
        self.get_logger().info(
            "The GELLO gripper command is intentionally not applied "
            "to the simulated UR5e."
        )
        self.get_logger().warning(
            "/f_ee and /tau_ee publish zeros in Step 1.2 because "
            "the current UR5e MJCF has no end-effector wrench sensor."
        )

    def _validate_parameters(
        self,
        initial_positions: np.ndarray,
    ) -> None:
        if self._simulation_rate_hz <= 0.0:
            raise ValueError(
                "simulation_rate_hz must be greater than zero."
            )

        if self._publish_rate_hz <= 0.0:
            raise ValueError(
                "publish_rate_hz must be greater than zero."
            )

        if self._command_timeout_sec <= 0.0:
            raise ValueError(
                "command_timeout_sec must be greater than zero."
            )

        if len(self._joint_names) != 6:
            raise ValueError(
                "joint_names must contain exactly six UR5e joints."
            )

        if initial_positions.size != 6:
            raise ValueError(
                "initial_joint_positions must contain six values."
            )

        if not np.all(np.isfinite(initial_positions)):
            raise ValueError(
                "initial_joint_positions contains a nonfinite value."
            )

    def _extract_joint_limits(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        lower = np.full(self._arm_dofs, -np.inf)
        upper = np.full(self._arm_dofs, np.inf)

        for joint_index in range(self._arm_dofs):
            joint_type = self._model.jnt_type[joint_index]

            if joint_type not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                continue

            if self._model.jnt_limited[joint_index]:
                lower[joint_index] = (
                    self._model.jnt_range[joint_index, 0]
                    + self._command_limit_margin
                )

                upper[joint_index] = (
                    self._model.jnt_range[joint_index, 1]
                    - self._command_limit_margin
                )

        return lower, upper

    def _command_callback(
        self,
        message: Float64MultiArray,
    ) -> None:
        command = np.asarray(message.data, dtype=np.float64)

        if command.size != self._arm_dofs:
            self.get_logger().error(
                f"Rejected {self._command_topic}: expected "
                f"{self._arm_dofs} values, received {command.size}.",
                throttle_duration_sec=2.0,
            )
            return

        if not np.all(np.isfinite(command)):
            self.get_logger().error(
                "Rejected nonfinite GELLO command.",
                throttle_duration_sec=2.0,
            )
            return

        limited_command = np.clip(
            command,
            self._joint_lower_limits,
            self._joint_upper_limits,
        )

        if not np.allclose(command, limited_command):
            self.get_logger().warning(
                "GELLO command exceeded the UR5e joint limits and "
                "was clipped.",
                throttle_duration_sec=2.0,
            )

        with self._state_lock:
            self._joint_command = limited_command
            self._received_command = True
            self._warned_about_timeout = False
            self._last_command_time = self.get_clock().now()

    def _simulation_step(self) -> None:
        if self._shutting_down:
            return

        try:
            self._launch_viewer_if_required()

            with self._state_lock:
                command = self._joint_command.copy()
                received_command = self._received_command
                elapsed = (
                    self.get_clock().now() - self._last_command_time
                ).nanoseconds / 1.0e9

            # Hold the last valid position if communication stops.
            # Do not replace it with a new target.
            if (
                received_command
                and elapsed > self._command_timeout_sec
                and not self._warned_about_timeout
            ):
                self.get_logger().warning(
                    f"No {self._command_topic} message received for "
                    f"{elapsed:.2f} s. Holding the last valid command."
                )
                self._warned_about_timeout = True

            with self._state_lock:
                self._data.ctrl[: self._arm_dofs] = command
                mujoco.mj_step(self._model, self._data)

                if (
                    self._viewer is not None
                    and self._viewer.is_running()
                ):
                    self._viewer.sync()

            if (
                self._viewer_checked
                and self._viewer is not None
                and not self._viewer.is_running()
            ):
                self.get_logger().info(
                    "MuJoCo viewer was closed. Shutting down node."
                )
                self._shutting_down = True
                rclpy.shutdown()

        except Exception as error:
            self.get_logger().fatal(
                f"MuJoCo simulation failed: {error}"
            )
            self._shutting_down = True

            if rclpy.ok():
                rclpy.shutdown()

    def _launch_viewer_if_required(self) -> None:
        if not self._enable_viewer or self._viewer_checked:
            return

        self._viewer_checked = True

        try:
            self._viewer = mujoco.viewer.launch_passive(
                self._model,
                self._data,
            )
            self.get_logger().info("MuJoCo viewer opened.")
        except Exception as error:
            self._viewer = None
            self.get_logger().error(
                "Could not open the MuJoCo viewer. "
                f"The simulation will continue without a GUI: {error}"
            )

    def _publish_robot_state(self) -> None:
        if self._shutting_down:
            return

        with self._state_lock:
            q_ur = self._data.qpos[: self._arm_dofs].copy()
            qd_ur = self._data.qvel[: self._arm_dofs].copy()

            ee_position = self._data.site_xpos[
                self._ee_site_id
            ].copy()
            ee_rotation_matrix = self._data.site_xmat[
                self._ee_site_id
            ].reshape(3, 3).copy()

        ee_rotation_vector = self._matrix_to_rotation_vector(
            ee_rotation_matrix
        )

        q_message = Float64MultiArray()
        q_message.data = q_ur.tolist()
        self._q_ur_publisher.publish(q_message)

        pose_message = Float64MultiArray()
        pose_message.data = np.concatenate(
            [ee_position, ee_rotation_vector]
        ).tolist()
        self._pose_ee_publisher.publish(pose_message)

        # Placeholder topics for Step 1.2.
        # They remain zero until an explicit MuJoCo force/torque sensor
        # is added to the MJCF model.
        force_message = Float64MultiArray()
        force_message.data = [0.0, 0.0, 0.0]
        self._force_ee_publisher.publish(force_message)

        torque_message = Float64MultiArray()
        torque_message.data = [0.0, 0.0, 0.0]
        self._torque_ee_publisher.publish(torque_message)

        joint_state_message = JointState()
        joint_state_message.header.stamp = (
            self.get_clock().now().to_msg()
        )
        joint_state_message.name = self._joint_names
        joint_state_message.position = q_ur.tolist()
        joint_state_message.velocity = qd_ur.tolist()
        self._joint_state_publisher.publish(joint_state_message)

        if self._print_joint_state:
            formatted = np.array2string(
                q_ur,
                precision=3,
                suppress_small=True,
            )
            self.get_logger().info(
                f"Simulated UR5e configuration: {formatted}"
            )

    @staticmethod
    def _matrix_to_rotation_vector(
        rotation_matrix: np.ndarray,
    ) -> np.ndarray:
        """Convert a 3x3 rotation matrix to an axis-angle vector."""

        quaternion = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(
            quaternion,
            rotation_matrix.reshape(9),
        )

        quaternion_norm = np.linalg.norm(quaternion)

        if quaternion_norm < 1.0e-12:
            return np.zeros(3, dtype=np.float64)

        quaternion /= quaternion_norm

        # MuJoCo quaternion order is [w, x, y, z].
        if quaternion[0] < 0.0:
            quaternion = -quaternion

        scalar = float(
            np.clip(quaternion[0], -1.0, 1.0)
        )
        vector = quaternion[1:]
        vector_norm = np.linalg.norm(vector)

        if vector_norm < 1.0e-12:
            return np.zeros(3, dtype=np.float64)

        angle = 2.0 * np.arctan2(vector_norm, scalar)
        axis = vector / vector_norm

        return axis * angle

    def destroy_node(self) -> bool:
        self._shutting_down = True

        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass

        self.get_logger().info(
            "MuJoCo UR5e robot-control node stopped."
        )

        return super().destroy_node()


def main(args: Optional[Sequence[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[MujocoRobotControlNode] = None

    try:
        node = MujocoRobotControlNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        if node is not None:
            node.get_logger().fatal(str(error))
        else:
            print(
                "Failed to start MuJoCo robot-control node: "
                f"{error}"
            )
        raise
    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()