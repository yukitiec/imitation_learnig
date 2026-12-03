from pathlib import Path

from ament_index_python.packages import (
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    package_share = Path(
        get_package_share_directory("gello_ros2")
    )

	#calibrated GELLO setup 
    gello_parameter_file = (
        package_share / "config" / "gello_publisher.yaml"	
    )
	# Mujoco simulation setup.
    simulation_parameter_file = (
        package_share
        / "config"
        / "mujoco_robot_control.yaml"
    )

    use_simulation = LaunchConfiguration("use_simulation")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_simulation",
                default_value="true",
                description=(
                    "Start the MuJoCo UR5e robot-control node."
                ),
            ),
            Node(
                package="gello_ros2",
                executable="gello_publisher",
                name="gello_publisher",
                output="screen",
                parameters=[str(gello_parameter_file)],
            ),
            Node(
                package="gello_ros2",
                executable="mujoco_robot_control",
                name="mujoco_robot_control",
                output="screen",
                parameters=[str(simulation_parameter_file)],
                condition=IfCondition(use_simulation),
            ),
        ]
    )