from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    package_share = Path(
        get_package_share_directory("gello_ros2")
    )
    parameter_file = package_share / "config" / "gello_publisher.yaml"

    return LaunchDescription(
        [
            Node(
                package="gello_ros2",
                executable="gello_publisher",
                name="gello_publisher",
                output="screen",
                parameters=[str(parameter_file)],
            )
        ]
    )