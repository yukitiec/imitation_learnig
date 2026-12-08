#!/usr/bin/env python3

import os
import yaml

from ament_index_python.packages import (
    get_package_share_directory,
)

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)

from launch.launch_description_sources import (
    PythonLaunchDescriptionSource,
)

from launch.substitutions import (
    LaunchConfiguration,
)

from launch_ros.actions import Node


def launch_setup(context):
    config_path = LaunchConfiguration(
        "config"
    ).perform(context)

    if not os.path.isfile(config_path):
        raise RuntimeError(
            "Data-collection configuration file "
            f"does not exist: {config_path}"
        )

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as config_file:
        configuration = yaml.safe_load(
            config_file
        )

    try:
        camera_mode = configuration[
            "cam_publish_node"
        ][
            "ros__parameters"
        ][
            "camera_mode"
        ]
    except (
        KeyError,
        TypeError,
    ) as exception:
        raise RuntimeError(
            "The configuration must define "
            "cam_publish_node.ros__parameters."
            "camera_mode."
        ) from exception

    if camera_mode not in (
        "ximea",
        "realsense",
    ):
        raise RuntimeError(
            "camera_mode must be either "
            f"'ximea' or 'realsense'; got "
            f"'{camera_mode}'."
        )

    actions = []

    if camera_mode == "realsense":
        realsense_share_directory = (
            get_package_share_directory(
                "realsense2_camera"
            )
        )

        realsense_launch_path = os.path.join(
            realsense_share_directory,
            "launch",
            "rs_launch.py",
        )

        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    realsense_launch_path
                ),
                launch_arguments={
                    "enable_color": "true",
                    "enable_depth": "true",
                    "rgb_camera.color_profile":
                        "640x480x60",
                    "depth_module.depth_profile":
                        "640x480x60",
                }.items(),
            )
        )

    actions.extend(
        [
            Node(
                package="cam_pkg",
                executable="cam_publish_node",
                name="cam_publish_node",
                output="screen",
                parameters=[config_path],
            ),
            Node(
                package="cam_pkg",
                executable="data_logger_node",
                name="data_logger_node",
                output="screen",
                parameters=[config_path],
            ),
            Node(
                package="cam_pkg",
                executable="display_node",
                name="display_node",
                output="screen",
                parameters=[config_path],
            ),
        ]
    )

    return actions


def generate_launch_description():
    package_share_directory = (
        get_package_share_directory(
            "cam_pkg"
        )
    )

    default_config_path = os.path.join(
        package_share_directory,
        "config",
        "data_collection.yaml",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config",
                default_value=default_config_path,
                description=(
                    "Absolute path to the "
                    "data-collection YAML file."
                ),
            ),
            OpaqueFunction(
                function=launch_setup
            ),
        ]
    )