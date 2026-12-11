#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

VALID_CAMERA_MODES = ("ximea", "realsense")


def load_yaml_mapping(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"{label} YAML does not exist: {path}")
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise RuntimeError(f"Failed to parse {label} YAML {path}: {error}") from error
    if not isinstance(document, dict):
        raise RuntimeError(f"{label} YAML root must be a mapping: {path}")
    return document


def node_parameters(document: dict[str, Any], node_name: str, path: Path) -> dict[str, Any]:
    node = document.get(node_name)
    if not isinstance(node, dict):
        raise RuntimeError(f"{path} must define '{node_name}' as a mapping")
    parameters = node.get("ros__parameters")
    if not isinstance(parameters, dict):
        raise RuntimeError(f"{path} must define {node_name}.ros__parameters")
    return parameters


def as_bool(context: LaunchContext, name: str) -> bool:
    value = LaunchConfiguration(name).perform(context).strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise RuntimeError(f"Launch argument '{name}' must be true or false; got '{value}'")


def launch_setup(context: LaunchContext):
    camera_config_path = Path(
        LaunchConfiguration("camera_config").perform(context)
    ).expanduser().resolve()
    consumer_config_path = Path(
        LaunchConfiguration("consumer_config").perform(context)
    ).expanduser().resolve()
    camera_document = load_yaml_mapping(camera_config_path, "camera")
    consumer_document = load_yaml_mapping(consumer_config_path, "consumer")
    camera_parameters = node_parameters(camera_document, "cam_publish_node", camera_config_path)

    camera_mode = str(camera_parameters.get("camera_mode", "")).strip()
    if camera_mode not in VALID_CAMERA_MODES:
        raise RuntimeError(
            f"camera_mode must be one of {VALID_CAMERA_MODES}; got '{camera_mode}'"
        )

    enable_logger = as_bool(context, "enable_logger")
    enable_display = as_bool(context, "enable_display")
    if enable_logger:
        node_parameters(consumer_document, "data_logger_node", consumer_config_path)
    if enable_display:
        node_parameters(consumer_document, "display_node", consumer_config_path)

    actions = []
    if camera_mode == "realsense":
        realsense_share = Path(get_package_share_directory("realsense2_camera"))
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    str(realsense_share / "launch" / "rs_launch.py")
                ),
                launch_arguments={
                    "enable_color": "true",
                    "enable_depth": "true",
                    "rgb_camera.color_profile": "640x480x60",
                    "depth_module.depth_profile": "640x480x60",
                }.items(),
            )
        )

    actions.append(
        Node(
            package="cam_pkg",
            executable="cam_publish_node",
            name="cam_publish_node",
            output="screen",
            emulate_tty=True,
            parameters=[str(camera_config_path)],
        )
    )
    if enable_logger:
        actions.append(
            Node(
                package="cam_pkg",
                executable="data_logger_node",
                name="data_logger_node",
                output="screen",
                emulate_tty=True,
                parameters=[str(consumer_config_path)],
            )
        )
    if enable_display:
        actions.append(
            Node(
                package="cam_pkg",
                executable="display_node",
                name="display_node",
                output="screen",
                emulate_tty=True,
                parameters=[str(consumer_config_path)],
            )
        )
    return actions


def generate_launch_description() -> LaunchDescription:
    package_share = Path(get_package_share_directory("cam_pkg"))
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "camera_config",
                default_value=str(package_share / "config" / "cam_publish_runtime.yaml"),
                description="Absolute path to cam_publish_node parameters.",
            ),
            DeclareLaunchArgument(
                "consumer_config",
                default_value=str(package_share / "config" / "display_logger_qos.yaml"),
                description="Absolute path to display_node/data_logger_node parameters.",
            ),
            DeclareLaunchArgument(
                "enable_logger",
                default_value="true",
                description="Start data_logger_node.",
            ),
            DeclareLaunchArgument(
                "enable_display",
                default_value="true",
                description="Start display_node.",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
