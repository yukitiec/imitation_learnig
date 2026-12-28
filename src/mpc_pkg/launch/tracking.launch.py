#!/usr/bin/env python3
"""Launch the configured camera publisher, IBVS tracking, display, and adaptive target nodes.

Camera parameters are loaded from cam_pkg's ROS 2 parameter YAML, not from
ibvs.yaml. The latter is passed as a path to the IBVS Python nodes.
"""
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


def parse_bool_arg(raw_value: str, name: str) -> bool:
    """Parse a standard ROS 2 launch boolean string."""
    normalized = raw_value.strip().lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise RuntimeError(f"Launch argument '{name}' must be boolean; got '{raw_value}'")


def load_yaml_mapping(path: Path, label: str) -> dict[str, Any]:
    """Fail early on missing, malformed, or non-mapping configuration files."""
    if not path.is_file():
        raise RuntimeError(f"{label} YAML does not exist: {path}")
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise RuntimeError(f"Failed to parse {label} YAML {path}: {error}") from error
    if not isinstance(document, dict):
        raise RuntimeError(f"{label} YAML root must be a mapping: {path}")
    return document


def camera_node_parameters(document: dict[str, Any], path: Path) -> dict[str, Any]:
    """Read the cam_publish_node.ros__parameters mapping from camera YAML."""
    node = document.get("cam_publish_node")
    if not isinstance(node, dict):
        raise RuntimeError(f"{path} must define 'cam_publish_node' as a mapping")
    parameters = node.get("ros__parameters")
    if not isinstance(parameters, dict):
        raise RuntimeError(f"{path} must define cam_publish_node.ros__parameters")
    return parameters


def launch_setup(context: LaunchContext):
    camera_config_path = Path(
        LaunchConfiguration("camera_config").perform(context)
    ).expanduser().resolve()
    ibvs_config_path = Path(
        LaunchConfiguration("config_path").perform(context)
    ).expanduser().resolve()
    adaptive_enabled = parse_bool_arg(
        LaunchConfiguration("adaptive_target_enabled").perform(context),
        "adaptive_target_enabled",
    )

    camera_document = load_yaml_mapping(camera_config_path, "camera")
    ibvs_document = load_yaml_mapping(ibvs_config_path, "IBVS")
    camera_parameters = camera_node_parameters(camera_document, camera_config_path)

    camera_mode = str(camera_parameters.get("camera_mode", "")).strip().lower()
    if camera_mode not in VALID_CAMERA_MODES:
        raise RuntimeError(
            f"camera_mode must be one of {VALID_CAMERA_MODES}; got '{camera_mode}'"
        )

    runtime = ibvs_document.get("runtime")
    if not isinstance(runtime, dict):
        raise RuntimeError(f"{ibvs_config_path} must define 'runtime' as a mapping")
    for key in ("input_topic", "tracking_topic", "output_root"):
        if not isinstance(runtime.get(key), str) or not runtime[key].strip():
            raise RuntimeError(f"{ibvs_config_path} must define runtime.{key}")
    if camera_mode == "realsense" and runtime.get("require_ximea", True):
        raise RuntimeError(
            "IBVS requires XIMEA synchronized pairs, but camera_mode=realsense. "
            "Select ximea or explicitly set runtime.require_ximea=false."
        )

    actions = []
    if camera_mode == "realsense":
        realsense_share = Path(get_package_share_directory("realsense2_camera"))
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(realsense_share / "launch" / "rs_launch.py")),
                launch_arguments={
                    "enable_color": "true",
                    "enable_depth": "true",
                    "rgb_camera.color_profile": "640x480x60",
                    "depth_module.depth_profile": "640x480x60",
                }.items(),
            )
        )

    actions.extend([
        Node(
            package="cam_pkg",
            executable="cam_publish_node",
            name="cam_publish_node",
            output="screen",
            emulate_tty=True,
            parameters=[str(camera_config_path)],
        ),
        Node(
            package="mpc_pkg",
            executable="ibvs_tracking_node",
            name="ibvs_tracking_node",
            output="screen",
            emulate_tty=True,
            parameters=[{"config_path": str(ibvs_config_path)}],
        ),
        Node(
            package="mpc_pkg",
            executable="ibvs_display_node",
            name="ibvs_display_node",
            output="screen",
            emulate_tty=True,
            parameters=[{"config_path": str(ibvs_config_path)}],
        ),
        Node(
            package="mpc_pkg",
            executable="adaptive_target_node",
            name="adaptive_target_node",
            output="screen",
            emulate_tty=True,
            parameters=[{
                "config_path": str(ibvs_config_path),
                "enable_on_start": adaptive_enabled,
            }],
        ),
    ])
    return actions


def generate_launch_description() -> LaunchDescription:
    camera_share = Path(get_package_share_directory("cam_pkg"))
    return LaunchDescription([
        DeclareLaunchArgument(
            "camera_config",
            default_value=str(camera_share / "config" / "cam_publish_runtime.yaml"),
            description="ROS 2 parameters YAML for cam_publish_node.",
        ),
        DeclareLaunchArgument(
            "config_path",
            default_value="/workspace/src/mpc_pkg/config/ibvs.yaml",
            description="IBVS runtime YAML used by tracking, display, and target nodes.",
        ),
        DeclareLaunchArgument(
            "adaptive_target_enabled",
            default_value="false",
            description="Enable adaptive_target_node publication on startup (false keeps manual targets safe).",
        ),
        OpaqueFunction(function=launch_setup),
    ])