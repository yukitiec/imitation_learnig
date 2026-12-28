#!/usr/bin/env python3
"""Launch stereo tracking, adaptive target prediction, and hitting IBVS control.

This launch file does NOT start the UR driver or enable speedJ. No robot motion
occurs until the operator explicitly runs the pre-enable -> UR enable -> active
service sequence.
"""
from __future__ import annotations

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    config_path = LaunchConfiguration("config_path")
    camera_config = LaunchConfiguration("camera_config")
    adaptive_target_enabled = LaunchConfiguration("adaptive_target_enabled")
    tracking_loss_grace_sec = LaunchConfiguration("tracking_loss_grace_sec")

    tracking_launch = str(Path("/workspace/src/mpc_pkg/launch/tracking.launch.py"))

    return LaunchDescription([
        DeclareLaunchArgument(
            "config_path",
            default_value="/workspace/src/mpc_pkg/config/ibvs.yaml",
            description="IBVS runtime YAML shared by tracking, prediction, and hit control.",
        ),
        DeclareLaunchArgument(
            "camera_config",
            default_value="/workspace/src/cam_pkg/config/cam_publish_runtime.yaml",
            description="ROS 2 parameter YAML for cam_publish_node.",
        ),
        DeclareLaunchArgument(
            "adaptive_target_enabled",
            default_value="true",
            description="Start adaptive_target_node with prediction publication enabled.",
        ),
        DeclareLaunchArgument(
            "tracking_loss_grace_sec",
            default_value="-1.0",
            description="Override brief tracking-loss grace window in seconds (<0 uses ibvs.yaml).",
        ),
        LogInfo(
            msg=(
                "Hitting IBVS starts IDLE. Sequence to arm: "
                "1) /ibvs_hit/set_pre_enable (true) -> "
                "2) /ur_driver/set_enabled (true) -> "
                "3) /ibvs_hit/set_active (true)."
            )
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(tracking_launch),
            launch_arguments={
                "config_path": config_path,
                "camera_config": camera_config,
                "adaptive_target_enabled": adaptive_target_enabled,
            }.items(),
        ),
        Node(
            package="mpc_pkg",
            executable="ibvs_hit_control_node",
            name="ibvs_hit_control_node",
            output="screen",
            emulate_tty=True,
            respawn=False,
            parameters=[{
                "config_path": config_path,
                "tracking_loss_grace_sec": ParameterValue(
                    tracking_loss_grace_sec, value_type=float
                ),
            }],
        ),
    ])