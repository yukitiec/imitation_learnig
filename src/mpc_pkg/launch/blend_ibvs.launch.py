#!/usr/bin/env python3
"""Launch file for combined IBVS + Imitation Learning hitting control.

Decouples camera publication from ``cam_pkg/launch/camera_pipeline.launch.py``:
starts a single ``cam_publish_node`` alongside ``ibvs_tracking_node``,
``adaptive_target_node``, ``ibvs_blend_control_node``, and ``display_blend_node``.
An Imitation Learning inference node (act_pkg, touch_pkg, diffusion_pkg, or
flow_pkg) can be launched in a separate terminal and will automatically share
``/camera/synchronized_images`` and feed ``/learned_qdot_raw``.
"""
from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    config_path = LaunchConfiguration("config_path")
    camera_config = LaunchConfiguration("camera_config")
    launch_camera = LaunchConfiguration("launch_camera")
    adaptive_target_enabled = LaunchConfiguration("adaptive_target_enabled")
    tracking_loss_grace_sec = LaunchConfiguration("tracking_loss_grace_sec")
    enable_blend_display = LaunchConfiguration("enable_blend_display")

    return LaunchDescription([
        DeclareLaunchArgument(
            "config_path",
            default_value="/workspace/src/mpc_pkg/config/ibvs_blend.yaml",
            description="Shared YAML for tracking, adaptive target, blend control, and logging.",
        ),
        DeclareLaunchArgument(
            "camera_config",
            default_value="/workspace/src/cam_pkg/config/cam_publish_runtime.yaml",
            description="ROS 2 parameter YAML for cam_publish_node.",
        ),
        DeclareLaunchArgument(
            "launch_camera",
            default_value="true",
            description="Start cam_publish_node here (keep true unless already running elsewhere).",
        ),
        DeclareLaunchArgument(
            "adaptive_target_enabled",
            default_value="false",
            description="Enable adaptive ball target publication immediately at startup.",
        ),
        DeclareLaunchArgument(
            "tracking_loss_grace_sec",
            default_value="-1.0",
            description="Override tracking-loss grace window in seconds (<0 uses ibvs_blend.yaml).",
        ),
        DeclareLaunchArgument(
            "enable_blend_display",
            default_value="true",
            description="Start mpc_pkg/display_blend_node for CSV logging and blend_dashboard.mp4.",
        ),
        LogInfo(
            msg=(
                "IBVS + IL Blend Controller starts IDLE. Arming sequence: "
                "1) /ibvs/adaptive_target_enabled (true) -> "
                "2) /ibvs_blend/set_pre_enable (true) -> "
                "3) /ur_driver/set_enabled (true) -> "
                "4) /ibvs_blend/set_active (true)."
            )
        ),
        Node(
            package="cam_pkg",
            executable="cam_publish_node",
            name="cam_publish_node",
            output="screen",
            emulate_tty=True,
            condition=IfCondition(launch_camera),
            parameters=[camera_config],
        ),
        Node(
            package="mpc_pkg",
            executable="ibvs_tracking_node",
            name="ibvs_tracking_node",
            output="screen",
            emulate_tty=True,
            respawn=False,
            parameters=[{"config_path": config_path}],
        ),
        Node(
            package="mpc_pkg",
            executable="adaptive_target_node",
            name="adaptive_target_node",
            output="screen",
            emulate_tty=True,
            respawn=False,
            parameters=[{
                "config_path": config_path,
                "enable_on_start": ParameterValue(adaptive_target_enabled, value_type=bool),
            }],
        ),
        Node(
            package="mpc_pkg",
            executable="ibvs_blend_control_node",
            name="ibvs_blend_control_node",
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
        Node(
            package="mpc_pkg",
            executable="display_blend_node",
            name="display_blend_node",
            output="screen",
            emulate_tty=True,
            respawn=False,
            condition=IfCondition(enable_blend_display),
            parameters=[{"config_path": config_path}],
        ),
    ])