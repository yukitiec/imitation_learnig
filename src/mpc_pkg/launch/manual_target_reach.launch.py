#!/usr/bin/env python3
"""Launch stereo tracking, IBVS controller, and target display.

UR driver and learning controller are deliberately excluded. The IBVS node
starts IDLE and never enables the UR driver by itself.
"""
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = LaunchConfiguration('config_path')
    camera = LaunchConfiguration('camera_config')
    tracking_launch = str(Path('/workspace/src/mpc_pkg/launch/tracking.launch.py'))
    return LaunchDescription([
        DeclareLaunchArgument('config_path', default_value='/workspace/src/mpc_pkg/config/ibvs.yaml'),
        DeclareLaunchArgument('camera_config', default_value='/workspace/src/cam_pkg/config/cam_publish_runtime.yaml'),
        LogInfo(msg='Manual IBVS starts disabled. Verify /ibvs/save_jacobian before warm-up.'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(tracking_launch),
            launch_arguments={'config_path': config, 'camera_config': camera}.items()),
        Node(package='mpc_pkg', executable='ibvs_control_node', name='ibvs_control_node',
             output='screen', emulate_tty=True, parameters=[{'config_path': config}],
             respawn=False),
        Node(package='mpc_pkg', executable='display_target_reach_node',
             name='display_target_reach_node', output='screen', emulate_tty=True,
             parameters=[{'config_path': config}], respawn=False),
    ])
