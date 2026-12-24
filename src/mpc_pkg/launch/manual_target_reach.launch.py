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
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = LaunchConfiguration('config_path')
    camera = LaunchConfiguration('camera_config')
    overwrite_calibration = LaunchConfiguration('overwrite_calibration')
    tracking_loss_grace_sec = LaunchConfiguration('tracking_loss_grace_sec')
    tracking_launch = str(Path('/workspace/src/mpc_pkg/launch/tracking.launch.py'))

    return LaunchDescription([
        DeclareLaunchArgument(
            'config_path',
            default_value='/workspace/src/mpc_pkg/config/ibvs.yaml',
        ),
        DeclareLaunchArgument(
            'camera_config',
            default_value='/workspace/src/cam_pkg/config/cam_publish_runtime.yaml',
        ),
        DeclareLaunchArgument(
            'overwrite_calibration',
            default_value='false',
            description='Skip loading existing Jacobian YAML so warmup can recalibrate and overwrite it.',
        ),
        DeclareLaunchArgument(
            'tracking_loss_grace_sec',
            default_value='-1.0',
            description='Override brief detection-loss grace window in seconds (<0 uses ibvs.yaml / 0.15s default).',
        ),
        LogInfo(msg='Manual IBVS starts disabled. Verify /ibvs/save_jacobian before warm-up.'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(tracking_launch),
            launch_arguments={'config_path': config, 'camera_config': camera}.items(),
        ),
        Node(
            package='mpc_pkg',
            executable='ibvs_control_node',
            name='ibvs_control_node',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'config_path': config,
                'overwrite_calibration': ParameterValue(overwrite_calibration, value_type=bool),
                'tracking_loss_grace_sec': ParameterValue(tracking_loss_grace_sec, value_type=float),
            }],
            respawn=False,
        ),
        Node(
            package='mpc_pkg',
            executable='display_target_reach_node',
            name='display_target_reach_node',
            output='screen',
            emulate_tty=True,
            parameters=[{'config_path': config}],
            respawn=False,
        ),
    ])