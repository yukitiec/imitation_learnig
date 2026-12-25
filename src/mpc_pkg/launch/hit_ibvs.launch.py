#!/usr/bin/env python3
"""Stereo tracking + adaptive target + separate calibrated hit controller.

Does NOT start UR driver or enable speedJ. No motion on launch.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    config=LaunchConfiguration('config_path');camera=LaunchConfiguration('camera_config')
    return LaunchDescription([
        DeclareLaunchArgument('config_path',default_value='/workspace/src/mpc_pkg/config/ibvs.yaml'),
        DeclareLaunchArgument('camera_config',default_value='/workspace/src/cam_pkg/config/cam_publish_runtime.yaml'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource('/workspace/src/mpc_pkg/launch/tracking.launch.py'),
            launch_arguments={'config_path':config,'camera_config':camera}.items()),
        Node(package='mpc_pkg',executable='ibvs_hit_control_node',name='ibvs_hit_control_node',
             output='screen',parameters=[{'config_path':config,'overwrite_calibration':False}]),
    ])
