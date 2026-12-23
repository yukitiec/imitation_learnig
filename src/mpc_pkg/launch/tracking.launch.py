"""Launch existing camera publisher plus two Python nodes as processes."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    config=LaunchConfiguration('config_path')
    return LaunchDescription([
        DeclareLaunchArgument('config_path',default_value='/workspace/src/mpc_pkg/config/ibvs.yaml'),
        Node(package='cam_pkg',executable='cam_publish_node',name='cam_publish_node',output='screen'),
        Node(package='mpc_pkg',executable='ibvs_tracking_node',name='ibvs_tracking_node',output='screen',parameters=[{'config_path':config}]),
        Node(package='mpc_pkg',executable='ibvs_display_node',name='ibvs_display_node',output='screen',parameters=[{'config_path':config}]),
    ])
