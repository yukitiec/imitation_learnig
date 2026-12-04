import os, yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def setup(context):
    cfg = LaunchConfiguration("config").perform(context)
    with open(cfg, "r") as f:
        mode = yaml.safe_load(f)["cam_publish_node"]["ros__parameters"]["camera_mode"]
    actions=[]
    if mode == "realsense":
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory("realsense2_camera"),"launch","rs_launch.py")
                ),
                launch_arguments={"enable_color":"true","enable_depth":"true",
                "rgb_camera.color_profile":"640x480x60","depth_module.depth_profile":"640x480x60"}.items()
            )
        )
    actions += [
        #image capturing
        Node(package="cam_pkg",executable="cam_publish_node",parameters=[cfg],output="screen"),
          #data logging
        Node(package="cam_pkg",executable="data_logger_node",parameters=[cfg],output="screen"),
          #dashboard
        Node(package="cam_pkg",executable="display_node",parameters=[cfg],output="screen")]
    
    return actions

def generate_launch_description():
    default=os.path.join(get_package_share_directory("cam_pkg"),"config","data_collection.yaml")
    
    return LaunchDescription(
                [
                    DeclareLaunchArgument("config",default_value=default),
                    OpaqueFunction(function=setup)
                ]
            )
