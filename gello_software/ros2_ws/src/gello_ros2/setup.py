from glob import glob
import os

from setuptools import find_packages
from setuptools import setup


package_name = "gello_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        (
            "share/" + package_name,
            ["package.xml"],
        ),
        (
            os.path.join("share", package_name, "launch"),
            glob("launch/*.launch.py"),
        ),
        (
            os.path.join("share", package_name, "config"),
            glob("config/*.yaml"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="yukitiec",
    maintainer_email="kawawaki-yuki628@g.ecc.u-tokyo.ac.jp",
    description="ROS 2 interface for the GELLO UR5e controller.",
    license="MIT",
    entry_points={
		"console_scripts": [
			# gello publisher
			(
				"gello_publisher = "
				"gello_ros2.gello_publisher_node:main"
			),
			# mujoco-based test.
			(
				"mujoco_robot_control = "
				"gello_ros2.mujoco_robot_control_node:main"
			),
		],
	},
)