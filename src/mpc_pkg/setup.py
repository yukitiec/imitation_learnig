from glob import glob
"""ROS 2 package setup for the MPC-based safe controller including Image-based Visual Servo."""

from pathlib import Path

from setuptools import find_packages, setup


PACKAGE_NAME = "mpc_pkg"
PACKAGE_VERSION = "0.1.0"

PACKAGE_ROOT = Path(__file__).resolve().parent


def collect_config_files():
    """Collect all YAML configuration files."""

    config_dir = PACKAGE_ROOT / "config"

    if not config_dir.is_dir():
        return []

    return sorted(
        str(path.relative_to(PACKAGE_ROOT))
        for path in config_dir.glob("*.yaml")
        if path.is_file()
    )


setup(
    name=PACKAGE_NAME,
    version=PACKAGE_VERSION,

    packages=find_packages(
        exclude=[
            "test",
            "test.*",
            "tests",
            "tests.*",
        ]
    ),

    data_files=[
        ('share/mpc_pkg/launch', glob('launch/*.launch.py')),
        ('share/mpc_pkg/config', glob('config/*.yaml')),
        (
            "share/ament_index/resource_index/packages",
            [f"resource/{PACKAGE_NAME}"],
        ),
        (
            f"share/{PACKAGE_NAME}",
            ["package.xml"],
        ),
        (
            f"share/{PACKAGE_NAME}/config",
            collect_config_files(),
        ),
    ],

    install_requires=[
        "setuptools",
    ],

    zip_safe=False,

    maintainer="yuki",
    maintainer_email="kawawaki-yuki628@g.ecc.u-tokyo.ac.jp",

    description=(
        "Unified MPC Controller"
        "for UR5e robotic batting"
    ),

    license="Apache-2.0",

    tests_require=[
        "pytest",
    ],

    entry_points={
        "console_scripts": [
            'adaptive_target_node = mpc_pkg.adaptive_target_node:main',
            'ibvs_tracking_node = mpc_pkg.tracking_node:main',
            'ibvs_display_node = mpc_pkg.display_node:main',
            'ibvs_control_node = mpc_pkg.ibvs_control_node:main',
            'ibvs_hit_control_node = mpc_pkg.ibvs_hit_control_node:main',
            'display_target_reach_node = mpc_pkg.display_target_reach_node:main',
			"display_hit_node = mpc_pkg.display_hit_node:main",
			"ibvs_blend_control_node = mpc_pkg.ibvs_blend_control_node:main",
			"display_blend_node = mpc_pkg.display_blend_node:main",
            #"flow_runner = mpc_pkg.runner:main",
            #"flow_infer = mpc_pkg.inference_node:main",
        ],
    },
)