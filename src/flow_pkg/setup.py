"""ROS 2 package setup for the FlowPolicy training and inference pipeline."""

from pathlib import Path

from setuptools import find_packages, setup


PACKAGE_NAME = "flow_pkg"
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
        "Unified Conditional Flow Matching pipeline "
        "for UR5e robotic batting"
    ),

    license="Apache-2.0",

    tests_require=[
        "pytest",
    ],

    entry_points={
        "console_scripts": [
            "flow_runner = flow_pkg.runner:main",
            "flow_infer = flow_pkg.inference_node:main",
        ],
    },
)