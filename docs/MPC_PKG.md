# MPC Package
- model predictive control based local controller
- MPC is implemented based on [CASADi](https://web.casadi.org/docs/)
	- Specifically, acados is fast for optimal control problem.
	- [This] (https://gitingest.com/proxima-technology/casadi_mpc_nyuumon/tree/master) is useful to understand how to implement CASADi-compatible files.
	- Pinocchio is also recommended, but I guess pinocchio is compatible with ROS1, so I will not use this.
		- This is why I use my custom UR5e driver.
	- CASADi requires us to implement in a symbolic style.
	- Proper formatting is necessary for objectives, variables, constraints formulation, as well as transition function.
- MPC is mainly formulated as tracking global path while complying with robot kinematic specifications and safe set.
- I will proceed with each process one-by-one, starting from Step 1 in **Procedure** section.
- Please first update three files:
	- `/home/yuki/imitation_ws/docker/Dockerfile.runtime`
	- `/home/yuki/imitation_ws/scripts/launch.py`
	- `/home/yuki/imitation_ws/scripts/container_entrypoint.sh`

## Problem Formulation
- Global path is obtained from imitation learning
- ACT (`act_pkg`, `touch_pkg`), Diffusion Policy (`diffusion_pkg`), Flow Matching (`flow_pkg`)
	- current action chunk will be the global path (=`n_action_steps`)
- safety : consider self-collision and collision avoidance from static obstacle
	- implemented in `mpc_pkg/mpc_pkg/safety/*`
	- check [here](UR5e_Runtime_Collision_Checker.md)
- local planner is implemented by the following two methods according to yaml file `mpc_pkg/config/mpc.yaml`:
	- (First start with this) : If `mode_controller : imitation `
		- simple joint angular velocity-based transition.
		- imitation learning output actions of joint angular velocity. so initial action would be based on action chunk from deep learning model.
	- (Last imlementation) : If `mode_controller : ibvs`
		- I will later implement [Image-Based Visual Servo](https://ieeexplore.ieee.org/document/4650615/) to match the racket Center of Mass (CoM) to the ball CoM.
		- In this case, I will add the image based distance from racket CoM to ball CoM for two cameras.

## Procedure to implement this in runtime docker
1. Update `~/imitation_ws/docker/Dockerfile.runtime`
	- include `mujoco` to run `mpc_pkg/mpc_pkg/safety/*`
	- include CASADi-related libraries to implement CASADi-based MPC controller.
	- Please carefully check the version compatibility with the current `Dockerfile.runtime`
2. Simple tracking performance implementation in MuJoco environment using `mpc_pkg/mpc_pkg/safety/model/ur5e_with_racket.model` and `mpc_pkg/mpc_pkg/safety/model/assets/*` for rendering.
	- referential trajectory is rectangle pose tracking from z=-0.1 to z=0.70 with x=(-0.2,0.2), y=(0.0,0.0.0). quaternion is 0.1 radian away from the inital pose.
	- record self-collision-based distance and distance from the wall.
		- safety measures are implemented as simple distance-based cost and hard minimum distance constraint.
	- joint transition.
	- MPC computation time.
	- robot EE pose tracking error.
	- render the simulation and make a video in .mp4 format.
3. Real-world transfer.
4. Add `mode_controller : ibvs`
	-  based on [this paper](https://ieeexplore.ieee.org/document/4650615)
	- object tracking and robot racket tracking
		- template matching / Background Subtraction (BGS) / Optical flow
	- online jacobian estimation from robot joint angular velocity to velocity in camera image pixel.
		- match the racket CoM ball CoM.
5. Integrate `mode_controller : ibvs` into MPC framework and real-world deployment
	- at this stage, global path is constant joint velocity from the output of ibvs controller.
	- main purpose is avoid self-collision and collision with external obstacles.
6. Add `mode_controller : imitation_ibvs`
	- global path is based on imitation learning model-based global path.
	- also need to consider the deviation in image pixel-based deviation from IBVS controller.
	- safety constraint.
7. Real-world deployment of `mode_controller : imitation_ibvs`



## Cost function
- **tracking error** : robot EE pose error (3D position + orientation)
	- 3D position error ($w_{\mathrm{pos}}$ : weight for position): $w_{\mathrm{pos}} \cdot \left|\bm{p}_{\mathrm{ref}}-\bm{p}_{\mathrm{mpc}}\right|^{2}$
	- orientation error ($w_{\mathrm{ori}}$ : weight for orientation): $w_{\mathrm{ori}} \cdot \left|2 \mathrm{arccos}\left(\left|\bm{q}_{\mathrm{ref}}\cdot\bm{q}_{\mathrm{mpc}}\right|\right)\right|^{2}$
- **action regularization** : action = joint angular velocity ($\bm{u} = \dot{q} \in \mathbb{R}^{6}$).
	- reduce the magnitude ($w_{u}$ : weight for velocity): $w_{u} \cdot \left|\bm{u}\right|^{2}$
	- reduce the magnitude ($w_{a}$ : weight for acceleration): $w_{a} \cdot \left|\bm{u}(k)-\bm{u}(k-1)\right|^{2}$
- **minimum distance-based cost function** : based on control barrier function or simple safe separation boundary.
	- minimum distance collision checker is implemented in `mpc_pkg/mpc_pkg/safety/*`
	- control barrier function in MPC can be based on [this paper](https://link.springer.com/article/10.1007/s10846-024-02202-3)
	- this can be constraint or included in cost function
		- if this is included in cost function.
		- CBF-based formulation as in [here](https://link.springer.com/article/10.1007/s10846-024-02202-3) 
		- or simply  ($w_{\mathrm{safety}}$ : weight for acceleration): $0 if left(\left(d_{\min}-\mathrm{d}_{\max}right) \leq 0 \right) w_{\mathrm{safety}} \cdot \frac{1.0}{\left|clip(d_{\min}-\mathrm{d}_{\max},0)\right|^{2}}$
			-  $\mathrm{d}_{\max}(=0.03 m)$ : threshold to turn on safe boundary.
			- Control barrier functio : check the section 4.2 and 5.2.2 of [this paper](https://link.springer.com/article/10.1007/s10846-024-02202-3)

## Constraint 
- **robot specifications**
	- joint angle limitations:
```yaml
predictive_horizon : 3 # 0.03 sec.
control_rate_hz: 100.0
maximum_joint : [6.28, 6.28, 6.28, 6.28, 6.28, 6.28]
maximum_joint_velocity: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
maximum_joint_acceleration: [4.71, 4.71, 4.71, 4.71, 4.71, 4.71]
```
- **safety constraint** :  if not included in cost function. $d_{\min}>0.01$ m.

## Variables
- **action**
	- robot joint velocity : $\dot{\bm{q}} \in \mathbb{R}^{6}$
- **state**
	- robot joint angle : $\bm{q} \in \mathbb{R}^{6}$
	- robot referential joint angle : $\bm{q}_{\mathrm{ref}} \in \mathbb{R}^{6}$
		- computed from referential joint angle velocity $\dot{\bm{q}}_{\mathrm{ref}} \in \mathbb{R}^{6}$
	- robot EE pose		: $\bm{p}_{\mathrm{EE}} \in \mathbb{R}^{3}$, $\bm{\mathrm{quat}}_{\mathrm{EE}} \in \mathbb{R}^{4}$
	- obstacle (wall; optional state if necessary) : $z=0.0, 1.3$ m.
	- robot jacobian : $J_{\mathrm{robot}} \in \mathbb{R}^{6 \times 6}$
- **function**
	- robot forward kinematics	: `cal_pose_all(self, joints: np.ndarray)` in `/mpc_pkg/mpc_pkg/robot/ur5e_fk.py`
	- robot jacobian 			: `cal_jacobian(self, joints: np.ndarray)` in `/mpc_pkg/mpc_pkg/robot/ur5e_fk.py`

## Reference

### `/home/yuki/imitation_ws/docker/Dockerfile.runtime`
```text
# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ARG ROS_DISTRO=humble
ARG UR_RTDE_REF=master
ARG XIMEA_SDK_URL=https://updates.ximea.com/public/ximea_linux_sp_beta.tgz
ARG LEROBOT_TAG=v0.4.3
ARG PYTORCH_VERSION=2.6.0
ARG TORCHVISION_VERSION=0.21.0
ARG TORCHAUDIO_VERSION=2.6.0
ARG TORCHCODEC_VERSION=0.2.1
ARG CMAKE_PY_VERSION=3.31.6
ARG OPENCV_PY_VERSION=4.11.0.86
ARG SETUPTOOLS_VERSION=79.0.1
ARG NUMPY_VERSION=1.26.4
ARG PACKAGING_VERSION=25.0
ARG PANDAS_VERSION=2.2.3
ARG DATASETS_VERSION=4.1.1
ARG PYARROW_VERSION=21.0.0

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=${ROS_DISTRO} \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    CMAKE_PREFIX_PATH=/usr/local \
    LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64:/usr/local/lib/x86_64-linux-gnu:/usr/lib \
    HF_HOME=/workspace/.cache/huggingface \
    TORCH_HOME=/workspace/.cache/torch \
    MPLCONFIGDIR=/workspace/.cache/matplotlib \
    PYTHONPATH=/workspace/src:/opt/lerobot/src \
    PATH=/workspace/install/flow_pkg/lib/flow_pkg:/workspace/install/lib/flow_pkg:${PATH}

WORKDIR /workspace
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Preserve the existing Ubuntu and ROS package set.
RUN apt-get update && apt-get install -y --no-install-recommends \
    apt-transport-https build-essential ca-certificates cmake curl ffmpeg git \
    git-lfs gnupg2 locales lsb-release nano pkg-config software-properties-common \
    udev unzip usbutils wget libcairo2-dev libboost-program-options-dev \
    libboost-system-dev libboost-thread-dev libeigen3-dev libgl1 libglib2.0-0 \
    libhidapi-dev libjpeg-dev libopencv-dev libpng-dev libsm6 libssl-dev \
    libtiff-dev libusb-1.0-0-dev libxext6 libxrender1 libavcodec-dev \
    libavdevice-dev libavfilter-dev libavformat-dev libavutil-dev \
    libswresample-dev libswscale-dev python3 python3-cairo python3-dev \
    python3-opencv python3-pip python3-setuptools python3-venv python3-yaml \
    && locale-gen en_US en_US.UTF-8 \
    && git lfs install --system \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo ${UBUNTU_CODENAME}) main" \
        > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions python3-rosdep \
    ros-${ROS_DISTRO}-ros-base \
    ros-${ROS_DISTRO}-ament-cmake \
    ros-${ROS_DISTRO}-ament-cmake-python \
    ros-${ROS_DISTRO}-camera-info-manager \
    ros-${ROS_DISTRO}-compressed-image-transport \
    ros-${ROS_DISTRO}-control-msgs \
    ros-${ROS_DISTRO}-cv-bridge \
    ros-${ROS_DISTRO}-geometry-msgs \
    ros-${ROS_DISTRO}-image-transport \
    ros-${ROS_DISTRO}-launch \
    ros-${ROS_DISTRO}-launch-ros \
    ros-${ROS_DISTRO}-message-filters \
    ros-${ROS_DISTRO}-rclcpp \
    ros-${ROS_DISTRO}-rclpy \
    ros-${ROS_DISTRO}-realsense2-camera \
    ros-${ROS_DISTRO}-realsense2-description \
    ros-${ROS_DISTRO}-robot-state-publisher \
    ros-${ROS_DISTRO}-ros2action \
    ros-${ROS_DISTRO}-ros2bag \
    ros-${ROS_DISTRO}-ros2cli \
    ros-${ROS_DISTRO}-ros2component \
    ros-${ROS_DISTRO}-ros2doctor \
    ros-${ROS_DISTRO}-ros2interface \
    ros-${ROS_DISTRO}-ros2launch \
    ros-${ROS_DISTRO}-ros2node \
    ros-${ROS_DISTRO}-ros2param \
    ros-${ROS_DISTRO}-ros2pkg \
    ros-${ROS_DISTRO}-ros2run \
    ros-${ROS_DISTRO}-ros2service \
    ros-${ROS_DISTRO}-ros2topic \
    ros-${ROS_DISTRO}-rosidl-default-generators \
    ros-${ROS_DISTRO}-rosidl-default-runtime \
    ros-${ROS_DISTRO}-sensor-msgs \
    ros-${ROS_DISTRO}-std-msgs \
    ros-${ROS_DISTRO}-std-srvs \
    ros-${ROS_DISTRO}-tf2 \
    ros-${ROS_DISTRO}-tf2-geometry-msgs \
    ros-${ROS_DISTRO}-tf2-ros \
    ros-${ROS_DISTRO}-trajectory-msgs \
    ros-${ROS_DISTRO}-xacro \
    && rm -rf /var/lib/apt/lists/* \
    && if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then rosdep init; fi \
    && rosdep update --rosdistro "${ROS_DISTRO}"

RUN set -eux; \
    set +u; source "/opt/ros/${ROS_DISTRO}/setup.bash"; set -u; \
    command -v ros2; \
    for verb in action bag component doctor interface launch node param pkg run service topic; do \
        ros2 "${verb}" --help >/dev/null; \
    done

# XIMEA SDK: retain the existing download and installation layout.
RUN set -eux; \
    mkdir -p /tmp/ximea /opt/XIMEA/include/m3api /opt/XIMEA/samples/_libs/xiAPIplusOpenCV; \
    wget --progress=dot:giga -O /tmp/ximea.tgz "${XIMEA_SDK_URL}"; \
    tar -xzf /tmp/ximea.tgz -C /tmp/ximea; \
    package_dir="$(find /tmp/ximea -maxdepth 3 -type d -name package -print -quit)"; \
    [[ -n "${package_dir}" ]] || package_dir=/tmp/ximea; \
    header="$(find "${package_dir}" -type f -name xiApi.h -print -quit)"; \
    library="$(find "${package_dir}" -type f -name 'libm3api.so.*' -print | sort -V | tail -n 1)"; \
    wrapper="$(find "${package_dir}" -type f -name xiApiPlusOcv.hpp -print -quit)"; \
    test -n "${header}"; test -n "${library}"; test -n "${wrapper}"; \
    cp -a "$(dirname "${header}")"/. /opt/XIMEA/include/m3api/; \
    ln -sfn /opt/XIMEA/include/m3api/xiApi.h /opt/XIMEA/include/xiApi.h; \
    install -m 0755 "${library}" "/usr/local/lib/$(basename "${library}")"; \
    ln -sfn "$(basename "${library}")" /usr/local/lib/libm3api.so; \
    ln -sfn /usr/local/lib/libm3api.so /usr/lib/libm3api.so; \
    cp -a "$(dirname "${wrapper}")"/. /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/; \
    ldconfig; \
    test -f /opt/XIMEA/include/m3api/xiApi.h; \
    test -f /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.cpp; \
    rm -rf /tmp/ximea /tmp/ximea.tgz

# ur_rtde: preserve original C++ build and library checks.
RUN set -eux; \
    git clone --recursive --branch "${UR_RTDE_REF}" --depth 1 \
        https://gitlab.com/sdurobotics/ur_rtde.git /tmp/ur_rtde; \
    cmake -S /tmp/ur_rtde -B /tmp/ur_rtde/build \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DPYTHON_BINDINGS=OFF -DEXAMPLES=OFF; \
    cmake --build /tmp/ur_rtde/build --parallel "$(nproc)"; \
    cmake --install /tmp/ur_rtde/build; \
    ldconfig; \
    test -f /usr/local/include/ur_rtde/rtde_control_interface.h; \
    test -f /usr/local/lib/librtde.so; \
    rm -rf /tmp/ur_rtde

# Pin the ROS-compatible NumPy 1.x ABI and CUDA 11.8 torch stack.
RUN python3 -m pip install --no-cache-dir --upgrade \
    "pip<25" "setuptools==${SETUPTOOLS_VERSION}" wheel \
    "numpy==${NUMPY_VERSION}" "packaging==${PACKAGING_VERSION}"
RUN python3 -m pip install --no-cache-dir \
    "torch==${PYTORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}" \
    --index-url https://download.pytorch.org/whl/cu118
RUN python3 -m pip install --no-cache-dir \
    "cmake==${CMAKE_PY_VERSION}" \
    "opencv-python-headless==${OPENCV_PY_VERSION}" \
    "torchcodec==${TORCHCODEC_VERSION}"

# Keep compatibility exclusions identical to the original runtime image.
COPY requirements.txt /tmp/requirements.in
RUN set -eux; \
    sed -E \
        -e '/^[[:space:]]*(#|$)/d' \
        -e '/^[[:space:]]*(cmake|numpy|setuptools|packaging|pandas|pyarrow|datasets|opencv-python|opencv-python-headless|rerun-sdk|torchcodec|cmeel-boost|pin|ur-rtde|zmq)([<>=!~ ].*)?$/Id' \
        /tmp/requirements.in > /tmp/requirements.runtime.txt; \
    python3 -m pip install --no-cache-dir -r /tmp/requirements.runtime.txt; \
    rm -f /tmp/requirements.in /tmp/requirements.runtime.txt

COPY external/lerobot /opt/lerobot
RUN touch /opt/lerobot/COLCON_IGNORE
RUN set -eux; \
    test -f /opt/lerobot/pyproject.toml; \
    test "$(git -C /opt/lerobot describe --tags --exact-match)" = "${LEROBOT_TAG}"; \
    cp /opt/lerobot/pyproject.toml /opt/lerobot/pyproject.toml.upstream; \
    sed -i -E '/^[[:space:]]*"rerun-sdk([^\"]*)",?[[:space:]]*$/d' /opt/lerobot/pyproject.toml; \
    ! grep -Eq '^[[:space:]]*"rerun-sdk' /opt/lerobot/pyproject.toml; \
    python3 -m pip install --no-cache-dir \
        "accelerate>=1.2,<2" "av>=15,<16" "datasets==${DATASETS_VERSION}" \
        "deepdiff>=7.0.1,<9" "diffusers>=0.27.2,<0.36" \
        "draccus==0.10.0" "einops>=0.8,<1" "gymnasium>=1.1.1,<2" \
        "huggingface-hub[cli,hf-transfer]>=0.34.2,<0.36" \
        "imageio>=2.34,<3" "jsonlines>=4,<5" \
        "pandas==${PANDAS_VERSION}" "pyarrow==${PYARROW_VERSION}" \
        "pynput>=1.7.7,<1.9" "pyserial>=3.5,<4" \
        "safetensors>=0.4,<1" "wandb>=0.24,<0.25"; \
    python3 -m pip install --no-cache-dir --no-build-isolation --editable /opt/lerobot; \
    python3 -m pip install --no-cache-dir --force-reinstall --no-deps \
        "numpy==${NUMPY_VERSION}" "packaging==${PACKAGING_VERSION}" \
        "pandas==${PANDAS_VERSION}" "pyarrow==${PYARROW_VERSION}" \
        "opencv-python-headless==${OPENCV_PY_VERSION}"; \
    python3 -m pip check

# Keep the original ABI and ROS checks; fail the build if they regress.
RUN set -eux; \
    set +u; source "/opt/ros/${ROS_DISTRO}/setup.bash"; set -u; \
    ros2 pkg prefix rosidl_default_generators; \
    ros2 pkg prefix rosidl_default_runtime; \
    for verb in action bag component doctor interface launch node param pkg run service topic; do \
        ros2 "${verb}" --help >/dev/null; \
    done; \
    python3 -m pip check; \
    python3 - <<'PY'
import cairo
import cmake
import cv2
import datasets
import numpy as np
import packaging
import pandas
import pyarrow
import rclpy
import setuptools
import torch
import torchcodec
from cv_bridge import CvBridge
from datasets import Dataset
from lerobot.policies.act.modeling_act import ACTPolicy
assert np.__version__ == '1.26.4', np.__version__
assert packaging.__version__ == '25.0', packaging.__version__
assert setuptools.__version__ == '79.0.1', setuptools.__version__
assert pandas.__version__ == '2.2.3', pandas.__version__
assert pyarrow.__version__ == '21.0.0', pyarrow.__version__
assert datasets.__version__ == '4.1.1', datasets.__version__
assert cv2.__version__ == '4.11.0', cv2.__version__
assert torch.__version__.startswith('2.6.0'), torch.__version__
assert torch.version.cuda == '11.8', torch.version.cuda
assert Dataset is not None and ACTPolicy is not None
bridge = CvBridge()
source = np.zeros((4, 4, 3), dtype=np.uint8)
message = bridge.cv2_to_imgmsg(source, encoding='bgr8')
restored = bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
assert np.array_equal(restored, source)
print('ROS, cv_bridge, ACT, CUDA and NumPy ABI checks: OK')
PY

# Shared entrypoint handles both runtime and training images.
COPY scripts/container_entrypoint.sh /usr/local/bin/imitation-entrypoint
RUN chmod 0755 /usr/local/bin/imitation-entrypoint \
    && mkdir -p /workspace/build /workspace/install /workspace/log \
       /workspace/datasets /workspace/outputs /workspace/.cache/entrypoint \
       /workspace/.cache/huggingface /workspace/.cache/torch \
       /workspace/.cache/matplotlib \
    && test -x /opt/ros/${ROS_DISTRO}/bin/ros2 \
    && test -d /opt/ros/${ROS_DISTRO}/share/rosidl_default_generators \
    && test -d /opt/ros/${ROS_DISTRO}/share/rosidl_default_runtime \
    && test -d /opt/ros/${ROS_DISTRO}/share/ros2run \
    && test -d /opt/ros/${ROS_DISTRO}/share/ros2topic \
    && test -d /opt/ros/${ROS_DISTRO}/share/ros2node \
    && test -d /opt/ros/${ROS_DISTRO}/share/ros2service \
    && test -d /opt/ros/${ROS_DISTRO}/share/ros2param \
    && test -f /usr/local/include/ur_rtde/rtde_control_interface.h \
    && test -L /usr/lib/libm3api.so \
    && test -f /opt/XIMEA/include/m3api/xiApi.h \
    && test -f /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.cpp

ENTRYPOINT ["/usr/local/bin/imitation-entrypoint"]
CMD ["bash"]

```

### `/home/yuki/imitation_ws/scripts/launch.py`
```python
#!/usr/bin/env python3
"""Launch training/runtime containers with an external Toshiba dataset bind mount."""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[1]
DATASETS_ROOT: Final = Path('/mnt/toshiba/yuki/imitation_ws/datasets')
TOSHIBA_MOUNT: Final = Path('/mnt/toshiba')
DEFAULT_IMAGES: Final = {
    'training': 'imitation-training:latest',
    'runtime': 'imitation-runtime:latest',
}
SECRET_ENVIRONMENT_VARIABLES: Final = ('HF_TOKEN', 'WANDB_API_KEY')
PYTHON_PACKAGES: Final = ('act_pkg', 'touch_pkg', 'diffusion_pkg', 'flow_pkg')


def require_command(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(f'Required command was not found in PATH: {command}')


def run_quiet(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(arguments, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, text=True, check=False)


def image_exists(image: str) -> bool:
    return run_quiet(['docker', 'image', 'inspect', image]).returncode == 0


def remove_existing_container(name: str, replace: bool) -> None:
    if run_quiet(['docker', 'container', 'inspect', name]).returncode != 0:
        return
    if not replace:
        raise RuntimeError(f"Container '{name}' already exists. Use --replace to remove it.")
    print(f'Removing existing container: {name}')
    subprocess.run(['docker', 'rm', '--force', name], check=True)


def gpu_is_available() -> bool:
    return run_quiet(['nvidia-smi']).returncode == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Launch an imitation-learning training or ROS runtime container.')
    parser.add_argument('mode', choices=tuple(DEFAULT_IMAGES))
    parser.add_argument('--image', help='Override the Docker image name.')
    parser.add_argument('--name', help='Override the container name.')
    parser.add_argument('--no-gpu', action='store_true')
    parser.add_argument('--keep', action='store_true')
    parser.add_argument('--replace', action=argparse.BooleanOptionalAction, default=True,
                        help='Replace an existing container with the same name (default: true).')
    parser.add_argument('--read-only-workspace', action='store_true')
    parser.add_argument('--gui', action=argparse.BooleanOptionalAction, default=None,
                        help='Forward host X11. Defaults to enabled for runtime when DISPLAY is set.')
    parser.add_argument('--privileged', action=argparse.BooleanOptionalAction, default=True,
                        help='Use privileged mode for runtime (default: true).')
    parser.add_argument('--install-workspace-python', action=argparse.BooleanOptionalAction,
                        default=True, help='In training mode, install act_pkg, touch_pkg, '
                        'diffusion_pkg and flow_pkg editable before the requested command.')
    parser.add_argument('--datasets-root', type=Path, default=DATASETS_ROOT,
                        help='Host datasets directory on Toshiba HDD.')
    arguments, command = parser.parse_known_args()
    if command[:1] == ['--']:
        command = command[1:]
    arguments.command = command
    return arguments


def forward_secret(command: list[str], variable: str) -> None:
    if os.environ.get(variable):
        command.extend(['--env', variable])


def enable_x11_for_root() -> bool:
    require_command('xhost')
    result = subprocess.run(['xhost', '+SI:localuser:root'], check=False, text=True)
    if result.returncode != 0:
        raise RuntimeError('xhost could not authorize container root for the X server')
    return True


def disable_x11_for_root() -> None:
    subprocess.run(['xhost', '-SI:localuser:root'], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=False)


def training_bootstrap(command: list[str]) -> list[str]:
    """Install workspace Python packages, then execute the user command.

    This is deliberately pip-only. The training image has no ROS/colcon and
    must never source /workspace/install/setup.bash.
    """
    package_paths = [f'/workspace/src/{name}' for name in PYTHON_PACKAGES]
    lines = ['set -Eeuo pipefail']
    for path in package_paths:
        lines.extend([
            f'if [[ -f {shlex.quote(path + "/pyproject.toml")} ]]; then',
            ' python3 -m pip install --disable-pip-version-check '
            '--root-user-action=ignore --no-cache-dir --no-deps '
            f'--editable {shlex.quote(path)}',
            'fi',
        ])
    lines.append('exec ' + shlex.join(command) if command else 'exec bash')
    return ['bash', '-lc', '\n'.join(lines)]


def validate_dataset_mount(path: Path) -> Path:
    """Fail closed when Toshiba is unmounted; never write data to the SSD fallback."""
    if not TOSHIBA_MOUNT.is_mount():
        raise RuntimeError(f'Toshiba HDD is not mounted at {TOSHIBA_MOUNT}')
    if not path.is_dir():
        raise FileNotFoundError(f'Datasets directory not found: {path}')
    resolved = path.expanduser().resolve(strict=True)
    mount = TOSHIBA_MOUNT.resolve(strict=True)
    if resolved == mount or mount not in resolved.parents:
        raise ValueError(f'Datasets must reside below the Toshiba mount: {resolved}')
    if resolved == ROOT.resolve() or ROOT.resolve() in resolved.parents:
        raise ValueError('Dataset mount must be external to the workspace')
    return resolved


def bind_mount(source: Path, target: str, readonly: bool = False) -> str:
    # Docker --mount fails if source does not exist, unlike -v.
    if ',' in str(source):
        raise ValueError('Docker bind mount source cannot contain a comma')
    return f'type=bind,source={source},target={target}' + (',readonly' if readonly else '')


def main() -> None:
    arguments = parse_args()
    require_command('docker')
    if not ROOT.is_dir():
        raise RuntimeError(f'Workspace was not found: {ROOT}')
    datasets_root = validate_dataset_mount(arguments.datasets_root)

    user = os.environ.get('USER') or str(os.getuid())
    image = arguments.image or os.environ.get(
        f'IMITATION_{arguments.mode.upper()}_IMAGE', DEFAULT_IMAGES[arguments.mode])
    name = arguments.name or f'imitation_{arguments.mode}_{user}'
    if not image_exists(image):
        raise RuntimeError(f"Docker image '{image}' does not exist. Build it first.")

    use_gpu = not arguments.no_gpu
    if use_gpu and not gpu_is_available():
        raise RuntimeError('nvidia-smi failed. Repair NVIDIA support or use --no-gpu.')

    gui_requested = arguments.gui
    if gui_requested is None:
        gui_requested = arguments.mode == 'runtime' and bool(os.environ.get('DISPLAY'))
    if gui_requested and not os.environ.get('DISPLAY'):
        raise RuntimeError('GUI forwarding was requested, but DISPLAY is not set')
    if gui_requested and not Path('/tmp/.X11-unix').is_dir():
        raise RuntimeError('GUI forwarding was requested, but /tmp/.X11-unix is unavailable')

    workspace_mode = 'ro' if arguments.read_only_workspace else 'rw'
    docker_command = ['docker', 'run']
    if not arguments.keep:
        docker_command.append('--rm')
    docker_command.extend([
        '--name', name,
        '--network=host',
        '--ipc=host',
        '--shm-size=16g',
        '--workdir=/workspace',
        '--env', 'IMITATION_WS_ROOT=/workspace',
        '--env', 'HF_HOME=/workspace/.cache/huggingface',
        '--env', 'TORCH_HOME=/workspace/.cache/torch',
        # Everything except datasets remains in the original host workspace.
        '--mount', bind_mount(ROOT, '/workspace', readonly=workspace_mode == 'ro'),
        # Nested mount shadows /workspace/datasets with the Toshiba HDD.
        '--mount', bind_mount(datasets_root, '/workspace/datasets',
                              readonly=workspace_mode == 'ro'),
    ])
    for variable in SECRET_ENVIRONMENT_VARIABLES:
        forward_secret(docker_command, variable)
    if use_gpu:
        docker_command.extend(['--gpus', 'all'])
    if arguments.mode == 'runtime':
        if arguments.privileged:
            docker_command.append('--privileged')
        docker_command.extend(['--volume', '/dev/bus/usb:/dev/bus/usb:rw'])

    x11_authorized = False
    try:
        if gui_requested:
            x11_authorized = enable_x11_for_root()
            docker_command.extend([
                '--env', f"DISPLAY={os.environ['DISPLAY']}",
                '--env', 'QT_X11_NO_MITSHM=1',
                '--volume', '/tmp/.X11-unix:/tmp/.X11-unix:rw',
            ])
        docker_command.append('--interactive')
        if sys.stdin.isatty() and sys.stdout.isatty():
            docker_command.append('--tty')

        container_command = arguments.command or ['bash']
        # container_entrypoint.sh already run "pip install -e."
        #if arguments.mode == "training" and arguments.install_workspace_python:
        # container_command = training_bootstrap(container_command)
        docker_command.extend([image, *container_command])
        print(f'Workspace: {ROOT}')
        print(f'Datasets: {datasets_root} -> /workspace/datasets')
        print(f'Mode: {arguments.mode}')
        print(f'Image: {image}')
        print(f'Container: {name}')
        print(f'GPU: {"enabled" if use_gpu else "disabled"}')
        print(f'X11 GUI: {"enabled" if gui_requested else "disabled"}')
        print('Workspace Python: ' + ('entrypoint editable install' if
              arguments.install_workspace_python else 'entrypoint/default'))
        # Only replace an existing container once all mount and GPU checks pass.
        remove_existing_container(name, arguments.replace)
        subprocess.run(docker_command, check=True)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
    finally:
        if x11_authorized:
            disable_x11_for_root()


if __name__ == '__main__':
    main()
```

### `/home/yuki/imitation_ws/scripts/container_entrypoint.sh`
```sh
#!/usr/bin/env bash
set -Eeuo pipefail

WORKSPACE_ROOT="${IMITATION_WS_ROOT:-/workspace}"
ROS_DISTRO="${ROS_DISTRO:-humble}"
LEROBOT_ROOT="${LEROBOT_ROOT:-${WORKSPACE_ROOT}/external/lerobot}"
CACHE_DIR="${WORKSPACE_ROOT}/.cache/entrypoint"
INSTALL_WORKSPACE_PYTHON="${INSTALL_WORKSPACE_PYTHON:-1}"
REQUIRE_ALL_WORKSPACE_PACKAGES="${REQUIRE_ALL_WORKSPACE_PACKAGES:-0}"

log() { printf '[imitation-entrypoint] %s\n' "$*"; }
warn() { printf '[imitation-entrypoint] WARNING: %s\n' "$*" >&2; }
die() { printf '[imitation-entrypoint] ERROR: %s\n' "$*" >&2; exit 1; }

prepend_path() {
    local key="$1" value="$2" current="${!1:-}"
    case ":${current}:" in *":${value}:"*) return 0 ;; esac
    printf -v "$key" '%s%s%s' "$value" "${current:+:}" "$current"
    export "$key"
}

source_setup() {
    local file="$1" status=0
    [[ -f "$file" ]] || return 0
    log "Sourcing $file"
    set +u
    # shellcheck disable=SC1090
    source "$file" || status=$?
    set -u
    (( status == 0 )) || die "Failed to source $file (status $status)"
}

configure_environment() {
    prepend_path PATH "${WORKSPACE_ROOT}/install/lib/flow_pkg"
    prepend_path PATH "${WORKSPACE_ROOT}/install/flow_pkg/lib/flow_pkg"
    prepend_path PYTHONPATH "${WORKSPACE_ROOT}/src"
    prepend_path PYTHONPATH "${LEROBOT_ROOT}/src"
    prepend_path CMAKE_PREFIX_PATH /usr/local
    for lib in /usr/local/lib /usr/local/lib64 /usr/local/lib/x86_64-linux-gnu /usr/lib; do
        prepend_path LD_LIBRARY_PATH "$lib"
    done
    export HF_HOME="${HF_HOME:-${WORKSPACE_ROOT}/.cache/huggingface}"
    export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ROOT}/.cache/torch}"
    export MPLCONFIGDIR="${MPLCONFIGDIR:-${WORKSPACE_ROOT}/.cache/matplotlib}"
    mkdir -p "$CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$MPLCONFIGDIR" \
        "${WORKSPACE_ROOT}/datasets" "${WORKSPACE_ROOT}/outputs"
}

fingerprint() {
    local root="$1" file
    local -a files=()
    while IFS= read -r -d '' file; do files+=("$file"); done < <(
        find "$root" -maxdepth 2 -type f \
            \( -name pyproject.toml -o -name setup.py -o -name setup.cfg \) \
            -print0 | sort -z
    )
    (( ${#files[@]} )) || die "No package metadata in $root"
    sha256sum "${files[@]}" | sha256sum | awk '{print $1}'
}

check_distribution() {
    local distribution="$1" command="$2" module="$3"
    DIST_NAME="$distribution" CMD_NAME="$command" MOD_NAME="$module" python3 - <<'PY'
import importlib.util
import os
from importlib.metadata import PackageNotFoundError, distribution
try:
    dist = distribution(os.environ['DIST_NAME'])
except PackageNotFoundError:
    raise SystemExit(1)
command = os.environ['CMD_NAME']
if command and not any(e.group == 'console_scripts' and e.name == command for e in dist.entry_points):
    raise SystemExit(1)
module = os.environ['MOD_NAME']
if module and importlib.util.find_spec(module) is None:
    raise SystemExit(1)
PY
}

install_editable_if_needed() {
    local root="$1" name="$2" command="$3" module="$4" distribution="$5"
    [[ -d "$root" ]] || return 0
    if [[ ! -f "$root/setup.py" && ! -f "$root/pyproject.toml" ]]; then
        warn "Skipping $name: no Python packaging metadata in $root"
        return 0
    fi
    local current stamp previous
    current="$(fingerprint "$root")"
    stamp="${CACHE_DIR}/${name}.sha256"
    previous="$(cat "$stamp" 2>/dev/null || true)"
    if [[ "$current" == "$previous" ]] \
        && check_distribution "$distribution" "$command" "$module" \
        && { [[ -z "$command" ]] || command -v "$command" >/dev/null 2>&1; }; then
        log "$name installation is current"
        return 0
    fi
    log "Installing editable $name (--no-deps): $root"
    # No dependency resolution: protects the pinned CUDA/ROS Python stack.
    python3 -m pip install --no-cache-dir --no-deps --no-build-isolation --editable "$root"
    check_distribution "$distribution" "$command" "$module" \
        || die "$name entry point/module verification failed"
    if [[ -n "$command" ]]; then
        command -v "$command" >/dev/null 2>&1 \
            || die "Executable $command not found after installing $name"
    fi
    printf '%s\n' "$current" > "$stamp"
}

install_workspace_packages() {
    # Image already installs /opt/lerobot; avoid reinstalling the checkout on every start.
    if ! python3 -c 'import lerobot' >/dev/null 2>&1 && [[ -d "$LEROBOT_ROOT" ]]; then
        install_editable_if_needed "$LEROBOT_ROOT" lerobot '' lerobot lerobot
    fi
    local name command
    for name in act_pkg touch_pkg diffusion_pkg flow_pkg; do
        case "$name" in
            act_pkg) command=act_runner ;;
            touch_pkg) command=touch_runner ;;
            diffusion_pkg) command=diffusion_runner ;;
            flow_pkg) command=flow_runner ;;
        esac
        install_editable_if_needed "${WORKSPACE_ROOT}/src/${name}" \
            "$name" "$command" "$name" "$name"
    done
}

verify_environment() {
    WORKSPACE_ROOT="$WORKSPACE_ROOT" REQUIRE_ALL_WORKSPACE_PACKAGES="$REQUIRE_ALL_WORKSPACE_PACKAGES" python3 - <<'PY'
import importlib.util
import os
from pathlib import Path
import setuptools
import torch
root = Path(os.environ['WORKSPACE_ROOT']) / 'src'
required = ['torch', 'lerobot']
for name in ('act_pkg', 'touch_pkg', 'diffusion_pkg', 'flow_pkg'):
    if (root / name).is_dir() or os.environ['REQUIRE_ALL_WORKSPACE_PACKAGES'] == '1':
        required.append(name)
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f'Missing Python modules: {missing}')
version = tuple(int(x) for x in setuptools.__version__.split('.')[:2])
if not (71, 0) <= version < (80, 0):
    raise SystemExit(f'Unexpected setuptools version: {setuptools.__version__}')
print(f'[imitation-entrypoint] PyTorch: {torch.__version__}; setuptools: {setuptools.__version__}')
PY
    if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
        python3 -c 'import rclpy; from cv_bridge import CvBridge; import cairo' \
            || die 'ROS Python imports failed'
    fi
}

main() {
    configure_environment
    if [[ -d "${WORKSPACE_ROOT}/external/lerobot" ]]; then
        touch "${WORKSPACE_ROOT}/external/lerobot/COLCON_IGNORE"
    fi
    if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
        source_setup "/opt/ros/${ROS_DISTRO}/setup.bash"
        source_setup "${WORKSPACE_ROOT}/install/setup.bash"
    fi
    if [[ "$INSTALL_WORKSPACE_PYTHON" == 1 ]]; then
        install_workspace_packages
    else
        log 'Skipping workspace editable installs (INSTALL_WORKSPACE_PYTHON=0)'
    fi
    verify_environment
    (( $# )) || set -- bash
    cd "$WORKSPACE_ROOT"
    log "Starting: $*"
    exec "$@"
}
main "$@"
```

### Docerfile for `mpc_pkg/mpc_pkg/safety/*` and MuJoCo
```text
FROM python:3.11-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MUJOCO_GL=osmesa
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libosmesa6 libegl1 libglfw3 libglew2.2 git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir 'mujoco>=3.2,<4' 'numpy>=1.26,<3' 'scipy>=1.11,<2' \
    'PyYAML>=6,<7' 'matplotlib>=3.8,<4' 'Pillow>=10,<12'
WORKDIR /gello
ENV PYTHONPATH=/gello
CMD ["python", "-m", "offline_safety", "--config", "/gello/offline_safety/config/offline_safety.yaml"]
```

### `mpc_pkg/mpc_pkg/robot/ur5e_fk.py`
```python
# -*- coding: utf-8 -*-
"""
UR5e
Python rewrite of URCustom forward kinematics and Jacobian.
This is written to preserve the logic and semantics of the provided C++ code
as closely as possible for use inside a ROS2 Python simulator node.
"""

import math
import numpy as np


def rotation_matrix_to_rotation_vector(R: np.ndarray) -> np.ndarray:
    """
    Convert a rotation matrix to a rotation vector using axis-angle.
    """
    trace_val = np.trace(R)
    cos_theta = (trace_val - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = math.acos(cos_theta)

    if theta < 1.0e-12:
        return np.zeros(3, dtype=float)

    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1.0e-12:
        # Fallback for near-pi cases.
        axis = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        if np.linalg.norm(axis) < 1.0e-12:
            return np.zeros(3, dtype=float)
        axis = axis / (np.linalg.norm(axis) + 1.0e-12)
        return axis * theta

    axis = np.array([
        (R[2, 1] - R[1, 2]) / (2.0 * sin_theta),
        (R[0, 2] - R[2, 0]) / (2.0 * sin_theta),
        (R[1, 0] - R[0, 1]) / (2.0 * sin_theta),
    ], dtype=float)

    return axis * theta


def rotvec_to_quaternion_wxyz(rotvec: np.ndarray) -> np.ndarray:
    """
    Convert rotation vector to quaternion in w,x,y,z order.
    """
    angle = np.linalg.norm(rotvec)
    if angle < 1.0e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    axis = rotvec / angle
    half = angle / 2.0
    s = math.sin(half)
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=float)


class URCustom:
    """
    Python equivalent of the provided C++ URCustom class.
    The pose outputs use the same 6D representation:
        [x, y, z, rx, ry, rz]
    where [rx, ry, rz] is the rotation vector.
    """

    def __init__(self, trans=None, rot=None):
        self.pi = math.pi

        # World-to-base transform copied from the C++ code.
        self._T_world_to_base = np.array([
            [9.99994375e-01, 3.25034125e-03, -1.40389050e-04, -2.63213750e-06],
            [-3.24975125e-03, 9.99986875e-01, 3.89701625e-03, -2.52396375e-03],
            [1.52909712e-04, -3.89673125e-03, 9.99992250e-01, 8.73835250e-04],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

        # DH parameters from the C++ code.
		#UR5e.
        self.alpha1 = self.pi / 2.0
        self.alpha2 = 0.0
        self.alpha3 = 0.0
        self.alpha4 = self.pi / 2.0
        self.alpha5 = -self.pi / 2.0
        self.alpha6 = 0.0

        self.a1 = 0.0
        self.a2 = -0.4250
        self.a3 = -0.3922
        self.a4 = 0.0
        self.a5 = 0.0
        self.a6 = 0.0

        self.d1 = 0.1625
        self.d2 = 0.0
        self.d3 = 0.0
        self.d4 = 0.1333
        self.d5 = 0.0997
        self.d6 = 0.0996

        # Jacobian damping settings copied from C++.
        self._det_compensate = 2.0e-2
        self._det_min = 1.8e-2
        self._K_det = 0.1

        # Transform caches.
        self.T01 = np.eye(4)
        self.T12 = np.eye(4)
        self.T23 = np.eye(4)
        self.T34 = np.eye(4)
        self.T45 = np.eye(4)
        self.T56 = np.eye(4)

        self.T02 = np.eye(4)
        self.T03 = np.eye(4)
        self.T04 = np.eye(4)
        self.T05 = np.eye(4)
        self.T06 = np.eye(4)

        self.JA = np.zeros((3, 6), dtype=float)

        self.pose1 = np.zeros(6, dtype=float)
        self.pose2 = np.zeros(6, dtype=float)
        self.pose3 = np.zeros(6, dtype=float)
        self.pose4 = np.zeros(6, dtype=float)
        self.pose5 = np.zeros(6, dtype=float)
        self.pose6 = np.zeros(6, dtype=float)

        self.J = np.zeros((6, 6), dtype=float)

    def mat01(self, theta1: float):
        c1 = math.cos(theta1)
        s1 = math.sin(theta1)

        T = np.array([
            [c1, 0.0, s1, 0.0],
            [s1, 0.0, -c1, 0.0],
            [0.0, 1.0, 0.0, self.d1],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

        self.T01 = self._T_world_to_base @ T

    def mat12(self, theta2: float):
        c2 = math.cos(theta2)
        s2 = math.sin(theta2)

        self.T12 = np.array([
            [c2, -s2, 0.0, self.a2 * c2],
            [s2, c2, 0.0, self.a2 * s2],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat23(self, theta3: float):
        c3 = math.cos(theta3)
        s3 = math.sin(theta3)

        self.T23 = np.array([
            [c3, -s3, 0.0, self.a3 * c3],
            [s3, c3, 0.0, self.a3 * s3],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat34(self, theta4: float):
        c4 = math.cos(theta4)
        s4 = math.sin(theta4)

        self.T34 = np.array([
            [c4, 0.0, s4, 0.0],
            [s4, 0.0, -c4, 0.0],
            [0.0, 1.0, 0.0, self.d4],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat45(self, theta5: float):
        c5 = math.cos(theta5)
        s5 = math.sin(theta5)

        self.T45 = np.array([
            [c5, 0.0, -s5, 0.0],
            [s5, 0.0, c5, 0.0],
            [0.0, -1.0, 0.0, self.d5],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat56(self, theta6: float):
        c6 = math.cos(theta6)
        s6 = math.sin(theta6)

        self.T56 = np.array([
            [c6, -s6, 0.0, 0.0],
            [s6, c6, 0.0, 0.0],
            [0.0, 0.0, 1.0, self.d6],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def mat(self, joints: np.ndarray):
        theta1, theta2, theta3, theta4, theta5, theta6 = joints.tolist()
        self.mat01(theta1)
        self.mat12(theta2)
        self.mat23(theta3)
        self.mat34(theta4)
        self.mat45(theta5)
        self.mat56(theta6)

    def _pose_from_T(self, T: np.ndarray) -> np.ndarray:
        R = T[:3, :3]
        rotvec = rotation_matrix_to_rotation_vector(R)
        pose = np.zeros(6, dtype=float)
        pose[:3] = T[:3, 3]
        pose[3:] = rotvec
        return pose

    def cal_pose1(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.pose1 = self._pose_from_T(self.T01)

    def cal_pose2(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T02 = self.T01 @ self.T12
        self.pose2 = self._pose_from_T(self.T02)

    def cal_pose3(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T03 = self.T01 @ self.T12 @ self.T23
        self.pose3 = self._pose_from_T(self.T03)

    def cal_pose4(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T04 = self.T01 @ self.T12 @ self.T23 @ self.T34
        self.pose4 = self._pose_from_T(self.T04)

    def cal_pose5(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T05 = self.T01 @ self.T12 @ self.T23 @ self.T34 @ self.T45
        self.pose5 = self._pose_from_T(self.T05)

    def cal_pose6(self, joints: np.ndarray, bool_mat: bool = True):
        if bool_mat:
            self.mat(joints)
        self.T06 = self.T01 @ self.T12 @ self.T23 @ self.T34 @ self.T45 @ self.T56
        self.pose6 = self._pose_from_T(self.T06)

    def cal_pose_all(self, joints: np.ndarray):
        self.mat(joints)
        self.cal_pose1(joints, False)
        self.cal_pose2(joints, False)
        self.cal_pose3(joints, False)
        self.cal_pose4(joints, False)
        self.cal_pose5(joints, False)
        self.cal_pose6(joints, False)

    def selectT(self, idx: int) -> np.ndarray:
        if idx <= 0:
            return self._T_world_to_base
        if idx == 1:
            return self.T01
        if idx == 2:
            return self.T02
        if idx == 3:
            return self.T03
        if idx == 4:
            return self.T04
        if idx == 5:
            return self.T05
        if idx == 6:
            return self.T06
        return np.eye(4)

    def cal_jacobian_column(self, col: int) -> np.ndarray:
        if col < 1 or col > 6:
            raise ValueError("col must be in [1,6]")

        T_i_1 = self.selectT(col - 1)
        o_i_1 = T_i_1[:3, 3]
        o_eef = self.T06[:3, 3]
        r = o_eef - o_i_1
        z = self.JA[:, col - 1]
        Jv = np.cross(z, r)

        J_col = np.zeros(6, dtype=float)
        J_col[:3] = Jv
        J_col[3:] = z
        return J_col

    def cal_jacobian(self, joints: np.ndarray):
        self.cal_pose_all(joints)

        for i in range(6):
            T = self.selectT(i)
            self.JA[:, i] = T[:3, 2]

        self.J = np.zeros((6, 6), dtype=float)
        for j in range(6):
            self.J[:, j] = self.cal_jacobian_column(j + 1)

    def make_partial_jacobian(self, joints: np.ndarray, i0: int, ie: int) -> np.ndarray:
        self.cal_pose_all(joints)

        T_list_in_i0 = []
        T_i0 = self.selectT(i0)
        T_i0_inv = np.linalg.inv(T_i0)

        for i in range(i0, ie + 1):
            T_list_in_i0.append(T_i0_inv @ self.selectT(i))

        J_return = np.zeros((6, ie - i0), dtype=float)
        index_ee = ie - i0

        for i in range(1, len(T_list_in_i0)):
            T_i_1 = T_list_in_i0[i - 1]
            T_ee = T_list_in_i0[index_ee]

            o_i_1 = T_i_1[:3, 3]
            o_eef = T_ee[:3, 3]
            r = o_eef - o_i_1
            z = T_i_1[:3, 2]

            Jv = np.cross(z, r)
            J_col = np.zeros(6, dtype=float)
            J_col[:3] = Jv
            J_col[3:] = z
            J_return[:, i - 1] = J_col

        return J_return

    def determinant(self, j: np.ndarray) -> float:
        jtj = j.T @ j
        det = math.sqrt(max(np.linalg.det(jtj), 0.0))
        return det

    def compute_velocity(self, joints_robot: np.ndarray, qdot: np.ndarray) -> np.ndarray:
        J = self.make_partial_jacobian(joints_robot, 0, 6)
        return J @ qdot

    def funcC(self, c: float, n_joint: int) -> float:
        factor = float(n_joint) / 6.0
        threshold_max = self._det_compensate ** factor
        threshold_min = self._det_min ** factor

        if threshold_min <= c <= threshold_max:
            return self._K_det * math.cos((self.pi / 2.0) * ((c - threshold_min) / (threshold_max - threshold_min)))
        if c < threshold_min:
            return self._K_det
        return 0.0

    def inv_jacobian(self, J: np.ndarray) -> np.ndarray:
        rows = J.shape[0]
        n_joint = J.shape[1]

        JT = J.T
        JtJ = JT @ J

        det_val = np.linalg.det(JtJ)
        det_val = max(det_val, 0.0)
        c = math.sqrt(det_val)

        lambda_base = self.funcC(c, n_joint)
        det_compensate = self._det_compensate ** (n_joint / 6.0)

        if c > det_compensate:
            return np.linalg.pinv(J)

        lam = lambda_base
        A = JtJ + lam * np.eye(n_joint)
        A_inv = np.linalg.pinv(A)
        return A_inv @ JT

    def compute_pose7(self, joints: np.ndarray) -> np.ndarray:
        """
        Return [x, y, z, qw, qx, qy, qz] from pose6.
        """
        self.cal_pose_all(joints)
        pose6 = self.pose6.copy()
        q = rotvec_to_quaternion_wxyz(pose6[3:])
        pose7 = np.zeros(7, dtype=float)
        pose7[:3] = pose6[:3]
        pose7[3:] = q
        return pose7
```