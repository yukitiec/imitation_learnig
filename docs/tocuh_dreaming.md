# Summary of Humanoid Transformer with Touch Dreaming
- [reference](https://github.com/chrisyrniu/humanoid-touch-dream)
- implementation is cloned to `~/imitation_ws/external/humanoid-touch-dream/`

We are in **Phase 4** including Step 7 & 8 for touch dreaming which include force/torque information. Please implement necessary files, and if `Dockerfile.training` and `Dockerfile.runtime` are required to update, please update while maintaining its library dependencies.
- Overall, `touch_pkg` should succeed to `act_pkg` for its design, and some function should be transferred from `act_pkg`.
- Please show me the step-by-step procedure for implementing `touch_pkg` from building workspace to training and deployment.
- I guess original paper used tactile information, but I did not use it, so small modification may be necessary to align with my project.


## Specifications of my holistic projects
# Overall
- Hugging Face LeRobot currently provides standardized robot datasets, ACT, training infrastructure, and Hub integration.

## Design Decisions
- Two docker images
### imitation-training
- What is included
	- CUDA 11.8 development base;
	- PyTorch with CUDA 11.8 wheels;
	- LeRobot with dataset/training extras;
	- requirements_train.txt;
	- FFmpeg;
	- Git LFS;
	- TensorBoard and other packages from your training requirements.

- It intentionally excludes:
	- ROS 2;
	- XIMEA SDK;
	- RealSense ROS;
	- ur_rtde;
	- DynamixelSDK;
	- MuJoCo;
	- X11 forwarding.

### imitation-runtime
- What is included
	- ROS 2 Humble;
	- PyTorch CUDA 11.8;
	- LeRobot;
	- XIMEA SDK;
	- RealSense ROS wrapper;
	- OpenCV and cv_bridge;
	- ur_rtde;
	- requirements.txt;
	- ROS build tools.

- It intentionally excludes:
	- DynamixelSDK;
	- GELLO hardware dependencies;
	- MuJoCo;
	- X11 forwarding.

### PyTorch and CUDA selection
```text
torch==2.6.0
torchvision==0.21.0
torchaudio==2.6.0
CUDA 11.8 wheels
```


# Workspace Architecture
```
~/imitation_ws/
├── src/
│   ├── ur_pkg/
│   ├── cam_pkg/
│   │
│   ├── act_pkg/
│   │   ├── act_pkg/
│   │   │   ├── __init__.py
│   │   │   ├── common.py
│   │   │   ├── splits.py
│   │   │   ├── runner.py
│   │   │   ├── dataset_converter.py
│   │   │   ├── train_act.py
│   │   │   ├── evaluate_act.py
│   │   │   ├── inference_node.py
│   │   │   ├── filter_node.py
│   │   │   ├── observation_buffer.py
│   │   │   └── policy_adapter.py
│   │   ├── config/
│   │   │   ├── dataset.yaml
│   │   │   ├── train_act.yaml
│   │   │   └── evaluate_act.yaml
│   │   │   └── deploy_act.yaml
│   │   ├── resource/
│   │   │   └── act_pkg
│   │   ├── package.xml
│   │   ├── setup.cfg
│   │   └── setup.py
│   │   └── pyproject.toml
│   │
│   ├── touch_pkg/ # This is where we are now for Phase 4 (Step 7 & 8)
│   │   └── implement only after ACT works
│   │
│   ├── diffusion_pkg/ # Diffusion Policy & Flow Matching
│   │   └── implement only after touch_pkg works
│   │
│   └── safety_filter_pkg/
│       └── implement after diffusion_pkg works.
│
├── external/
│   ├── lerobot/ #already cloned and used for act_pkg
│   ├── humanoid-touch-dream/ # for touch dreaming
│   └── flow_matching/ #not implemened yet
│
├── datasets/
│   ├── raw/
│   │   └── episode_000001/
│   └── lerobot/
│
├── outputs/
│   ├── act/
│   ├── touch/
│   └── flow_matching/
│
├── docker/
│   ├── Dockerfile.runtime
│   └── Dockerfile.training
│
├── requirements-runtime.txt
├── requirements-training.txt
└── scripts/
```

# Implementation procedure
- I will start from **Phase 0** to **Phase 7** one by one.

**Phase 0**
- (DONE) Step 0 Docker image creation.
`Dockerfile` 
`.docker_ignore` 
`scripts/container_entrypoint.sh` 
`scripts/launch.py`
`requirements.txt` : done
`requirements_dev.txt` : Done
`requirements_train.txt` : Done
- [lerobot](https://huggingface.co/docs/lerobot/en/installation)
```bash
mkdir -p ~/imitation_ws/external

cd ~/imitation_ws/external

git clone \
  https://github.com/huggingface/lerobot.git

cd lerobot

git checkout <tested-commit>

# Install relevant extras
python3 -m pip install \
  --no-cache-dir \
  --editable \
  ".[dataset,training]"
```
- Regarding this, you are right but I want to add `runner.py` for each model, to make it easy to manage both offline trainingand online inference. What do you think? Please refactor the docker file according to the current custom. These three are necessary for online deployment, but the following three are unnecessary: DynamixelSDK, X11, and MuJoCo.
```text
The training image does not need:
XIMEA SDK;
RealSense ROS;
ur_rtde;
```

**Phase 1**
- Step 1  Freeze and validate raw demonstrations
	- Expected LeRobot Datasets
- Step 2  Convert raw episodes to LeRobotDataset
**Phase 2**
- Step 3  Train ACT
- image will be downsampled from 1024-by-1024 to 512-by-512.
	- or maybe adjusted to 
	- Common capture sizes: 640×480 is a standard baseline across RGB cameras for overhead and workspace views, while some setups use 360×640 across dual overhead and wrist/gripper feeds
- Step 4  Evaluate ACT offline
**Phase 3**
- Step 5  Deploy ACT in ROS 2 with the robot physically disabled
- Step 6  Deploy ACT at reduced velocity
**Phase 4**
- This is different from ACT, and newly proposed method, [whose publish repository is open-sourced](https://github.com/chrisyrniu/humanoid-touch-dream).
- Step 7  Add force/torque conditioning
- Step 8  Implement touch-dreaming auxiliary prediction
**Phase 5**
- Step 9  Implement flow-matching action generation
- Context
```text
left image
right image
q_robot
optional ee_pose
optional ft
```
- Target
```text
A ∈ R^(H×6)
```
- Sample
$$
A_0 \sim \mathcal{N}(0,I)
$$
- Interpolate
$$
A_t = (1-t)A_0 + tA_1
$$
- Target vector field
$$
u_t = A_1-A_0
$$
- Train
$$
L_{\mathrm{FM}} = \mathbb E \left[ \|v_\theta(A_t,t,c)-u_t\|^2 \right]
$$
- At inference
$$
\frac{dA_t}{dt} = v_\theta(A_t,t,c)
$$
- Integrate with
	- test with
		- ACT
		- Flow matching, 4 ODE steps
		- Flow matching, 8 ODE steps
		- Flow matching, 16 ODE steps
```text
Euler: 4, 8, 16 steps
midpoint: 4, 8 steps
```
- Evaluation
```text
held-out action error
multimodal coverage
inference latency
control smoothness
physical success rate
```
**Phase 6**
- Step 10 Add optical flow
- Do not overlay flow color directly onto RGB for the first experiment because that destroys some raw color information.
- Use separate inputs
```text
observation.images.left_rgb
observation.images.right_rgb
observation.flow.left
observation.flow.right
```
- Or concatenate : This may be preferrable.
```text
RGB: 3 channels
flow: 2 channels, dx and dy
total: 5 channels per camera
```
- Experimental order
```text
A: current RGB only
B: stacked current and previous RGB
C: RGB + optical flow
D: RGB + flow + force
```
**Phase 7**
- Step 11 Add CBF/CLF safety filtering

$$
\dot q_{\mathrm{safe}} = \arg\min_{\dot q} \frac{1}{2} \|\dot q-\dot q_{\mathrm{learned}}\|_W^2 + \rho\delta^2
$$
subject to
```text
joint velocity limits \\
joint acceleration limits \\
joint position barrier constraints \\
self-collision barrier constraints \\
bat-to-robot barrier constraints \\
workspace obstacle constraints \\
uncertainty-scaled constraints \\
CLF task-progress constraint with slack δ \\
```
- Workspace definition for CBF
- An offline feasible 3D end-effector workspace alone is insufficient for the bat:
	- the same end-effector position can correspond to different orientations;
	- the bat is an extended rigid body;
	- self-collision depends on the complete robot configuration;
	- environmental clearance depends on the swept volume.
- Use configuration-dependent signed-distance constraints:
$$
h_k(q)=d_k(q)-d_{\mathrm{safe}}
$$
- and velocity-level CBF constraints:
$$
\nabla h_k(q)^T\dot q + \alpha h_k(q) \ge 0
$$
- Model the bat as a capsule or a chain of capsules attached to the tool frame.
- For the first version:
```text
robot links: capsules
bat: capsule
ball machine / environment: boxes or capsules
```
- Collision library
```text
hpp-fcl
Pinocchio collision geometry
```

- CLF caution
	- candidate task coordinates
```text
bat sweet-spot position error \\
bat orientation error \\
impact-time error \\
swing-plane error
```

- Use slack on the CLF constraint. 
- Safety CBF constraints should remain hard where possible.

## `docker/Dockerfile.training`
```text
# syntax=docker/dockerfile:1
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ARG PYTORCH_VERSION=2.6.0
ARG TORCHVISION_VERSION=0.21.0
ARG TORCHAUDIO_VERSION=2.6.0
ARG SETUPTOOLS_VERSION=79.0.1

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/workspace/.cache/huggingface \
    TORCH_HOME=/workspace/.cache/torch \
    PYTHONPATH=/workspace/src:/workspace/external/lerobot/src

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl ffmpeg git git-lfs locales \
    libgl1 libglib2.0-0 libjpeg-dev libpng-dev libsm6 libxext6 \
    libxrender1 nano pkg-config python3 python3-dev python3-pip \
    python3-setuptools python3-venv python3-yaml unzip wget \
    && locale-gen en_US en_US.UTF-8 \
    && git lfs install --system \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade \
      "pip<25" "setuptools==${SETUPTOOLS_VERSION}" wheel


# =============================================================================
# PyTorch CUDA 11.8
# =============================================================================

RUN python3 -m pip install \
    --no-cache-dir \
    "torch==${PYTORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}" \
    --index-url \
    https://download.pytorch.org/whl/cu118


# =============================================================================
# Pinned LeRobot
# =============================================================================

COPY external/lerobot /opt/lerobot

RUN set -eux; \
    test -f /opt/lerobot/pyproject.toml; \
    test "$(git -C /opt/lerobot describe --tags --exact-match)" = "v0.4.3"; \
    python3 -m pip install \
      --no-cache-dir \
      --editable \
      /opt/lerobot


# =============================================================================
# Project-specific training dependencies
# =============================================================================

COPY requirements_train.txt \
    /tmp/requirements_train.txt

RUN python3 -m pip install \
      --no-cache-dir \
      --requirement \
      /tmp/requirements_train.txt; \
    python3 -m pip check; \
    rm -f \
      /tmp/requirements_train.txt


COPY scripts/container_entrypoint.sh /usr/local/bin/imitation-entrypoint
RUN chmod 0755 /usr/local/bin/imitation-entrypoint && \
    mkdir -p /workspace/datasets/raw /workspace/datasets/lerobot \
      /workspace/outputs/act /workspace/outputs/touch \
      /workspace/outputs/flow_matching /workspace/.cache

ENTRYPOINT ["/usr/local/bin/imitation-entrypoint"]
CMD ["bash"]

```

## `docker/Dockerfile.runtime`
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
    PYTHONPATH=/workspace/src:/opt/lerobot/src

WORKDIR /workspace
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# -----------------------------------------------------------------------------
# Ubuntu build/runtime dependencies
# -----------------------------------------------------------------------------
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
    apt-transport-https \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    ffmpeg \
    git \
    git-lfs \
    gnupg2 \
    locales \
    lsb-release \
    nano \
    pkg-config \
    software-properties-common \
    udev \
    unzip \
    usbutils \
    wget \
    libcairo2-dev \
    libboost-program-options-dev \
    libboost-system-dev \
    libboost-thread-dev \
    libeigen3-dev \
    libgl1 \
    libglib2.0-0 \
    libhidapi-dev \
    libjpeg-dev \
    libopencv-dev \
    libpng-dev \
    libsm6 \
    libssl-dev \
    libtiff-dev \
    libusb-1.0-0-dev \
    libxext6 \
    libxrender1 \
    libavcodec-dev \
    libavdevice-dev \
    libavfilter-dev \
    libavformat-dev \
    libavutil-dev \
    libswresample-dev \
    libswscale-dev \
    python3 \
    python3-cairo \
    python3-dev \
    python3-opencv \
    python3-pip \
    python3-setuptools \
    python3-venv \
    python3-yaml \
 && locale-gen en_US en_US.UTF-8 \
 && git lfs install --system \
 && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# ROS 2 Humble runtime, development support, and standard CLI extensions
# -----------------------------------------------------------------------------
RUN curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
      -o /usr/share/keyrings/ros-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo ${UBUNTU_CODENAME}) main" \
      > /etc/apt/sources.list.d/ros2.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions \
    python3-rosdep \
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

# Fail during image construction if a standard CLI extension is missing.
RUN set -eux; \
    set +u; source "/opt/ros/${ROS_DISTRO}/setup.bash"; set -u; \
    command -v ros2; \
    for verb in action bag component doctor interface launch node param pkg run service topic; do \
      ros2 "${verb}" --help >/dev/null; \
    done

# -----------------------------------------------------------------------------
# XIMEA userspace SDK
# -----------------------------------------------------------------------------
RUN set -eux; \
    mkdir -p \
      /tmp/ximea \
      /opt/XIMEA/include/m3api \
      /opt/XIMEA/samples/_libs/xiAPIplusOpenCV; \
    wget --progress=dot:giga -O /tmp/ximea.tgz "${XIMEA_SDK_URL}"; \
    tar -xzf /tmp/ximea.tgz -C /tmp/ximea; \
    package_dir="$(find /tmp/ximea -maxdepth 3 -type d -name package -print -quit)"; \
    [[ -n "${package_dir}" ]] || package_dir=/tmp/ximea; \
    header="$(find "${package_dir}" -type f -name xiApi.h -print -quit)"; \
    library="$(find "${package_dir}" -type f -name 'libm3api.so.*' -print | sort -V | tail -n 1)"; \
    wrapper="$(find "${package_dir}" -type f -name xiApiPlusOcv.hpp -print -quit)"; \
    test -n "${header}"; \
    test -n "${library}"; \
    test -n "${wrapper}"; \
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

# -----------------------------------------------------------------------------
# ur_rtde C++ library
# -----------------------------------------------------------------------------
RUN set -eux; \
    git clone --recursive --branch "${UR_RTDE_REF}" --depth 1 \
      https://gitlab.com/sdurobotics/ur_rtde.git /tmp/ur_rtde; \
    cmake -S /tmp/ur_rtde -B /tmp/ur_rtde/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DPYTHON_BINDINGS=OFF \
      -DEXAMPLES=OFF; \
    cmake --build /tmp/ur_rtde/build --parallel "$(nproc)"; \
    cmake --install /tmp/ur_rtde/build; \
    ldconfig; \
    test -f /usr/local/include/ur_rtde/rtde_control_interface.h; \
    test -f /usr/local/lib/librtde.so; \
    rm -rf /tmp/ur_rtde

# -----------------------------------------------------------------------------
# Python foundation and CUDA 11.8 PyTorch
# NumPy 1.26.4 is retained for the ROS Humble cv_bridge ABI.
# -----------------------------------------------------------------------------
RUN python3 -m pip install --no-cache-dir --upgrade \
    "pip<25" \
    "setuptools==${SETUPTOOLS_VERSION}" \
    wheel \
    "numpy==${NUMPY_VERSION}" \
    "packaging==${PACKAGING_VERSION}"

RUN python3 -m pip install --no-cache-dir \
    "torch==${PYTORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}" \
    --index-url https://download.pytorch.org/whl/cu118

# LeRobot declares a Python cmake distribution. OpenCV 4.11 remains compatible
# with NumPy 1.x, and TorchCodec 0.2.1 matches PyTorch 2.6.
RUN python3 -m pip install --no-cache-dir \
    "cmake==${CMAKE_PY_VERSION}" \
    "opencv-python-headless==${OPENCV_PY_VERSION}" \
    "torchcodec==${TORCHCODEC_VERSION}"

# -----------------------------------------------------------------------------
# Project Python requirements
# Compatibility-sensitive packages are managed by this Dockerfile.
# pin/cmeel-boost are excluded because their Python 3.10 wheels require NumPy 2.
# -----------------------------------------------------------------------------
COPY requirements.txt /tmp/requirements.in
RUN set -eux; \
    sed -E \
      -e '/^[[:space:]]*(#|$)/d' \
      -e '/^[[:space:]]*(cmake|numpy|setuptools|packaging|pandas|pyarrow|datasets|opencv-python|opencv-python-headless|rerun-sdk|torchcodec|cmeel-boost|pin|ur-rtde|zmq)([<>=!~ ].*)?$/Id' \
      /tmp/requirements.in > /tmp/requirements.runtime.txt; \
    python3 -m pip install --no-cache-dir -r /tmp/requirements.runtime.txt; \
    rm -f /tmp/requirements.in /tmp/requirements.runtime.txt

# -----------------------------------------------------------------------------
# LeRobot 0.4.3 ACT runtime
# Rerun is removed only from this ACT-only package metadata because the declared
# rerun-sdk range is incompatible with the NumPy-1 ROS ABI used by this image.
# -----------------------------------------------------------------------------
COPY external/lerobot /opt/lerobot
RUN touch /opt/lerobot/COLCON_IGNORE

RUN set -eux; \
    test -f /opt/lerobot/pyproject.toml; \
    test "$(git -C /opt/lerobot describe --tags --exact-match)" = "${LEROBOT_TAG}"; \
    cp /opt/lerobot/pyproject.toml /opt/lerobot/pyproject.toml.upstream; \
    sed -i -E '/^[[:space:]]*"rerun-sdk([^\"]*)",?[[:space:]]*$/d' \
      /opt/lerobot/pyproject.toml; \
    ! grep -Eq '^[[:space:]]*"rerun-sdk' /opt/lerobot/pyproject.toml; \
    python3 -m pip install --no-cache-dir \
      "accelerate>=1.2,<2" \
      "av>=15,<16" \
      "datasets==${DATASETS_VERSION}" \
      "deepdiff>=7.0.1,<9" \
      "diffusers>=0.27.2,<0.36" \
      "draccus==0.10.0" \
      "einops>=0.8,<1" \
      "gymnasium>=1.1.1,<2" \
      "huggingface-hub[cli,hf-transfer]>=0.34.2,<0.36" \
      "imageio>=2.34,<3" \
      "jsonlines>=4,<5" \
      "pandas==${PANDAS_VERSION}" \
      "pyarrow==${PYARROW_VERSION}" \
      "pynput>=1.7.7,<1.9" \
      "pyserial>=3.5,<4" \
      "safetensors>=0.4,<1" \
      "wandb>=0.24,<0.25"; \
    python3 -m pip install --no-cache-dir --no-build-isolation --editable /opt/lerobot; \
    python3 -m pip install --no-cache-dir --force-reinstall --no-deps \
      "numpy==${NUMPY_VERSION}" \
      "packaging==${PACKAGING_VERSION}" \
      "pandas==${PANDAS_VERSION}" \
      "pyarrow==${PYARROW_VERSION}" \
      "opencv-python-headless==${OPENCV_PY_VERSION}"; \
    python3 -m pip check

# -----------------------------------------------------------------------------
# Build-time ROS, Python, ABI, and ACT validation
# -----------------------------------------------------------------------------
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

assert np.__version__ == "1.26.4", np.__version__
assert packaging.__version__ == "25.0", packaging.__version__
assert setuptools.__version__ == "79.0.1", setuptools.__version__
assert pandas.__version__ == "2.2.3", pandas.__version__
assert pyarrow.__version__ == "21.0.0", pyarrow.__version__
assert datasets.__version__ == "4.1.1", datasets.__version__
assert cv2.__version__ == "4.11.0", cv2.__version__
assert torch.__version__.startswith("2.6.0"), torch.__version__
assert torch.version.cuda == "11.8", torch.version.cuda
assert Dataset is not None
assert ACTPolicy is not None

bridge = CvBridge()
source = np.zeros((4, 4, 3), dtype=np.uint8)
message = bridge.cv2_to_imgmsg(source, encoding="bgr8")
restored = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
assert restored.shape == source.shape
assert np.array_equal(restored, source)

print("No broken requirements found.")
print("pycairo: OK")
print("cv_bridge: OK")
print("rclpy: OK")
print("OpenCV:", cv2.__version__)
print("TorchCodec:", torchcodec.__version__)
print("setuptools:", setuptools.__version__)
print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
PY

# -----------------------------------------------------------------------------
# Entrypoint and persistent workspace paths
# The wrapper writes COLCON_IGNORE after runtime bind mounts are applied.
# -----------------------------------------------------------------------------
COPY scripts/container_entrypoint.sh /usr/local/bin/imitation-entrypoint.real

RUN chmod 0755 /usr/local/bin/imitation-entrypoint.real \
 && cat > /usr/local/bin/imitation-entrypoint <<'SH'
#!/usr/bin/env bash
set -e

if [[ -d /workspace/external/lerobot ]]; then
  touch /workspace/external/lerobot/COLCON_IGNORE
fi

exec /usr/local/bin/imitation-entrypoint.real "$@"
SH

RUN chmod 0755 /usr/local/bin/imitation-entrypoint \
 && mkdir -p \
    /workspace/build \
    /workspace/install \
    /workspace/log \
    /workspace/datasets \
    /workspace/outputs \
    /workspace/.cache/entrypoint \
    /workspace/.cache/huggingface \
    /workspace/.cache/torch \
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

## Dependencies for touch dreaming
- `external/humanoid-touch-dream/htd_poicy/requirements.txt`
```text
einops
h5py==3.14.0
matplotlib
numpy
opencv-python
packaging
pillow>=10.4.0
PyYAML
torch
torchvision
tqdm
wandb
```
- `external/humanoid-touch-dream/policy_rollout/requirements-hardware.txt`
```text
-r ../htd_policy/requirements.txt

cyclonedds==0.10.2
pynput
pyserial
```

## Collect demonstrations
- I will additionally use force/torque in addition to the data for ACT
```text
left image
right image
q_robot
(newly added) ft
optional ee_pose
```
- use data after processed 
```bash
python3 scripts/launch.py training -- \
  act_runner convert \
  --config \
  /workspace/src/act_pkg/config/dataset.yaml`
```
- In the original paper, tactile latents are input to compute the prediction error of encoded tactile features. But I will not use this information because I do not use tactile sensor.

## Train a manipulation policy
- ACT policy is what I want.
- After reading the README, it feels like additional objective term to original ACT model.
	- force and tactile latent-aware term
	- check the attached paper.
```markdown
## Installation

From the repository root:

```bash
conda create -n htd_policy python=3.10 pip
conda activate htd_policy
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e htd_policy
cd htd_policy
```

Training requires CUDA. Use the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)
for another GPU/driver combination. Training uses BF16 by default; add
`--no-bf16` to use FP32 on GPUs without BF16 support. The first run downloads
pretrained ResNet18 weights unless they are already cached.

All commands below run from `htd_policy/`. In a new terminal, activate
`htd_policy` and enter that directory from the repository root.

## Prepare your data

Collect and process episodes using the [data guide](../data_collect/README.md).
Point `--dataset_dir` at a directory containing the processed episodes:

```text
my_task/
└── g1_inspire_wb/
    └── YYYYMMDD_HHMMSS/
        ├── episode_1.hdf5
        └── episode_2.hdf5
```

The loader finds episodes recursively, sorts their paths, and holds out the
last episodes for validation. Session directories can stay as recorded;
folder names do not define the train/validation split. The examples use `--min_val_num 1` and
require at least two episodes. Adjust this and `--train_ratio` for your dataset.
Normalization uses all supplied episodes; `--stats_dir /path/to/statistics_data`
selects another corpus, such as training-only episodes.

## Train HTD

For DFTP hands with head and wrist cameras:

```bash
python train_mxt.py --touch_dreaming \
  --dataset_dir /path/to/processed/my_task \
  --ckpt_dir ../runs/run --task_name my_task --min_val_num 1
```

The run is saved to `runs/run_my_task_HTD/` at the repository root.
`--ckpt_dir` is a prefix: the trainer appends the task and method. Choose a new
prefix for a fresh run. `--task_name` is a label, not a model selector.

EMA collapse metrics exclude padded future targets.

To select a profile, add `--embodiment_config_path` and
`--trunk_config_path` with a matching pair:

| Profile | Embodiment YAML | Trunk YAML |
| --- | --- | --- |
| DFTP non-walk, 16-dim (default) | `configs/htd/dftp_nonwalk_latent16.yaml` | `configs/htd/trunk_nonwalk.yaml` |
| DFTP non-walk, 64-dim | `configs/htd/dftp_nonwalk_latent64.yaml` | `configs/htd/trunk_nonwalk.yaml` |
| DFTP walk, 16-dim | `configs/htd/dftp_walk_latent16.yaml` | `configs/htd/trunk_walk.yaml` |
| DFTP walk, 64-dim | `configs/htd/dftp_walk_latent64.yaml` | `configs/htd/trunk_walk.yaml` |
| F1, head + wrists | `configs/htd/f1.yaml` | `configs/htd/trunk_f1.yaml` |

DFTP non-walk profiles use head and wrist cameras. Walk profiles use only the
head camera and give more weight to velocity prediction. Each DFTP tactile
region uses the listed latent dimension and two tokens; F1 predicts raw tactile values.

Model settings are in [configs/htd/](configs/htd/); training options are listed by
`python train_mxt.py --help`. Keep custom YAMLs with the run for deployment.

## MXT training

For DFTP hands, omit `--touch_dreaming` and select a model without dream heads:

```bash
python train_mxt.py \
  --dataset_dir /path/to/processed/my_task \
  --ckpt_dir ../runs/run --task_name my_task --min_val_num 1 \
  --embodiment_config_path configs/mxt/touch.yaml \
  --trunk_config_path configs/htd/trunk_nonwalk.yaml --chunk_size 60 \
  --main_cam_width 1280 --main_cam_height 480 \
  --wrist_cam_width 640 --wrist_cam_height 480
```

Use `configs/mxt/visual.yaml` to omit touch. Both configurations use head and
wrist cameras. The run is saved to `runs/run_my_task_MXT/`.

## ACT training

For DFTP hands:

```bash
python train_act.py --decoder_only --config configs/act/touch.yaml \
  --dataset_dir /path/to/processed/my_task \
  --ckpt_dir ../runs/run --task_name my_task --min_val_num 1 \
  --hidden_dim 512 --chunk_size 60
```

Use `configs/act/visual.yaml` to omit touch. The corresponding
`touch_walk.yaml` and `visual_walk.yaml` use head-only images. The run is saved
to `runs/run_my_task_HIT/`. Run `python train_act.py --help` for other options.

## Logging, resume, and rollout

Logging is local. For W&B, run `wandb login`, set
`WANDB_ENTITY` to your account or team, and add `--wandb`. The project is `htd`;
`--wandb_name YOUR_PROJECT` selects another project.

To resume HTD/MXT, repeat the original command with `--auto_resume`, keeping the
same prefix, model, dataset, and statistics settings. `--num_steps` is the final
step index, not the number of additional updates.

For deployment, keep the checkpoint, saved configuration, and normalization
statistics together in the run directory and follow the
```
- `external/humanoid-touch-dream/htd_policy/configs/act/touch.yaml`
```yaml
camera_names:
  - main_left
  - main_right
  - wrist_left
  - wrist_right

backbone_map: [0, 0, 1, 2]

observation_name:
  - proprioceptions/body_proprio
  - proprioceptions/eef_proprio
  - proprioceptions/left_eef_to_body_proprio
  - proprioceptions/right_eef_to_body_proprio
  - proprioceptions/left_eef_link_proprio
  - proprioceptions/right_eef_link_proprio
  - proprioceptions/robot_joint_pos_proprio
  - proprioceptions/left_eef_joint_pos_proprio
  - proprioceptions/right_eef_joint_pos_proprio
  - proprioceptions/left_eef_finger_force_proprio
  - proprioceptions/right_eef_finger_force_proprio
  - proprioceptions/other/left_touch
  - proprioceptions/other/right_touch

# tactile encoded with HandPatchTactileEncoder (CNN per patch)
# the last num_hands * tactile_dim dims of qpos are treated as tactile
tactile_config:
  tactile_dim: 1062
  num_hands: 2
  encoder_output_dim: 512

action_name:
  - actions/body
  - actions/left_eef_to_body
  - actions/right_eef_to_body
  - actions/left_eef_link
  - actions/right_eef_link
  - actions/velocity_commands

```
- `external/humanoid-touch-dream/htd_policy/act_utils.py`
```python
"""
Code adapted from https://github.com/MarkFzp/humanplus
"""


import numpy as np
import torch
import os
import h5py
import fnmatch
import cv2
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

def flatten_list(l):
    return [item for sublist in l for item in sublist]

class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path_list, camera_names, norm_stats, episode_ids, episode_len, 
                 chunk_size, policy_class,width=None, height=None, normalize_resnet=False,data_aug=False,
                 observation_name=[],feature_loss=False,grayscale=False,randomize_color=False,
                 randomize_index=None,randomize_data_degree=0,randomize_data=False, aggregate_image=True,
                 action_name=['actions'], is_sim=False,
                 main_cam_size=None, wrist_cam_size=None):
        super(EpisodicDataset).__init__()
        self.episode_ids = episode_ids
        self.dataset_path_list = dataset_path_list
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.episode_len = episode_len
        self.chunk_size = chunk_size
        self.cumulative_len = np.cumsum(self.episode_len)
        self.max_episode_len = max(max(episode_len), chunk_size)
        self.policy_class = policy_class
        self.transformations = None
        self.width = width
        self.height = height
        self.main_cam_size = main_cam_size
        self.wrist_cam_size = wrist_cam_size
        self.data_aug = data_aug
        self.feature_loss = feature_loss
        self.randomize_data = randomize_data
        self.randomize_data_radian = randomize_data_degree/180*np.pi
        self.randomize_index = randomize_index
        self.grayscale = grayscale
        self.randomize_color = randomize_color
        self.aggregate_image = aggregate_image
        # self.precompute_image_features = precompute_image_features
        if self.data_aug:
            #has nothing to do with the deployment of the model 
            self.transformations = [
                transforms.ColorJitter(hue=0.5,saturation=0.5),
                # transforms.Pad(padding=[int(self.width * 0.05), int(self.height * 0.05)], padding_mode='edge'),
                # transforms.RandomCrop(size=[self.height,self.width])]
            ]
        else:
            self.transformations = None
  
        self.normalize_resnet = normalize_resnet
        if self.normalize_resnet:
            #need to normalize the image to the same mean and std as the resnet model during depolyment
            self.normalize_resnet_tf = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            
        self.observation_name = observation_name
        self.action_name = action_name
        self.is_sim = bool(is_sim)


    def _locate_transition(self, index):
        assert index < self.cumulative_len[-1]
        episode_index = np.argmax(self.cumulative_len > index) # argmax returns first True index
        start_ts = index - (self.cumulative_len[episode_index] - self.episode_len[episode_index])
        episode_id = self.episode_ids[episode_index]
        return episode_id, start_ts

    def __getitem__(self, index):
        episode_id, start_ts = self._locate_transition(index)
        dataset_path = self.dataset_path_list[episode_id]
        action_mask_data = None
        if "flipped" in dataset_path:
            flipped_data = True
        else:
            flipped_data = False
        with h5py.File(dataset_path, 'r') as root:
            is_sim = bool(root.attrs.get('sim', self.is_sim))
            compressed = root.attrs.get('compress', False)
            episode_len = root[f'/{self.action_name[0]}'].shape[0]
            action_start = start_ts if is_sim else max(0, start_ts - 1)
            action_data = []
            action_mask = []
            for name in self.action_name:
                act_array = root[f'/{name}'][action_start:action_start + self.chunk_size]
                action_data.append(act_array)
                item_name = name.split('/')[-1]
                if f'/masks/act_{item_name}' in root:
                    action_mask.append(root[f'/masks/act_{item_name}'][()])
                else:
                    action_mask.append(np.ones(act_array.shape[-1], dtype=bool))
            action = np.concatenate(action_data, axis=-1)
            action_mask = np.concatenate(action_mask, axis=-1)
            action_mask = action_mask if action.shape[-1] == action_mask.shape[-1] else None
            # get observation at start_ts only
            if len(self.observation_name) > 0:
                observation_data = []
                for name in self.observation_name:
                    if name=='imu_orn':
                        observation_data.append(root[f'/observations/{name}'][()][start_ts, :2]) # only take the first 2 elements, row and pitch
                    else:
                        observation_data.append(root[f'/observations/{name}'][start_ts])
                qpos = np.concatenate(observation_data, axis=-1)
            else:
                qpos = np.zeros(40)
            
            image_dict = dict()
            if self.feature_loss:
                image_dict_future = dict()
            for cam_name in self.camera_names:
                hdf5_name = 'main' if cam_name in ('main_left', 'main_right') else cam_name
                if hdf5_name not in image_dict:
                    image_dict[hdf5_name] = root[f'/observations/images/{hdf5_name}'][start_ts]
                    if self.feature_loss:
                        dummy_index = min(start_ts+self.chunk_size, episode_len - 1)
                        image_dict_future[hdf5_name] = root[f'/observations/images/{hdf5_name}'][dummy_index]
                    
            
            image_groups = [image_dict]
            if self.feature_loss:
                image_groups.append(image_dict_future)
            has_split_main = 'main' in image_dict
            for images in image_groups:
                for cam_name, image in images.items():
                    if compressed:
                        image = cv2.imdecode(image, 1)
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    main_size = self.main_cam_size
                    if main_size is None and self.width is not None and self.height is not None:
                        main_size = (self.height, self.width)
                    target_size = main_size
                    if 'wrist' in cam_name and self.wrist_cam_size is not None:
                        target_size = self.wrist_cam_size
                    elif cam_name != 'main' and has_split_main and main_size is not None:
                        target_size = (main_size[0], main_size[1] // 2)
                    if target_size is not None:
                        target_h, target_w = target_size
                        image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
                    images[cam_name] = np.array(image)

        action_len = len(action)
        padded_action = np.zeros((self.chunk_size, action.shape[-1]), dtype=np.float32)
        padded_action[:action_len] = action
        is_pad = np.zeros(self.chunk_size)
        is_pad[action_len:] = 1
        is_pad[:action_len][np.all(action == 0., axis=1)] = 1  # filter out zero actions

        # new axis for different cameras
        if self.aggregate_image:
            all_cam_images = []
            if self.feature_loss:
                all_cam_images_future = []
            for cam_name in self.camera_names:
                if cam_name == 'main_left':
                    full_img = image_dict['main']
                    w_half = full_img.shape[1] // 2
                    all_cam_images.append(full_img[:, :w_half, :])
                elif cam_name == 'main_right':
                    full_img = image_dict['main']
                    w_half = full_img.shape[1] // 2
                    all_cam_images.append(full_img[:, w_half:, :])
                else:
                    all_cam_images.append(image_dict[cam_name])
                if self.feature_loss:
                    if cam_name == 'main_left':
                        full_img_f = image_dict_future['main']
                        w_half = full_img_f.shape[1] // 2
                        all_cam_images_future.append(full_img_f[:, :w_half, :])
                    elif cam_name == 'main_right':
                        full_img_f = image_dict_future['main']
                        w_half = full_img_f.shape[1] // 2
                        all_cam_images_future.append(full_img_f[:, w_half:, :])
                    else:
                        all_cam_images_future.append(image_dict_future[cam_name])
            
            if len({image.shape for image in all_cam_images}) == 1:
                all_cam_images = np.stack(all_cam_images, axis=0)
                if self.feature_loss:
                    all_cam_images_future = np.stack(all_cam_images_future, axis=0)

                # construct observations
                image_data = torch.from_numpy(all_cam_images)
                if self.feature_loss:
                    image_data_future = torch.from_numpy(all_cam_images_future)
                    image_data = torch.cat([image_data, image_data_future], dim=0) #just cat the images together for feature loss
        
                
                qpos_data = torch.from_numpy(qpos).float()
                action_data = torch.from_numpy(padded_action).float()
                is_pad = torch.from_numpy(is_pad).bool()
                action_mask_data = torch.from_numpy(action_mask).bool()

                # channel last
                image_data = torch.einsum('k h w c -> k c h w', image_data)
                # Keep transport buffers compact; only CPU transforms need floats.
                if self.grayscale or self.data_aug:
                    image_data = image_data / 255.0
                if flipped_data:
                    image_data = image_data.flip(-1)
                if self.randomize_color:
                    order = np.random.permutation(3)
                    image_data = image_data[:,order,:,:] # randomize color
            

                if self.grayscale:
                    image_data = torch.mean(image_data, dim=1, keepdim=True).repeat(1,3,1,1)
                if self.data_aug:
                    for transform in self.transformations:
                        image_data = transform(image_data) # apply data augmentation
                image_data = image_data.contiguous()
            else:
                # Different camera resolutions cannot share one stacked image tensor.
                image_data = {}
                order = np.random.permutation(3) if self.randomize_color else None
                for cam_id, camera_name in enumerate(self.camera_names):
                    image_tensor = torch.from_numpy(all_cam_images[cam_id]).permute(2, 0, 1)
                    if self.feature_loss:
                        future_tensor = torch.from_numpy(all_cam_images_future[cam_id]).permute(2, 0, 1)
                        image_tensor = torch.stack((image_tensor, future_tensor), dim=0)
                    if self.grayscale or self.data_aug:
                        image_tensor = image_tensor / 255.0
                    if flipped_data:
                        image_tensor = image_tensor.flip(-1)
                    if order is not None:
                        image_tensor = image_tensor[..., order, :, :]
                    if self.grayscale:
                        image_tensor = image_tensor.mean(dim=-3, keepdim=True).expand_as(image_tensor)
                    if self.data_aug:
                        for transform in self.transformations:
                            image_tensor = transform(image_tensor)
                    image_data[camera_name] = image_tensor.contiguous()
                qpos_data = torch.from_numpy(qpos).float()
                action_data = torch.from_numpy(padded_action).float()
                is_pad = torch.from_numpy(is_pad).bool()
                action_mask_data = torch.from_numpy(action_mask).bool()

            if self.randomize_data:
                #randomize the action data
                randomize_amount = torch.rand(len(self.randomize_index))*2*self.randomize_data_radian - self.randomize_data_radian
                action_data[:,self.randomize_index] += randomize_amount
                qpos_data[self.randomize_index] += randomize_amount
        else:
            image_data = dict()
            order = np.random.permutation(3) if self.randomize_color else None
            for camera_name in self.camera_names:
                image_tensor = torch.from_numpy(image_dict[camera_name])
                if self.feature_loss:
                    future_image_tensor = torch.from_numpy(image_dict_future[camera_name])
                    image_tensor = torch.cat([image_tensor, future_image_tensor], dim=0)
                if self.grayscale or self.data_aug:
                    image_tensor = image_tensor / 255.0
                image_tensor = torch.einsum('h w c -> c h w', image_tensor)
                if flipped_data:
                    image_tensor = image_tensor.flip(-1)
                # if not self.randomize_color:
                #     image_tensor = image_tensor[[2,1,0],:,:] # check whether data is rgb or bgr
                else:
                    image_tensor = image_tensor[order,:,:]
                if self.grayscale:
                    image_tensor = torch.mean(image_tensor, dim=0, keepdim=True).repeat(3,1,1)
                if self.data_aug:
                    for transform in self.transformations:
                        image_tensor = transform(image_tensor)
                image_data[camera_name] = image_tensor.contiguous()
                
            qpos_data = torch.from_numpy(qpos).float()
            action_data = torch.from_numpy(padded_action).float()
            is_pad = torch.from_numpy(is_pad).bool()
            action_mask_data = torch.from_numpy(action_mask).bool()
            
            if self.randomize_data:
                #randomize the action data
                randomize_amount = torch.rand(len(self.randomize_index))*2*self.randomize_data_radian - self.randomize_data_radian
                action_data[:,self.randomize_index] += randomize_amount
                qpos_data[self.randomize_index] += randomize_amount
            
        action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        
        qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        
        return image_data, qpos_data, action_data, is_pad, action_mask_data


def get_norm_stats(dataset_path_list,observation_name=['qpos'], action_name=['actions']):
    all_qpos_data = []
    all_action_data = []
    all_action_v_data = []
    all_episode_len = []

    for dataset_path in dataset_path_list:
        try:
            with h5py.File(dataset_path, 'r') as root:
                action_data = []
                for name in action_name:
                    action_data.append(root[f'/{name}'][()])
                action = np.concatenate(action_data, axis=-1)
                original_action_shape = action.shape
                try:
                    observation_data = []
                    for name in observation_name:
                        if name=='imu_orn':
                            observation_data.append(root[f'/observations/{name}'][()][..., :2]) # only take the first 2 elements, row and pitch
                        else:
                            observation_data.append(root[f'/observations/{name}'][()])
                    qpos = np.concatenate(observation_data, axis=-1)
                except:
                    qpos = np.zeros([original_action_shape[0],40])

      
        except Exception as e:
            print(f'Error loading {dataset_path} in get_norm_stats')
            print(e)
            quit()
        all_qpos_data.append(torch.from_numpy(qpos))
        all_action_data.append(torch.from_numpy(action))
        all_action_v_data.append(torch.from_numpy(action[1:, :]-action[:-1, :]))
        all_episode_len.append(len(action))
    
    all_action_data = torch.cat(all_action_data, dim=0) 
    all_action_v_data = torch.cat(all_action_v_data, dim=0)
    
    # normalize action data
    action_mean = all_action_data.mean(dim=[0]).float()
    action_std = all_action_data.std(dim=[0]).float()
    action_std = torch.clip(action_std, 1e-2, np.inf) # clipping    

    action_min = all_action_data.min(dim=0).values.float()
    action_max = all_action_data.max(dim=0).values.float()
    
    all_action_v_max = all_action_v_data.max(dim=0).values.float()
    all_action_v_min = all_action_v_data.min(dim=0).values.float()
    

    all_qpos_data = torch.cat(all_qpos_data, dim=0)
    # normalize qpos data
    qpos_mean = all_qpos_data.mean(dim=[0]).float()
    qpos_std = all_qpos_data.std(dim=[0]).float()
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf) # clipping
        
    eps = 0.0001
    stats = {"action_mean": action_mean.numpy(), "action_std": action_std.numpy(),
            "action_min": action_min.numpy() - eps,"action_max": action_max.numpy() + eps,
            "qpos_mean": qpos_mean.numpy(), "qpos_std": qpos_std.numpy(),
            "example_qpos": qpos,
            "all_action_v_max": all_action_v_max.numpy(),
            "all_action_v_min": all_action_v_min.numpy()}
  
    return stats, all_episode_len, all_qpos_data.size(-1), all_action_data.size(-1)

def find_all_hdf5(dataset_dir, skip_mirrored_data):
    hdf5_files = []
    for root, dirs, files in os.walk(dataset_dir, followlinks=True):
        for filename in fnmatch.filter(files, '*.hdf5'):
            if 'features' in filename: continue
            if skip_mirrored_data and 'mirror' in filename:
                continue
            hdf5_files.append(os.path.join(root, filename))
    print(f'Found {len(hdf5_files)} hdf5 files')
    return hdf5_files

def BatchSampler(batch_size, episode_len_l, sample_weights, timestep_weights=None):
    sample_probs = np.array(sample_weights) / np.sum(sample_weights) if sample_weights is not None else None
    sum_dataset_len_l = np.cumsum([0] + [np.sum(episode_len) for episode_len in episode_len_l])

    group_cdfs = None
    if timestep_weights is not None:
        group_cdfs = []
        for i in range(len(episode_len_l)):
            lo, hi = sum_dataset_len_l[i], sum_dataset_len_l[i + 1]
            w = timestep_weights[lo:hi].astype(np.float64)
            w /= w.sum()
            group_cdfs.append((lo, np.cumsum(w)))

    while True:
        batch = []
        for _ in range(batch_size):
            episode_idx = np.random.choice(len(episode_len_l), p=sample_probs)
            if group_cdfs is not None:
                lo, cdf = group_cdfs[episode_idx]
                step_idx = lo + np.searchsorted(cdf, np.random.random())
            else:
                step_idx = np.random.randint(sum_dataset_len_l[episode_idx], sum_dataset_len_l[episode_idx + 1])
            batch.append(step_idx)
        yield batch

def load_data(dataset_dir_l, name_filter, camera_names, batch_size_train, batch_size_val, 
              chunk_size, skip_mirrored_data=False, load_pretrain=False, 
              policy_class=None, stats_dir_l=None, sample_weights=None, train_ratio=0.95,
              width=None, height=None, normalize_resnet=False, data_aug=False,observation_name=None,
              feature_loss=False, grayscale=False, randomize_color=False,
              randomize_index=None,randomize_data_degree=0,randomize_data=False,aggregate_image=True,
              action_name=['actions'], precomputed_features=False, min_val_num=1, is_sim=False,
              num_workers=8, main_cam_size=None, wrist_cam_size=None, pin_memory=True):
    if num_workers < 0:
        raise ValueError('num_workers must be nonnegative')
    if type(dataset_dir_l) == str:
        dataset_dir_l = [dataset_dir_l]
    dataset_path_list_list = [find_all_hdf5(dataset_dir, skip_mirrored_data) for dataset_dir in dataset_dir_l]
    num_episodes_0 = len(dataset_path_list_list[0])
    dataset_path_list = flatten_list(dataset_path_list_list)
    dataset_path_list = [n for n in dataset_path_list if name_filter(n)]
    dataset_path_list = sorted(dataset_path_list)
    num_episodes_l = [len(dataset_path_list) for dataset_path_list in dataset_path_list_list]
    num_episodes_cumsum = np.cumsum(num_episodes_l)

    # obtain train test split on dataset_dir_l[0]
    # shuffled_episode_ids_0 = np.random.permutation(num_episodes_0)
    shuffled_episode_ids_0 = np.arange(num_episodes_0) # we don't shuffle so that the validation episodes are consistent across runs, you can change this
    val_episode_num_0 = max(min_val_num, int(num_episodes_0 * (1 - train_ratio)))
    train_episode_ids_0 = shuffled_episode_ids_0[:-val_episode_num_0]
    val_episode_ids_0 = shuffled_episode_ids_0[-val_episode_num_0:]
    
    train_episode_ids_l = [train_episode_ids_0] + [np.arange(num_episodes) + num_episodes_cumsum[idx] for idx, num_episodes in enumerate(num_episodes_l[1:])]
    val_episode_ids_l = [val_episode_ids_0]
    train_episode_ids = np.concatenate(train_episode_ids_l)
    val_episode_ids = np.concatenate(val_episode_ids_l)
    print(f'\n\nData from: {dataset_dir_l}\n- Train on {[len(x) for x in train_episode_ids_l]} episodes\n- Test on {[len(x) for x in val_episode_ids_l]} episodes\n\n')
    print("test on ",dataset_path_list[val_episode_ids_l[0][0]])
    print(f'validation episodes: {[dataset_path_list[idx] for idx in val_episode_ids_0]}')
    
    # obtain normalization stats for qpos and action
    _, all_episode_len, qpos_dim, action_dim = get_norm_stats(dataset_path_list,observation_name=observation_name, action_name=action_name)
    train_episode_len_l = [[all_episode_len[i] for i in train_episode_ids] for train_episode_ids in train_episode_ids_l]
    val_episode_len_l = [[all_episode_len[i] for i in val_episode_ids] for val_episode_ids in val_episode_ids_l]
    train_episode_len = flatten_list(train_episode_len_l)
    val_episode_len = flatten_list(val_episode_len_l)
    if stats_dir_l is None:
        stats_dir_l = dataset_dir_l
    elif type(stats_dir_l) == str:
        stats_dir_l = [stats_dir_l]
    norm_stats, _, _, _ = get_norm_stats(flatten_list([find_all_hdf5(stats_dir, skip_mirrored_data) for stats_dir in stats_dir_l]),observation_name=observation_name, action_name=action_name)
    print(f'Norm stats from: {stats_dir_l}')

    batch_sampler_train = BatchSampler(batch_size_train, train_episode_len_l, sample_weights)
    batch_sampler_val = BatchSampler(batch_size_val, val_episode_len_l, None)


    # construct dataset and dataloader
    train_dataset = EpisodicDataset(dataset_path_list, camera_names, norm_stats, train_episode_ids, train_episode_len, chunk_size, 
                                    policy_class, width=width, height=height,normalize_resnet=normalize_resnet,data_aug=data_aug,
                                    observation_name=observation_name,feature_loss=feature_loss,grayscale=grayscale,randomize_color=randomize_color,
                                    randomize_index=randomize_index,randomize_data_degree=randomize_data_degree,randomize_data=randomize_data,
                                    aggregate_image=aggregate_image, action_name=action_name, is_sim=is_sim,
                                    main_cam_size=main_cam_size, wrist_cam_size=wrist_cam_size)
    val_dataset = EpisodicDataset(dataset_path_list, camera_names, norm_stats, val_episode_ids, val_episode_len, chunk_size, 
                                  policy_class, width=width, height=height,normalize_resnet=normalize_resnet,data_aug=False,
                                  observation_name=observation_name,feature_loss=feature_loss,grayscale=grayscale,randomize_color=False,
                                  aggregate_image=aggregate_image, action_name=action_name, is_sim=is_sim,
                                  main_cam_size=main_cam_size, wrist_cam_size=wrist_cam_size)
    train_num_workers = num_workers
    val_num_workers = num_workers
    print(f'Augment images: {train_dataset.data_aug}, train_num_workers: {train_num_workers}, val_num_workers: {val_num_workers}')
    worker_options = {'prefetch_factor': 2} if num_workers else {}
    train_dataloader = DataLoader(train_dataset, batch_sampler=batch_sampler_train, pin_memory=pin_memory, num_workers=train_num_workers, **worker_options)
    val_dataloader = DataLoader(val_dataset, batch_sampler=batch_sampler_val, pin_memory=pin_memory, num_workers=val_num_workers, **worker_options)

    return train_dataloader, val_dataloader, norm_stats, train_dataset.is_sim, qpos_dim, action_dim


### helper functions

def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

```
- `external/humanoid-touch-dream/htd_policy/detr/models/detr_vae.py`
```python
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR model and criterion classes.
"""
import argparse
import functools
from typing import List
import einops
import torch
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
from .backbone import build_backbone
from .transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer, build_transformer_decoder
from detr.models.mxt_definitions.tokenizer import ImageTokenizer, ProprioTokenizer, FingerTactileTokenizer, HandTactileTokenizer, HandPatchTactileEncoder
from detr.models.mxt_definitions.action_head import MLP, Conv1D, TransformerDecoderHead, TransformerDreamHead
from copy import deepcopy

import numpy as np

class SimpleNormalizer(nn.Module):
    def __init__(self, mean, std):
        super(SimpleNormalizer, self).__init__()
        std = torch.maximum(std, torch.tensor(1e-6))
        self.mean = nn.Parameter(mean, requires_grad=False)
        self.std = nn.Parameter(std, requires_grad=False)

    def forward(self, x: torch.Tensor):
        return (x - self.mean) / self.std
    
    def normalize(self, x: torch.Tensor):
        return (x - self.mean) / self.std

    def unnormalize(self, x: torch.Tensor):
        return x * self.std + self.mean
            
def dict_to_device(data, device):
    new_data = {}
    for key, value in data.items():
        if isinstance(value, dict):
            new_data[key] = dict_to_device(value, device)
        elif isinstance(value, torch.Tensor):
            new_data[key] = value.to(device, non_blocking=True)
        else:
            new_data[key] = value
    return new_data

def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = Variable(std.data.new(std.size()).normal_())
    return mu + std * eps


@functools.lru_cache(maxsize=128)
def get_sinusoid_encoding_table(n_position, d_hid):
    positions = np.arange(n_position)[:, np.newaxis]
    dim_pairs = np.arange(d_hid)[np.newaxis, :]
    angles = positions / np.power(10000, 2 * (dim_pairs // 2) / d_hid)
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return torch.FloatTensor(angles).unsqueeze(0) # 1, n_position, d_hidden


class CrossTransformer(nn.Module):
    ''' The cross transformer model, drawing from HPT and CrossFormer'''
    def __init__(
        self,
        embodiment_args_dict: dict = None,
        transformer_args: dict = None,
        norm_stats: dict = None,
        **kwargs,
        ):
        super().__init__()
        self.tokenizers = nn.ModuleDict()
        self.action_heads = nn.ModuleDict()
        self.dream_heads = nn.ModuleDict()
        self.ema_teachers = nn.ModuleDict()
        self.normalizers = nn.ModuleDict()
        self.dream_normalizers = nn.ModuleDict()
        self.query_len = dict()
        self.embodiment_args_dict = embodiment_args_dict
        self.transformer_args = transformer_args
        self.token_postprocessing = transformer_args["token_postprocessing"]
        for embodiment in [emb for emb in embodiment_args_dict.keys() if emb in norm_stats.keys()]:
            if isinstance(embodiment_args_dict[embodiment], dict):
                self.tokenizers[embodiment] = self._build_tokenizer(embodiment_args_dict[embodiment]["tokenizer"])
                self.action_heads[embodiment] = self._build_action_head(embodiment_args_dict[embodiment]["action_head"])
                self.normalizers[embodiment] = self._build_normalizers(embodiment_args_dict[embodiment], norm_stats[embodiment])
                if "dream_head" in embodiment_args_dict[embodiment]:
                    self.dream_heads[embodiment] = self._build_dream_head(embodiment_args_dict[embodiment]["dream_head"])
                    self.ema_teachers[embodiment] = self._build_ema_teachers(
                        embodiment_args_dict[embodiment], self.tokenizers[embodiment])
                    self.dream_normalizers[embodiment] = self._build_dream_normalizers(
                        embodiment_args_dict[embodiment]["dream_head"], norm_stats[embodiment])
        self._build_transformer_body(transformer_args)
        self.query_len = {modality: transformer_args["output_len"][modality] for modality in transformer_args["output_len"].keys()}
        total_query_len = int(np.sum(list(self.query_len.values())))
        self.register_buffer('query_pos_table',
                             get_sinusoid_encoding_table(total_query_len, self.transformer_body.d_model).squeeze(0))
        
    def _build_tokenizer(self, args):
        tokenizers = nn.ModuleDict()
        for modality in args.keys():
            if "image" in modality:
                tokenizers[modality] = ImageTokenizer(**args[modality])
                tokenizers[modality].init_cross_attn(args, modality)
            elif "proprio" in modality:
                tokenizers[modality] = ProprioTokenizer(**args[modality])
                tokenizers[modality].init_cross_attn(args, modality)
            elif "tactile" in modality:
                if "tactile_cap" in modality:
                    tokenizers[modality] = ProprioTokenizer(**args[modality])
                elif args[modality].get('input_dim', 0) == 1062:
                    tokenizers[modality] = HandTactileTokenizer(**args[modality])
                else:
                    tokenizers[modality] = FingerTactileTokenizer(**args[modality])
                tokenizers[modality].init_cross_attn(args, modality)
            # else:
            #     raise NotImplementedError
        total_params_tokenizers = sum([sum([p.numel() for p in tokenizers[modality].parameters() if p.requires_grad]) for modality in tokenizers.keys()])
        print(f"Total parameters in tokenizers: {total_params_tokenizers}")
        return tokenizers

    def _build_transformer_body(self, args, normalizer=None):
        self.trunk_mode = args["trunk_mode"]
        args_obj = argparse.Namespace()
        args_obj.__dict__.update(args)
        if self.trunk_mode == "encoder_decoder":
            self.transformer_body = build_transformer(args_obj)
            total_params_trunk = sum([p.numel() for p in self.transformer_body.parameters() if p.requires_grad])
            print(f"Total parameters in transformer body: {total_params_trunk}")
        elif self.trunk_mode == "decoder_only":
            raise NotImplementedError
        else:
            raise NotImplementedError

    def _build_action_head(self, args):
        action_heads = nn.ModuleDict()
        # normalizers = nn.ModuleDict()
        for modality in args.keys():
            if args[modality]["type"] == "mlp" :
                action_heads[modality] = MLP(**args[modality])
            elif args[modality]["type"] == "conv1d":
                action_heads[modality] = Conv1D(**args[modality])
            elif args[modality]["type"] == "transformer":
                action_heads[modality] = TransformerDecoderHead(**args[modality])
            else:
                raise NotImplementedError

        total_params_action_heads = sum([sum([p.numel() for p in action_heads[modality].parameters() if p.requires_grad]) for modality in action_heads.keys()])
        print(f"Total parameters in action heads: {total_params_action_heads}")
        return action_heads


    def _build_dream_head(self, args):
        dream_heads = nn.ModuleDict()
        for modality in args.keys():
            if args[modality].get("type") == "transformer":
                dream_heads[modality] = TransformerDreamHead(**args[modality])
            else:
                raise NotImplementedError(f"Unsupported dream head type: {args[modality].get('type')}")
        total_params = sum(p.numel() for m in dream_heads.values() for p in m.parameters() if p.requires_grad)
        print(f"Total parameters in dream heads: {total_params}")
        return dream_heads

    def _build_ema_teachers(self, embd_args, tokenizers):
        """Build EMA teacher copies of tactile tokenizer encoders (self.net only)."""
        ema_teachers = nn.ModuleDict()
        dream_keys = embd_args.get("dream_head", {}).keys()
        for key in dream_keys:
            if 'tactile' not in key or 'tactile_cap' in key:
                continue
            # find matching tokenizer (dream key matches tokenizer key for tactile)
            if key in tokenizers:
                teacher_net = deepcopy(tokenizers[key].net)
                for p in teacher_net.parameters():
                    p.requires_grad = False
                ema_teachers[key] = teacher_net
        if ema_teachers:
            print(f"Built EMA teachers for: {list(ema_teachers.keys())}")
        return ema_teachers

    @torch.no_grad()
    def update_ema(self):
        """Update EMA teacher parameters from student tokenizer nets."""
        for emb in self.ema_teachers.keys():
            decay = self.embodiment_args_dict[emb].get('ema_decay', 0.999)
            for dream_key, teacher_net in self.ema_teachers[emb].items():
                student_net = self.tokenizers[emb][dream_key].net
                for t_param, s_param in zip(teacher_net.parameters(), student_net.parameters()):
                    t_param.data.mul_(decay).add_(s_param.data, alpha=1 - decay)

    @torch.no_grad()
    def encode_dream_labels(self, dream_data, embodiment):
        """Encode normalized dream label sequences with EMA teachers (tactile) or return as-is (force/raw)."""
        dream_labels = {}
        for key, data in dream_data.items():
            dream_raw = self.embodiment_args_dict.get(embodiment, {}).get('dream_head', {}).get(key, {}).get('dream_raw', False)
            if 'tactile' in key and not dream_raw and embodiment in self.ema_teachers and key in self.ema_teachers[embodiment]:
                B, T, D = data.shape
                flat = data.reshape(B * T, D)
                latent = self.ema_teachers[embodiment][key](flat)
                dream_labels[key] = latent.reshape(B, T, -1)
            else:
                dream_labels[key] = data
        return dream_labels

    def _build_dream_normalizers(self, dream_head_args, stats_dict):
        normalizers = nn.ModuleDict()
        dream_stats = stats_dict.get('dream', {})
        for key in dream_head_args.keys():
            if 'tactile' in key:
                continue
            if key in dream_stats and isinstance(dream_stats[key], dict):
                stats = dream_stats[key]
                normalizers[key] = SimpleNormalizer(
                    torch.from_numpy(stats['mean']).to(torch.float32),
                    torch.from_numpy(stats['std']).to(torch.float32))
        return normalizers

    def _build_normalizers(self, embd_args, stats_dict):
        obs_keys = embd_args['tokenizer'].keys()
        action_keys = embd_args['action_head'].keys()
        normalizers = nn.ModuleDict()
        for key in obs_keys:
            if 'proprio' in key:
                stats = stats_dict['obs'][key]
                normalizers[key] = SimpleNormalizer(torch.from_numpy(stats['mean']).to(torch.float32), torch.from_numpy(stats['std']).to(torch.float32))
            # tactile is kept as raw [0,1]
            elif 'image' in key:
                mean = torch.tensor([0.485, 0.456, 0.406]).to(torch.float32)
                std = torch.tensor([0.229, 0.224, 0.225]).to(torch.float32)
                normalizers[key] = SimpleNormalizer(mean, std)
        for key in action_keys:
            stats = stats_dict['action'][key]
            normalizers[key] = SimpleNormalizer(torch.from_numpy(stats['mean']).to(torch.float32), torch.from_numpy(stats['std']).to(torch.float32))
        return normalizers
            
    def tokenize(self, x, embodiment:str, x_mask):
        """
        Tokenize the input data to shape [batch, num_tokens, hidden_dim] for each modality and concat them
        """
        out = []
        out_mask = []
        bs = x[list(x.keys())[0]].shape[0]
        for modality in self.tokenizers[embodiment].keys():
            if modality not in x.keys():
                dummy_tokens = torch.zeros(bs,
                                           self.tokenizers[embodiment][modality].token_num,
                                           self.tokenizers[embodiment][modality].hidden_dim).to(x[list(x.keys())[0]].device)
                dummy_mask = torch.zeros(bs, self.tokenizers[embodiment][modality].token_num).to(x[list(x.keys())[0]].device)
                out.append(dummy_tokens)
                out_mask.append(dummy_mask)
                continue
            
            if not torch.any(x_mask[modality]):
                input_data = None
                output_tokens, output_mask = self.tokenizers[embodiment][modality].compute_latent(input_data, x_mask[modality])
                out.append(output_tokens)
                out_mask.append(output_mask)
            else:
                if 'proprio' in modality or 'tactile' in modality:
                    input_data = (x[modality] * x_mask[modality]).unsqueeze(-2) # apply mask
                else:
                    input_data = x[modality]
                features = self.tokenizers[embodiment][modality](input_data)
                
                data_shape = features.shape
                data_horizon = data_shape[1]
                horizon = data_horizon
                
                pos_embd = get_sinusoid_encoding_table(horizon * int(np.prod(data_shape[2:-1])), data_shape[-1]).to(features.device)
                pos_embd = einops.repeat(pos_embd, 'one n d -> b one n d', b=data_shape[0])
                features = features + pos_embd.view(data_shape)
                output_tokens, output_mask = self.tokenizers[embodiment][modality].compute_latent(features, x_mask[modality])
                out.append(output_tokens)
                out_mask.append(output_mask)
        out_mask = torch.cat(out_mask, dim=1)
        return out, out_mask
    
    def forward_features(self, x:dict, embodiment:str, x_mask=None, return_raw_trunk=False):
        """
        Forward the input data through the transformer body
        """
        for modality in x.keys():
            image_bytes = 'image' in modality and x[modality].dtype == torch.uint8
            x[modality] = x[modality].to(torch.float32)
            if image_bytes:
                # A tensor divisor preserves the CPU FP32 normalization on CUDA.
                x[modality].div_(x[modality].new_tensor(255.0))
        x = self.preprocess_states(x, embodiment)
        feature_tokens, feature_mask = self.tokenize(x, embodiment, x_mask)
        feature_tokens = self.preprocess_tokens(feature_tokens, embodiment) # added pos_embd
        query_pos_embd = self.query_pos_table
        dummy_features_pos_embd = torch.zeros_like(feature_tokens)[0].to(feature_tokens.device)
        trunk_features = self.transformer_body(feature_tokens, feature_mask, query_pos_embd, dummy_features_pos_embd)[-1]
        output_features_dict = self.partition_trunk_tokens(trunk_features, embodiment)
        for modality in output_features_dict.keys():
            output_features_dict[modality] = self.postprocess_tokens(output_features_dict[modality])
        if return_raw_trunk:
            return output_features_dict, trunk_features
        return output_features_dict
    
    def compute_loss(self, batch):
        device = next(self.parameters()).device
        batch = dict_to_device(batch, device)
        self.train_mode = True
        loss_dict = dict()
        loss_dict['all_emb_loss'] = 0
        for emb in batch.keys():
            loss_dict[emb] = dict()
            loss_dict[emb]['loss'] = 0
            obs_emb, obs_mask_emb = batch[emb]['obs'], batch[emb]['obs_mask']
            has_dream = emb in self.dream_heads and 'dream' in batch[emb]
            features_dict_emb = self.forward_features(obs_emb, emb, obs_mask_emb) if not has_dream \
                else self.forward_features(obs_emb, emb, obs_mask_emb, return_raw_trunk=True)
            if has_dream:
                features_dict_emb, trunk_features_raw = features_dict_emb

            action_emb, action_mask_emb = batch[emb]['action'], batch[emb]['action_mask']
            is_pad_emb = batch[emb]['is_pad']

            chunk_ts_weights = {}
            for modality in action_emb.keys():
                head_cfg = self.embodiment_args_dict[emb]['action_head'].get(modality, {})
                if isinstance(head_cfg, dict):
                    nzw = head_cfg.get('nonzero_chunk_weight', None)
                    if nzw is not None and nzw > 1.0:
                        thresh = head_cfg.get('nonzero_chunk_threshold', 0.10)
                        active = (action_emb[modality].abs().sum(dim=-1) > thresh).float()
                        chunk_ts_weights[modality] = 1.0 + active * (nzw - 1.0)

            if emb in self.normalizers.keys():
                for modality in action_emb.keys():
                    action_emb[modality] = self.normalizers[emb][modality].normalize(action_emb[modality])
            
            for modality in [modality for modality in action_emb.keys() if modality in features_dict_emb.keys()]:
                loss_dict[emb][modality] = self.action_heads[emb][modality].compute_loss(features_dict_emb[modality], action_emb[modality], action_mask_emb[modality], is_pad_emb, first_action=None, timestep_weights=chunk_ts_weights.get(modality, None))
                w = self.embodiment_args_dict[emb]['action_head'][modality].get('loss_weight', 1.0)
                loss_dict[emb][modality] = loss_dict[emb][modality] * w
                loss_dict[emb]['loss'] += loss_dict[emb][modality]

            # dream head losses
            if has_dream:
                dream_emb = batch[emb]['dream']
                dream_mask_emb = batch[emb]['dream_mask']
                is_pad_dream = batch[emb]['is_pad_dream']
                if emb in self.dream_normalizers:
                    for key in dream_emb:
                        if key in self.dream_normalizers[emb]:
                            dream_emb[key] = self.dream_normalizers[emb][key].normalize(dream_emb[key])
                # encode tactile labels with EMA teacher, force labels stay as-is
                dream_labels = self.encode_dream_labels(dream_emb, emb)
                if not self.training:
                    for key, lab in dream_labels.items():
                        if 'tactile' in key and 'tactile_cap' not in key and lab.dim() == 3:
                            flat = lab[~is_pad_dream[:, :lab.shape[1]]]
                            # Sample std and pairwise cosine need at least two valid targets.
                            if flat.shape[0] < 2:
                                continue
                            flat_norm = F.normalize(flat, dim=-1)
                            sim_matrix = flat_norm @ flat_norm.T
                            n = sim_matrix.shape[0]
                            mask_diag = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
                            mean_sim = sim_matrix[mask_diag].mean()
                            loss_dict[emb][f'ema_cosine_sim_{key}'] = mean_sim.detach()
                            loss_dict[emb][f'ema_std_{key}'] = flat.std(dim=0).mean().detach()
                for modality in self.dream_heads[emb].keys():
                    if modality not in dream_labels:
                        continue
                    label = dream_labels[modality]
                    dream_raw = self.embodiment_args_dict[emb]['dream_head'][modality].get('dream_raw', False)
                    if 'tactile' in modality and 'tactile_cap' not in modality and not dream_raw:
                        pred = self.dream_heads[emb][modality](trunk_features_raw)
                        pred = pred.view(label.shape)
                        if hasattr(self.dream_heads[emb][modality], 'projector'):
                            pred = self.dream_heads[emb][modality].projector(pred)
                        T = label.shape[1]
                        pad = is_pad_dream[:, :T]
                        use_cosine = self.embodiment_args_dict[emb]['dream_head'][modality].get('dream_ema_cosine', False)
                        if use_cosine:
                            direction_loss = 1.0 - F.cosine_similarity(pred, label, dim=-1)
                            magnitude_loss = F.smooth_l1_loss(pred.norm(dim=-1), label.norm(dim=-1), reduction='none')
                            beta = self.embodiment_args_dict[emb]['dream_head'][modality].get('dream_mag_beta', 0.1)
                            per_step_loss = direction_loss + beta * magnitude_loss
                        else:
                            per_step_loss = F.smooth_l1_loss(pred, label, reduction='none').mean(dim=-1)
                        dream_loss = torch.sum(per_step_loss * ~pad) / torch.sum(~pad).clamp(min=1)
                    else:
                        mask = torch.ones(label.shape[0], label.shape[-1], device=label.device).bool()
                        dream_loss = self.dream_heads[emb][modality].compute_loss(
                            trunk_features_raw, label,
                            mask, is_pad_dream, first_action=None)
                    w = self.embodiment_args_dict[emb]['dream_head'][modality].get('loss_weight', 1.0)
                    loss_dict[emb][f'dream_{modality}'] = dream_loss * w
                    loss_dict[emb]['loss'] += loss_dict[emb][f'dream_{modality}']

            loss_dict['all_emb_loss'] += loss_dict[emb]['loss']
            
        return loss_dict
    
    def forward(self, obs, embodiment, obs_mask=None, act_mask=None, infer_dream=False):
        """
        Forward the input data through the transformer body and action head.
        If infer_dream=True, also run dream heads and return their predictions.
        """
        device = next(self.parameters()).device
        obs = dict_to_device(obs, device)
        obs_mask = dict_to_device(obs_mask, device)
        has_dream = infer_dream and embodiment in self.dream_heads
        if has_dream:
            trunk_features_dict, trunk_features_raw = self.forward_features(obs, embodiment, obs_mask, return_raw_trunk=True)
        else:
            trunk_features_dict = self.forward_features(obs, embodiment, obs_mask)
        actions_dict = dict()
        for modality in self.action_heads[embodiment].keys():
            action = self.action_heads[embodiment][modality](trunk_features_dict[modality])
            action = action.view(1, self.embodiment_args_dict[embodiment]['action_head'][modality]['action_horizon'], -1)
            actions_dict[modality] = self.normalizers[embodiment][modality].unnormalize(action) if embodiment in self.normalizers.keys() else action
        if has_dream:
            dream_dict = dict()
            for modality in self.dream_heads[embodiment].keys():
                pred = self.dream_heads[embodiment][modality](trunk_features_raw)
                horizon = self.embodiment_args_dict[embodiment]['dream_head'][modality]['action_horizon']
                pred = pred.view(1, horizon, -1)
                if 'tactile' in modality and 'tactile_cap' not in modality and hasattr(self.dream_heads[embodiment][modality], 'projector'):
                    pred = self.dream_heads[embodiment][modality].projector(pred)
                dream_dict[modality] = pred
                if 'tactile' not in modality and embodiment in self.dream_normalizers:
                    if modality in self.dream_normalizers[embodiment]:
                        dream_dict[modality] = self.dream_normalizers[embodiment][modality].unnormalize(dream_dict[modality])
            return actions_dict, dream_dict
        return actions_dict
            
    def preprocess_tokens(self, features:List[torch.Tensor], embodiment:str):
        """
        Preprocess the tokenized data for the transformer
        """
        tokens = torch.cat(features, axis=-2)
        pos_embs = self.get_pos_embd(tokens)
        tokens = tokens + pos_embs
        return tokens

    def postprocess_tokens(self, tokens):
        """
        Postprocess the tokenized data after the transformer
        """
        if self.token_postprocessing == "mean":
            return tokens.mean(dim=1)
        elif self.token_postprocessing == "cls":
            return tokens[:, 0, :]
        elif self.token_postprocessing == "attentive":
            raise NotImplementedError
        elif self.token_postprocessing == "none":
            return tokens
    
    def preprocess_states(self, data:dict, embodiment:str):
        """
        Preprocess the proprioceptive data (tactile is kept as raw [0,1])
        """
        if self.embodiment_args_dict['normalize_state']:
            for modality in data.keys():
                if 'proprio' in modality:
                    data[modality] = self.normalizers[embodiment][modality].normalize(data[modality])
        
        return data
    
    def get_pos_embd(self, tokens):
        """
        Get the positional embedding for the tokens
        """
        token_len = tokens.shape[1]
        pos_embd = get_sinusoid_encoding_table(token_len, tokens.shape[-1]).to(tokens.device)
        return pos_embd
    
    def partition_trunk_tokens(self, tokens, embodiment:str):
        """
        Partition the tokens for the action head
        """
        modality_tokens = dict()
        for modality in self.query_len:
            modality_tokens[modality] = tokens[:, :self.query_len[modality], :]
            tokens = tokens[:, self.query_len[modality]:, :]
        return modality_tokens


def _concat_camera_features(features):
    """Keep the existing token order when camera feature heights match."""
    if len({feature.shape[2] for feature in features}) > 1:
        features = [feature.flatten(2).unsqueeze(2) for feature in features]
    return torch.cat(features, dim=3)


class DETRVAE_Decoder(nn.Module):
    """Non-autoregressive decoder-only ACT model."""
    def __init__(self, backbones, transformer_decoder, state_dim, num_queries, camera_names, action_dim,
                 feature_loss=False, backbone_map=None, tactile_config=None, proprio_dim=None):
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.cam_num = len(camera_names)
        self.transformer_decoder = transformer_decoder
        self.state_dim, self.action_dim = state_dim, action_dim
        self.backbone_map = backbone_map
        hidden_dim = transformer_decoder.d_model
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.tactile_config = tactile_config
        if tactile_config is not None:
            self.proprio_dim = proprio_dim
            self.tactile_dim = tactile_config['tactile_dim']
            self.num_tactile_tokens = tactile_config['num_hands']
            enc_out = tactile_config['encoder_output_dim']
            self.tactile_encoder = HandPatchTactileEncoder(output_dim=enc_out)
            self.tactile_proj = nn.Linear(enc_out, hidden_dim)
            self.tactile_pos_embed = nn.Embedding(self.num_tactile_tokens, hidden_dim)
            proj_input_dim = proprio_dim
        else:
            self.proprio_dim = state_dim
            self.num_tactile_tokens = 0
            proj_input_dim = state_dim

        self.proprio_head = nn.Linear(hidden_dim, self.proprio_dim)

        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(proj_input_dim, hidden_dim)
        else:
            self.input_proj_robot_state = nn.Linear(proj_input_dim, hidden_dim)
            self.input_proj_env_state = nn.Linear(7, hidden_dim)
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None
        # encoder extra parameters
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq
        self.additional_pos_embed = nn.Embedding(1, hidden_dim) # learned position embedding for proprio and latent
        self.feature_loss = feature_loss
    
    def forward(self, qpos, image):
        if self.feature_loss:
            if isinstance(image, dict):
                # Training supplies current/future views; rollout supplies current only.
                image_future = {name: frames[:, 1] for name, frames in image.items()
                                if frames.ndim == 5}
                image = {name: frames[:, 0] if frames.ndim == 5 else frames
                         for name, frames in image.items()}
            else:
                image_future = image[:,len(self.camera_names):].clone()
                image = image[:,:len(self.camera_names)].clone()

        all_cam_features = []
        all_cam_pos = []

        if isinstance(image, dict):
            if self.feature_loss and self.training:
                all_cam_features_future = []
            for cam_id, cam_name in enumerate(self.camera_names):
                bb_id = self.backbone_map[cam_id] if self.backbone_map is not None else (
                    cam_id if len(self.backbones) > 1 else 0
                )
                features, pos = self.backbones[bb_id](image[cam_name])
                all_cam_features.append(self.input_proj(features[0]))
                all_cam_pos.append(pos[0])
                if self.feature_loss and self.training:
                    features_f, _ = self.backbones[bb_id](image_future[cam_name])
                    all_cam_features_future.append(self.input_proj(features_f[0]))
        elif self.backbone_map is not None:
            if self.feature_loss and self.training:
                all_cam_features_future = []
            for cam_id, _ in enumerate(self.camera_names):
                bb_id = self.backbone_map[cam_id]
                features, pos = self.backbones[bb_id](image[:, cam_id])
                features = features[0]
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
                if self.feature_loss and self.training:
                    features_f, _ = self.backbones[bb_id](image_future[:, cam_id])
                    all_cam_features_future.append(self.input_proj(features_f[0]))
        elif len(self.backbones)>1:
            # Image observation features and position embeddings
            for cam_id, _ in enumerate(self.camera_names):
                features, pos = self.backbones[cam_id](image[:, cam_id])
                features = features[0] # take the last layer feature
                pos = pos[0]
                all_cam_features.append(self.input_proj(features))
                all_cam_pos.append(pos)
                # all_cam_vis.append(vis)
        else:
            if self.feature_loss and self.training:
                all_cam_features_future = []
                bs,_,_,h,w = image.shape
                image_total = torch.cat([image, image_future], axis=0) #cat along the batch dimension
                bs_t,k,c,h_t,w_t = image_total.shape
                features, pos = self.backbones[0](image_total.reshape([-1,c,image_total.shape[-2],image_total.shape[-1]]))
                project_feature = self.input_proj(features[0])
                project_feature = project_feature.reshape([bs_t, self.cam_num, project_feature.shape[1],project_feature.shape[2],project_feature.shape[3]])
                for i in range(self.cam_num):
                    all_cam_features.append(project_feature[:bs,i,:])
                    all_cam_pos.append(pos[0])
                    all_cam_features_future.append(project_feature[bs:,i,:])
                    # all_cam_vis.append(vis)
            else:
                bs,_,c,h,w = image.shape
                features, pos = self.backbones[0](image.reshape([-1,c,h,w]))
                project_feature = self.input_proj(features[0]) 
                project_feature = project_feature.reshape([bs, self.cam_num,project_feature.shape[1],project_feature.shape[2],project_feature.shape[3]])
                for i in range(self.cam_num):
                    all_cam_features.append(project_feature[:,i,:])
                    all_cam_pos.append(pos[0])
                    # all_cam_vis.append(vis)
        # proprioception and tactile features
        if self.tactile_config is not None:
            proprio = qpos[:, :self.proprio_dim]
            tactile_raw = qpos[:, self.proprio_dim:]
            bs = proprio.shape[0]
            tactile_tokens_list = []
            for i in range(self.num_tactile_tokens):
                t = tactile_raw[:, i * self.tactile_dim:(i + 1) * self.tactile_dim]
                t_feat = self.tactile_proj(self.tactile_encoder(t))
                tactile_tokens_list.append(t_feat)
            extra_tokens = torch.stack(tactile_tokens_list, dim=0)  # (num_hands, B, hidden)
            extra_pos = self.tactile_pos_embed.weight.unsqueeze(1).repeat(1, bs, 1)  # (num_hands, B, hidden)
            proprio_input = self.input_proj_robot_state(proprio)
        else:
            extra_tokens = None
            extra_pos = None
            proprio_input = self.input_proj_robot_state(qpos)
        # fold camera dimension into width dimension
        src = _concat_camera_features(all_cam_features)
        pos = _concat_camera_features(all_cam_pos)
        hs = self.transformer_decoder(src, self.query_embed.weight, proprio_input=proprio_input,
                                      pos_embed=pos, additional_pos_embed=self.additional_pos_embed.weight,
                                      extra_tokens=extra_tokens, extra_pos_embed=extra_pos)
        hs_action = hs[:,-1*self.num_queries:,:].clone()
        hs_img = hs[:,1:-(self.num_queries + self.num_tactile_tokens),:].clone() if self.num_tactile_tokens > 0 else hs[:,1:-1*self.num_queries,:].clone()
        hs_proprio = hs[:,[0],:].clone()
        a_hat = self.action_head(hs_action)
        a_proprio = self.proprio_head(hs_proprio) #proprio head
        if self.feature_loss and self.training:
            # proprioception features
            src_future = _concat_camera_features(all_cam_features_future)
            src_future = src_future.flatten(2).permute(2, 0, 1).transpose(1, 0) # B, 12*26, 512
            hs_img = {'hs_img': hs_img, 'src_future': src_future}
        return a_hat, a_proprio, hs_img
    
 
class DETRVAE(nn.Module):
    """ This is the DETR module that performs object detection """
    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names, vq, vq_class, vq_dim, action_dim,
                 backbone_map=None):
        """ Initializes the model.
        Parameters:
            backbones: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            state_dim: robot state dimension of the environment
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.backbone_map = backbone_map
        if self.backbone_map is not None:
            if len(self.backbone_map) != len(self.camera_names):
                raise ValueError(
                    f"backbone_map has {len(self.backbone_map)} entries for "
                    f"{len(self.camera_names)} cameras"
                )
            if not self.backbone_map or min(self.backbone_map) < 0 or max(self.backbone_map) >= len(backbones):
                raise ValueError(
                    f"backbone_map {self.backbone_map} is invalid for {len(backbones)} backbones"
                )
        self.transformer = transformer
        self.encoder = encoder
        self.vq, self.vq_class, self.vq_dim = vq, vq_class, vq_dim
        self.state_dim, self.action_dim = state_dim, action_dim
        hidden_dim = transformer.d_model
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)
        else:
            # input_dim = 14 + 7 # robot_state + env_state
            self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)
            self.input_proj_env_state = nn.Linear(7, hidden_dim)
            self.pos = torch.nn.Embedding(2, hidden_dim)
            self.backbones = None

        # encoder extra parameters
        self.latent_dim = 32 # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim) # extra cls token embedding
        self.encoder_action_proj = nn.Linear(action_dim, hidden_dim) # project action to embedding
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)  # project qpos to embedding

        print(f'Use VQ: {self.vq}, {self.vq_class}, {self.vq_dim}')
        if self.vq:
            self.latent_proj = nn.Linear(hidden_dim, self.vq_class * self.vq_dim)
        else:
            self.latent_proj = nn.Linear(hidden_dim, self.latent_dim*2) # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1+1+num_queries, hidden_dim)) # [CLS], qpos, a_seq

        # decoder extra parameters
        if self.vq:
            self.latent_out_proj = nn.Linear(self.vq_class * self.vq_dim, hidden_dim)
        else:
            self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim) # project latent sample to embedding
        self.additional_pos_embed = nn.Embedding(2, hidden_dim) # learned position embedding for proprio and latent


    def encode(self, qpos, actions=None, is_pad=None, vq_sample=None):
        bs, _ = qpos.shape
        if self.encoder is None:
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
            latent_input = self.latent_out_proj(latent_sample)
            probs = binaries = mu = logvar = None
        else:
            # cvae encoder
            is_training = actions is not None # train or val
            ### Obtain latent z from action sequence
            if is_training:
                # project action sequence to embedding dim, and concat with a CLS token
                action_embed = self.encoder_action_proj(actions) # (bs, seq, hidden_dim)
                qpos_embed = self.encoder_joint_proj(qpos)  # (bs, hidden_dim)
                qpos_embed = torch.unsqueeze(qpos_embed, axis=1)  # (bs, 1, hidden_dim)
                cls_embed = self.cls_embed.weight # (1, hidden_dim)
                cls_embed = torch.unsqueeze(cls_embed, axis=0).repeat(bs, 1, 1) # (bs, 1, hidden_dim)
                encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1) # (bs, seq+1, hidden_dim)
                encoder_input = encoder_input.permute(1, 0, 2) # (seq+1, bs, hidden_dim)
                # do not mask cls token
                cls_joint_is_pad = torch.full((bs, 2), False).to(qpos.device) # False: not a padding
                is_pad = torch.cat([cls_joint_is_pad, is_pad], axis=1)  # (bs, seq+1)
                # obtain position embedding
                pos_embed = self.pos_table.clone().detach()
                pos_embed = pos_embed.permute(1, 0, 2)  # (seq+1, 1, hidden_dim)
                # query model
                encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad)
                encoder_output = encoder_output[0] # take cls output only
                latent_info = self.latent_proj(encoder_output)
                
                if self.vq:
                    logits = latent_info.reshape([*latent_info.shape[:-1], self.vq_class, self.vq_dim])
                    probs = torch.softmax(logits, dim=-1)
                    binaries = F.one_hot(torch.multinomial(probs.view(-1, self.vq_dim), 1).squeeze(-1), self.vq_dim).view(-1, self.vq_class, self.vq_dim).float()
                    binaries_flat = binaries.view(-1, self.vq_class * self.vq_dim)
                    probs_flat = probs.view(-1, self.vq_class * self.vq_dim)
                    straigt_through = binaries_flat - probs_flat.detach() + probs_flat
                    latent_input = self.latent_out_proj(straigt_through)
                    mu = logvar = None
                else:
                    probs = binaries = None
                    mu = latent_info[:, :self.latent_dim]
                    logvar = latent_info[:, self.latent_dim:]
                    latent_sample = reparametrize(mu, logvar)
                    latent_input = self.latent_out_proj(latent_sample)

            else:
                mu = logvar = binaries = probs = None
                if self.vq:
                    latent_input = self.latent_out_proj(vq_sample.view(-1, self.vq_class * self.vq_dim))
                else:
                    latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32).to(qpos.device)
                    latent_input = self.latent_out_proj(latent_sample)

        return latent_input, probs, binaries, mu, logvar

    def forward(self, qpos, image, env_state, actions=None, is_pad=None, vq_sample=None):
        """
        qpos: batch, qpos_dim
        image: batch, num_cam, channel, height, width
        env_state: None
        actions: batch, seq, action_dim
        """
        latent_input, probs, binaries, mu, logvar = self.encode(qpos, actions, is_pad, vq_sample)
        # cvae decoder
        # t = time.time()
        if self.backbones is not None:
            if isinstance(image, dict):
                all_cam_features = []
                all_cam_pos = []
                for cam_id, cam_name in enumerate(self.camera_names):
                    backbone_id = self.backbone_map[cam_id] if self.backbone_map is not None else (
                        cam_id if len(self.backbones) > 1 else 0
                    )
                    camera_image = image[cam_name]
                    if camera_image.ndim == 5:
                        camera_image = camera_image[:, 0]
                    features, pos = self.backbones[backbone_id](camera_image)
                    all_cam_features.append(self.input_proj(features[0]))
                    all_cam_pos.append(pos[0])
            elif self.backbone_map is not None:
                all_cam_features = []
                all_cam_pos = []
                for cam_id, _ in enumerate(self.camera_names):
                    backbone_id = self.backbone_map[cam_id]
                    features, pos = self.backbones[backbone_id](image[:, cam_id])
                    features = features[0]
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
            elif len(self.backbones)>1:
                # Image observation features and position embeddings
                all_cam_features = []
                all_cam_pos = []
                for cam_id, cam_name in enumerate(self.camera_names):
                    features, pos = self.backbones[cam_id](image[:, cam_id])
                    features = features[0] # take the last layer feature
                    pos = pos[0]
                    all_cam_features.append(self.input_proj(features))
                    all_cam_pos.append(pos)
            else:
                all_cam_features = []
                all_cam_pos = []
                bs,k,c,h,w = image.shape
                image = image[:, :len(self.camera_names)] # exclude future images
                features, pos = self.backbones[0](image.reshape([-1, c, h, w]))
                project_feature = self.input_proj(features[0])
                project_feature = project_feature.reshape([bs, -1,project_feature.shape[1],project_feature.shape[2],project_feature.shape[3]])
                for cam_id in range(project_feature.shape[1]):
                    all_cam_features.append(project_feature[:,cam_id,:])
                    all_cam_pos.append(pos[0])
            # print(f'backbone time: {time.time()-t}')
            # proprioception features
            proprio_input = self.input_proj_robot_state(qpos)
            
            # fold camera dimension into width dimension
            src = _concat_camera_features(all_cam_features)
            pos = _concat_camera_features(all_cam_pos)
            hs = self.transformer(src, None, self.query_embed.weight, pos, latent_input, proprio_input, self.additional_pos_embed.weight)[0]
        else:
            qpos = self.input_proj_robot_state(qpos)
            env_state = self.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos, env_state], axis=1) # seq length = 2
            hs = self.transformer(transformer_input, None, self.query_embed.weight, self.pos.weight)[-1]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        return a_hat, is_pad_hat, [mu, logvar], probs, binaries


def build_encoder(args):
    d_model = args.hidden_dim # 256
    dropout = args.dropout # 0.1
    nhead = args.nheads # 8
    dim_feedforward = args.dim_feedforward # 2048
    num_encoder_layers = args.enc_layers # 4 # TODO shared with VAE decoder
    normalize_before = args.pre_norm # False
    activation = "relu"

    encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                            dropout, activation, normalize_before)
    encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
    encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

    return encoder


def build(args):
    state_dim = args.state_dim # TODO hardcode

    # From state
    # backbone = None # from state for now, no need for conv nets
    # From image
    backbones = []
    backbone_map = getattr(args, 'backbone_map', None)
    if backbone_map is not None:
        num_backbones = max(backbone_map) + 1
        for _ in range(num_backbones):
            backbones.append(build_backbone(args))
    elif args.same_backbones:
        backbone = build_backbone(args)
        backbones = [backbone]
    else:
        for _ in args.camera_names:
            backbone = build_backbone(args)
            backbones.append(backbone)
        
    if args.no_vae_encoder:
        encoder = None
    else:
        encoder = build_encoder(args)

    if args.model_type=="ACT":
        transformer = build_transformer(args)
        model = DETRVAE(
            backbones,
            transformer,
            encoder,
            state_dim=state_dim,
            num_queries=args.num_queries,
            camera_names=args.camera_names,
            vq=args.vq,
            vq_class=args.vq_class,
            vq_dim=args.vq_dim,
            action_dim=args.action_dim,
            backbone_map=backbone_map,
        )
    elif args.model_type=="HIT":
        transformer_decoder = build_transformer_decoder(args)

        model = DETRVAE_Decoder(
            backbones,
            transformer_decoder,
            state_dim=state_dim,
            num_queries=args.num_queries,
            camera_names=args.camera_names,
            action_dim=args.action_dim,
            feature_loss= args.feature_loss if hasattr(args, 'feature_loss') else False,
            backbone_map=backbone_map,
            tactile_config=getattr(args, 'tactile_config', None),
            proprio_dim=getattr(args, 'proprio_dim', None),
        )
    
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters/1e6,))

    return model


def build_cross(args):
    model = CrossTransformer(
        embodiment_args_dict=args.embodiment_args_dict,
        transformer_args=args.transformer_args,
        norm_stats=args.norm_stats,
    )
    
    return model
```
- `external/humanoid-touch-dream/htd_policy/detr/models/__init__.py`
```python
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
from .detr_vae import build as build_vae
from .detr_vae import build_cross as build_cross


def build_ACT_model(args):
    return build_vae(args)


def build_MXT_model(args):
    return build_cross(args)

```
- `external/humanoid-touch-dream/htd_policy/detr/main.py`
```python
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import argparse

import torch
from .models import build_ACT_model, build_MXT_model

def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--lr', default=1e-4, type=float) # will be overridden
    parser.add_argument('--lr_backbone', default=1e-5, type=float) # will be overridden
    parser.add_argument('--weight_decay', default=1e-4, type=float)

    # Model parameters
    # * Backbone
    parser.add_argument('--backbone', default='resnet18', type=str, # will be overridden
                        help="Name of the convolutional backbone to use")
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")
    parser.add_argument('--camera_names', default=[], type=list, # will be overridden
                        help="A list of camera names")

    # * Transformer
    parser.add_argument('--enc_layers', default=4, type=int, # will be overridden
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers', default=6, type=int, # will be overridden
                        help="Number of decoding layers in the transformer")
    parser.add_argument('--dim_feedforward', default=2048, type=int, # will be overridden
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--hidden_dim', default=256, type=int, # will be overridden
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--nheads', default=8, type=int, # will be overridden
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--num_queries', default=400, type=int, # will be overridden
                        help="Number of query slots")
    parser.add_argument('--pre_norm', action='store_true')

    # * Segmentation
    parser.add_argument('--masks', action='store_true',
                        help="Train segmentation head if the flag is provided")

    # ACT latent encoder
    parser.add_argument('--vq_class', action='store', type=int, help='vq_class', required=False)
    parser.add_argument('--vq_dim', action='store', type=int, help='vq_dim', required=False)
    parser.add_argument('--action_dim', action='store', type=int, required=False)
    parser.add_argument('--no_vae_encoder', action='store_true')
    parser.add_argument(
        '--no_encoder',
        dest='no_vae_encoder',
        action='store_true',
        help=argparse.SUPPRESS,
    )
    # Policy transformer
    parser.add_argument('--model_type', action='store', type=str, default="HIT" ,help='model_type', required=False)
    parser.add_argument('--context_len', action='store', type=int, default=481, help='context_len', required=False)
    parser.add_argument('--use_pos_embd_image', action='store', type=int, default=0, required=False)
    parser.add_argument('--use_pos_embd_action', action='store', type=int, default=0, required=False)

    parser.add_argument('--self_attention', action='store', type=int, default=1, required=False)
    parser.add_argument('--same_backbones', action='store_true')

    # MXT optimizer groups
    parser.add_argument('--lr_tokenizer', type=float, required=False) # will be overridden
    parser.add_argument('--lr_action_head', type=float, required=False) # will be overridden
    parser.add_argument('--lr_dream_head', type=float, default=1e-6) # will be overridden
    parser.add_argument('--lr_trunk', type=float, required=False) # will be overridden
    return parser


def _normalize_act_encoder_flag(args_override):
    normalized = dict(args_override)
    legacy_value = normalized.pop('no_encoder', None)
    if legacy_value is not None:
        current_value = normalized.get('no_vae_encoder')
        if current_value is not None and bool(current_value) != bool(legacy_value):
            raise ValueError('no_encoder and no_vae_encoder disagree')
        normalized['no_vae_encoder'] = bool(legacy_value)
    return normalized


def build_ACT_model_and_optimizer(args_override):
    print("ARGS_OVERRIDE:", args_override)
    print("===========Building ACT model and optimizer===========")
    parser = argparse.ArgumentParser('DETR training and evaluation script', parents=[get_args_parser()])
    # Library builders use explicit configuration, independent of caller argv.
    args = parser.parse_args([])
    for k, v in _normalize_act_encoder_flag(args_override).items():
        print(f"Setting {k} to {v}")
        try:
            setattr(args, k, v)
        except:
            print(f"Error setting {k} to {v}")

    model = build_ACT_model(args)
    model.cuda()

    param_dicts = [
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr,
                                  weight_decay=args.weight_decay)

    return model, optimizer


def build_MXT_model_and_optimizer(args_override):
    parser = argparse.ArgumentParser('DETR training and evaluation script', parents=[get_args_parser()])
    # This is a library builder: only its explicit configuration may override
    # defaults. Reading the caller's argv made inference and embedded training
    # depend on unrelated process flags.
    args = parser.parse_args([])
    
    for k, v in args_override.items():
        setattr(args, k, v)
        
    model = build_MXT_model(args)
    model.cuda()
    
    param_dicts = [
        # {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        # {
        #     "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
        #     "lr": args.lr_backbone,
        # }
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "tokenizers" in n and "human" in n],
         "lr": args.lr_tokenizer},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "tokenizers" in n and "locoman" in n],
         "lr": args.lr_tokenizer},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "tokenizers" in n and "xarm7_leap" in n],
         "lr": args.lr_tokenizer},
         {"params": [p for n, p in model.named_parameters() if p.requires_grad and "tokenizers" in n and "g1_inspire_wb" in n],
         "lr": args.lr_tokenizer},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "action_heads" in n and "human" in n],
         "lr": args.lr_action_head},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "action_heads" in n and "locoman" in n],
         "lr": args.lr_action_head},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "action_heads" in n and "xarm7_leap" in n],
         "lr": args.lr_action_head},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "action_heads" in n and "g1_inspire_wb" in n],
         "lr": args.lr_action_head},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "dream_heads" in n],
         "lr": args.lr_dream_head},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "transformer_body" in n],
         "lr": args.lr_trunk},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "tokenizers" not in n and "action_heads" not in n and "dream_heads" not in n and "transformer_body" not in n],
         "lr": args.lr}
    ]
    
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    
    return model, optimizer
```

- `external/humanoid-touch-dream/htd_policy/policy.py`
```python
import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms
import torch
from detr.main import build_ACT_model_and_optimizer, build_MXT_model_and_optimizer

from collections import OrderedDict

def make_policy(policy_class, policy_config):
    if policy_class == 'ACT':
        policy = ACTPolicy(policy_config)
    elif policy_class == 'HIT':
        policy = HITPolicy(policy_config)
    elif policy_class == 'MXT':
        policy = MXTPolicy(policy_config)
    else:
        raise NotImplementedError
    return policy

def make_optimizer(policy_class, policy):
    if policy_class == 'ACT':
        optimizer = policy.configure_optimizers()
    elif policy_class == 'HIT':
        optimizer = policy.configure_optimizers()
    elif policy_class == 'MXT':
        optimizer = policy.configure_optimizers()
    else:
        raise NotImplementedError
    return optimizer


def _normalize_camera_images(image):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    if isinstance(image, dict):
        return {name: normalize(frames) for name, frames in image.items()}
    return normalize(image)


class HITPolicy(nn.Module):
    """Non-autoregressive decoder-only ACT policy."""

    def __init__(self, args_override):
        super().__init__()
        args_override['model_type'] = "HIT"
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model
        self.optimizer = optimizer
        self.feature_loss_weight = args_override['feature_loss_weight'] if 'feature_loss_weight' in args_override else 0.0
        try:
            self.state_idx = args_override['state_idx']
            self.action_idx = args_override['action_idx']
        except:
            self.state_idx = None
            self.action_idx = None
        self.precomputed_features = args_override['precomputed_features']
    
    def __call__(self, qpos, image, actions=None, is_pad=None, action_masks=None):
        if self.state_idx is not None:
            qpos = qpos[:, self.state_idx]
        if self.action_idx is not None and actions is not None:
            actions = actions[:, :, self.action_idx]
        
        if not self.precomputed_features:
            image = _normalize_camera_images(image)
        if actions is not None: # training/validation time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            loss_dict = dict()
            a_hat, _, hs_img_dict = self.model(qpos, image)
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            all_l1 = all_l1 * action_masks.unsqueeze(1)
            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).sum() / (~is_pad).sum()
            loss_dict['l1'] = l1
            if self.model.feature_loss and self.model.training:
                loss_dict['feature_loss'] = F.mse_loss(hs_img_dict['hs_img'], hs_img_dict['src_future']).mean()
                loss_dict['loss'] = loss_dict['l1'] + self.feature_loss_weight*loss_dict['feature_loss']
            else:
                loss_dict['loss'] = loss_dict['l1']
            return loss_dict
        else: # inference time
            a_hat, _, _ = self.model(qpos, image) # no action, sample from prior
            return a_hat

    def forward_inf(self, qpos, image):
        if self.state_idx is not None:
            qpos = qpos[:, self.state_idx]
        
        image = _normalize_camera_images(image)
        a_hat, _, _ = self.model(qpos, image) # no action, sample from prior
        return a_hat
        
    def configure_optimizers(self):
        return self.optimizer   
        
    def serialize(self):
        return self.state_dict()

    def deserialize(self, model_dict):
        return self.load_state_dict(model_dict)


class ACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        args_override['model_type'] = "ACT"
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.vq = args_override['vq']
        print(f'KL Weight {self.kl_weight}')
        try:
            self.state_idx = args_override['state_idx']
            self.action_idx = args_override['action_idx']
        except:
            self.state_idx = None
            self.action_idx = None
        self.precomputed_features = args_override['precomputed_features']
    

    def __call__(self, qpos, image, actions=None, is_pad=None, action_masks=None, vq_sample=None):
        if self.state_idx is not None:
            qpos = qpos[:, self.state_idx]
        if self.action_idx is not None and actions is not None:
            actions = actions[:, :, self.action_idx]
            
        env_state = None
        if not self.precomputed_features:
            image = _normalize_camera_images(image)
        if actions is not None: # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            loss_dict = dict()
            a_hat, is_pad_hat, (mu, logvar), probs, binaries = self.model(qpos, image, env_state, actions, is_pad, vq_sample)
            if self.vq or self.model.encoder is None:
                total_kld = [torch.tensor(0.0)]
            else:
                total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            if self.vq:
                loss_dict['vq_discrepancy'] = F.l1_loss(probs, binaries, reduction='mean')
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            all_l1 = all_l1 * action_masks.unsqueeze(1)
            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).sum() / (~is_pad).sum()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight
            return loss_dict
        else: # inference time
            a_hat, _, (_, _), _, _ = self.model(qpos, image, env_state, vq_sample=vq_sample) # no action, sample from prior
            return a_hat

    def forward_inf(self, qpos, image):
        if self.state_idx is not None:
            qpos = qpos[:, self.state_idx]
        env_state = None
        image = _normalize_camera_images(image)
        a_hat, _, (_, _), _, _ = self.model(qpos, image, env_state, vq_sample=None) # no action, sample from prior
        return a_hat
        
    def configure_optimizers(self):
        return self.optimizer

    @torch.no_grad()
    def vq_encode(self, qpos, actions, is_pad):
        actions = actions[:, :self.model.num_queries]
        is_pad = is_pad[:, :self.model.num_queries]

        _, _, binaries, _, _ = self.model.encode(qpos, actions, is_pad)

        return binaries
        
    def serialize(self):
        return self.state_dict()

    def deserialize(self, model_dict):
        return self.load_state_dict(model_dict)


def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld
    
    
class MXTPolicy(nn.Module):
    _CHECKPOINT_COMPONENTS = OrderedDict((
        ('tokenizers', 'tokenizers'),
        ('action_heads', 'action_heads'),
        ('dream_heads', 'dream_heads'),
        ('ema_teachers', 'ema_teachers'),
        ('dream_normalizers', 'dream_normalizers'),
    ))

    def __init__(self, args_override):
        super().__init__()
        args_override['model_type'] = "mxt"
        model, optimizer = build_MXT_model_and_optimizer(args_override)
        self.model = model
        self.optimizer = optimizer
        self.share_cross_attn = args_override['share_cross_attn']
        
    def forward(self, data, embodiment, obs_mask=None, act_mask=None, infer_dream=False):
        return self.model(data, embodiment, obs_mask, act_mask, infer_dream=infer_dream)
    
    def compute_loss(self, batch):
        return self.model.compute_loss(batch)

    def post_step(self):
        """Called after optimizer.step() to update EMA teacher parameters."""
        self.model.update_ema()

    def configure_optimizers(self):
        return self.optimizer
    
    def serialize(self):
        tokenizers = self.model.tokenizers
        tokenizer_keys = list(tokenizers.keys())
        tokenizer_state_dicts = {key: tokenizers[key].state_dict() for key in tokenizer_keys}
        trunk_state_dict = self.model.transformer_body.state_dict()
        action_heads = self.model.action_heads
        action_head_keys = list(action_heads.keys())
        action_head_state_dicts = {key: action_heads[key].state_dict() for key in action_head_keys}
        result = {
            'tokenizers': tokenizer_state_dicts,
            'trunk': trunk_state_dict,
            'action_heads': action_head_state_dicts,
        }
        if self.model.dream_heads:
            dream_heads = self.model.dream_heads
            result['dream_heads'] = {key: dream_heads[key].state_dict() for key in dream_heads.keys()}
        if self.model.ema_teachers:
            ema_teachers = self.model.ema_teachers
            result['ema_teachers'] = {key: ema_teachers[key].state_dict() for key in ema_teachers.keys()}
        if self.model.dream_normalizers:
            dream_normalizers = self.model.dream_normalizers
            result['dream_normalizers'] = {key: dream_normalizers[key].state_dict() for key in dream_normalizers.keys()}
        return result
    
    def _checkpoint_module_dicts(self):
        result = OrderedDict()
        for checkpoint_key, attribute_name in self._CHECKPOINT_COMPONENTS.items():
            modules = getattr(self.model, attribute_name, None)
            if modules is not None:
                result[checkpoint_key] = modules
        return result

    @staticmethod
    def _state_dict_errors(module, checkpoint_state, label, *, require_dtype=True):
        if not isinstance(checkpoint_state, dict):
            return [f"{label} must be a state-dict mapping, got {type(checkpoint_state).__name__}"]
        expected_state = module.state_dict()
        expected_keys = set(expected_state.keys())
        checkpoint_keys = set(checkpoint_state.keys())
        errors = []
        missing = sorted(expected_keys - checkpoint_keys)
        unexpected = sorted(checkpoint_keys - expected_keys)
        if missing:
            errors.append(f"{label} missing parameter keys: {missing}")
        if unexpected:
            errors.append(f"{label} has unexpected parameter keys: {unexpected}")
        value_mismatches = []
        for key in sorted(expected_keys & checkpoint_keys):
            expected_value = expected_state[key]
            checkpoint_value = checkpoint_state[key]
            if isinstance(expected_value, torch.Tensor) and not isinstance(checkpoint_value, torch.Tensor):
                value_mismatches.append(
                    f"{key}: expected Tensor, "
                    f"got {type(checkpoint_value).__name__}"
                )
            elif isinstance(expected_value, torch.Tensor):
                if tuple(expected_value.shape) != tuple(checkpoint_value.shape):
                    value_mismatches.append(
                        f"{key}: expected shape {tuple(expected_value.shape)}, "
                        f"got {tuple(checkpoint_value.shape)}"
                    )
                if require_dtype and expected_value.dtype != checkpoint_value.dtype:
                    value_mismatches.append(
                        f"{key}: expected dtype {expected_value.dtype}, "
                        f"got {checkpoint_value.dtype}"
                    )
                if checkpoint_value.is_meta:
                    value_mismatches.append(f"{key}: checkpoint tensor is on the meta device")
                if checkpoint_value.layout != torch.strided:
                    value_mismatches.append(
                        f"{key}: expected strided tensor layout, "
                        f"got {checkpoint_value.layout}"
                    )
            elif type(expected_value) is not type(checkpoint_value):
                value_mismatches.append(
                    f"{key}: expected {type(expected_value).__name__}, "
                    f"got {type(checkpoint_value).__name__}"
                )
        if value_mismatches:
            errors.append(f"{label} has value mismatches: {value_mismatches}")
        return errors

    def _strict_checkpoint_errors(self, model_dicts, module_dicts):
        if not isinstance(model_dicts, dict):
            return [f"checkpoint must be a mapping, got {type(model_dicts).__name__}"]

        expected_top_level = {'tokenizers', 'trunk', 'action_heads'}
        expected_top_level.update(
            key for key, modules in module_dicts.items()
            if key not in {'tokenizers', 'action_heads'} and len(modules) > 0
        )
        checkpoint_top_level = set(model_dicts.keys())
        errors = []
        missing_top_level = sorted(expected_top_level - checkpoint_top_level)
        unexpected_top_level = sorted(checkpoint_top_level - expected_top_level)
        if missing_top_level:
            errors.append(f"missing top-level component keys: {missing_top_level}")
        if unexpected_top_level:
            errors.append(f"unexpected top-level component keys: {unexpected_top_level}")

        if 'trunk' in model_dicts:
            errors.extend(self._state_dict_errors(
                self.model.transformer_body, model_dicts['trunk'], 'trunk'))

        for component, modules in module_dicts.items():
            if component not in expected_top_level or component not in model_dicts:
                continue
            checkpoint_modules = model_dicts[component]
            if not isinstance(checkpoint_modules, dict):
                errors.append(
                    f"{component} must map embodiment keys to state dicts, "
                    f"got {type(checkpoint_modules).__name__}"
                )
                continue
            expected_keys = set(modules.keys())
            checkpoint_keys = set(checkpoint_modules.keys())
            missing = sorted(expected_keys - checkpoint_keys)
            unexpected = sorted(checkpoint_keys - expected_keys)
            if missing:
                errors.append(f"{component} missing embodiment keys: {missing}")
            if unexpected:
                errors.append(f"{component} has unexpected embodiment keys: {unexpected}")
            for key in sorted(expected_keys & checkpoint_keys):
                errors.extend(self._state_dict_errors(
                    modules[key], checkpoint_modules[key], f"{component}[{key!r}]"))
        return errors

    @staticmethod
    def _load_component(module, checkpoint_state, label):
        try:
            module.load_state_dict(checkpoint_state, strict=True)
        except (RuntimeError, TypeError) as exc:
            raise RuntimeError(f"Failed to load MXT checkpoint component {label}: {exc}") from exc

    def deserialize(
        self,
        model_dicts,
        eval=False,
        *,
        mode=None,
        transfer_source_embodiment=None,
    ):
        """Load an MXT checkpoint in strict-artifact or partial-transfer mode.

        ``mode='strict'`` requires exactly the components and embodiment keys
        produced by :meth:`serialize` for this model.  It preflights parameter
        names and shapes before changing any weights and is intended for
        rollout and exact training resume.

        ``mode='transfer'`` loads the trunk plus every matching tokenizer,
        action head, dream head, EMA teacher, and dream normalizer.  Missing or
        extra embodiment keys are reported rather than treated as an exact
        artifact match.  If ``share_cross_attn`` is enabled, cross-attention
        weights may additionally be copied from one checkpoint embodiment into
        tokenizer embodiments absent from the checkpoint.

        The legacy ``eval=True`` spelling selects strict mode.  Legacy
        ``eval=False`` (the default) selects transfer mode, but unlike the old
        implementation it does load all matching tokenizer and action-head
        weights instead of silently leaving them randomly initialized.
        """
        if mode is None:
            mode = 'strict' if eval else 'transfer'
        elif eval and mode != 'strict':
            raise ValueError("eval=True is an alias for mode='strict'; conflicting mode supplied")
        if mode not in {'strict', 'transfer'}:
            raise ValueError("MXT deserialize mode must be 'strict' or 'transfer'")
        if not isinstance(model_dicts, dict):
            raise TypeError(f"MXT checkpoint must be a mapping, got {type(model_dicts).__name__}")

        module_dicts = self._checkpoint_module_dicts()
        if mode == 'strict':
            errors = self._strict_checkpoint_errors(model_dicts, module_dicts)
            if errors:
                detail = '\n  - '.join(errors)
                raise RuntimeError(f"Strict MXT artifact load failed:\n  - {detail}")

            report = {'mode': 'strict', 'loaded': {'trunk': ['<root>']}}
            self._load_component(self.model.transformer_body, model_dicts['trunk'], 'trunk')
            for component, modules in module_dicts.items():
                if component not in model_dicts:
                    continue
                loaded_keys = []
                for key in modules.keys():
                    self._load_component(
                        modules[key], model_dicts[component][key],
                        f"{component}[{key!r}]",
                    )
                    loaded_keys.append(key)
                report['loaded'][component] = loaded_keys
            return report

        required = {'tokenizers', 'trunk', 'action_heads'}
        missing_required = sorted(required - set(model_dicts.keys()))
        if missing_required:
            raise RuntimeError(
                "MXT transfer checkpoint is missing required top-level component keys: "
                f"{missing_required}"
            )
        if not isinstance(model_dicts['tokenizers'], dict):
            raise TypeError("MXT checkpoint tokenizers must map embodiment keys to state dicts")
        if not isinstance(model_dicts['action_heads'], dict):
            raise TypeError("MXT checkpoint action_heads must map embodiment keys to state dicts")

        known_top_level = {'trunk'} | set(module_dicts.keys())
        report = {
            'mode': 'transfer',
            'loaded': {'trunk': ['<root>']},
            'missing_model_keys': {},
            'ignored_checkpoint_keys': {},
            'cross_attention_copied': {},
            'ignored_top_level_keys': sorted(set(model_dicts.keys()) - known_top_level),
        }

        transfer_errors = self._state_dict_errors(
            self.model.transformer_body,
            model_dicts['trunk'],
            'trunk',
            require_dtype=False,
        )
        component_plans = []
        for component, modules in module_dicts.items():
            checkpoint_modules = model_dicts.get(component, {})
            if not isinstance(checkpoint_modules, dict):
                raise TypeError(
                    f"MXT checkpoint {component} must map embodiment keys to state dicts"
                )
            model_keys = set(modules.keys())
            checkpoint_keys = set(checkpoint_modules.keys())
            matching_keys = sorted(model_keys & checkpoint_keys)
            for key in matching_keys:
                transfer_errors.extend(self._state_dict_errors(
                    modules[key],
                    checkpoint_modules[key],
                    f"{component}[{key!r}]",
                    require_dtype=False,
                ))
            report['loaded'][component] = matching_keys
            missing = sorted(model_keys - checkpoint_keys)
            ignored = sorted(checkpoint_keys - model_keys)
            if missing:
                report['missing_model_keys'][component] = missing
            if ignored:
                report['ignored_checkpoint_keys'][component] = ignored
            component_plans.append((component, modules, checkpoint_modules, matching_keys))

        missing_tokenizers = report['missing_model_keys'].get('tokenizers', [])
        cross_attention_plan = None
        if missing_tokenizers and self.share_cross_attn:
            checkpoint_tokenizers = model_dicts['tokenizers']
            available_sources = sorted(checkpoint_tokenizers.keys())
            if transfer_source_embodiment is None:
                if len(available_sources) != 1:
                    raise ValueError(
                        "Partial MXT cross-embodiment transfer has multiple source "
                        f"tokenizers {available_sources}; set transfer_source_embodiment explicitly"
                    )
                transfer_source_embodiment = available_sources[0]
            if transfer_source_embodiment not in checkpoint_tokenizers:
                raise ValueError(
                    f"transfer_source_embodiment {transfer_source_embodiment!r} is not in "
                    f"checkpoint tokenizers {available_sources}"
                )

            source_state = checkpoint_tokenizers[transfer_source_embodiment]
            if not isinstance(source_state, dict):
                raise TypeError(
                    "MXT transfer source tokenizer must be a state-dict mapping, "
                    f"got {type(source_state).__name__}"
                )
            cross_attention_names = sorted(
                name for name in source_state.keys() if 'cross_attn' in name
            )
            with torch.no_grad():
                for target_key in missing_tokenizers:
                    target_state = self.model.tokenizers[target_key].state_dict()
                    incompatible = []
                    for name in cross_attention_names:
                        if name not in target_state:
                            incompatible.append(f"missing {name!r}")
                            continue
                        source_value = source_state[name]
                        target_value = target_state[name]
                        if not isinstance(source_value, torch.Tensor):
                            incompatible.append(
                                f"{name!r} is {type(source_value).__name__}, not Tensor"
                            )
                        elif tuple(target_value.shape) != tuple(source_value.shape):
                            incompatible.append(
                                f"{name!r} shape {tuple(source_value.shape)} -> "
                                f"{tuple(target_value.shape)}"
                            )
                        else:
                            try:
                                torch.empty_like(target_value).copy_(source_value)
                            except (RuntimeError, TypeError) as exc:
                                incompatible.append(f"{name!r} cannot be copied: {exc}")
                    if incompatible:
                        transfer_errors.append(
                            "Cannot copy MXT cross-attention weights from "
                            f"{transfer_source_embodiment!r} to {target_key!r}: "
                            f"{incompatible}"
                        )

            cross_attention_plan = (
                transfer_source_embodiment,
                source_state,
                cross_attention_names,
                missing_tokenizers,
            )

        if transfer_errors:
            detail = '\n  - '.join(transfer_errors)
            raise RuntimeError(f"MXT transfer checkpoint preflight failed:\n  - {detail}")

        self._load_component(self.model.transformer_body, model_dicts['trunk'], 'trunk')
        for component, modules, checkpoint_modules, matching_keys in component_plans:
            for key in matching_keys:
                self._load_component(
                    modules[key], checkpoint_modules[key], f"{component}[{key!r}]"
                )

        if cross_attention_plan is not None:
            source_embodiment, source_state, cross_attention_names, target_keys = (
                cross_attention_plan
            )
            with torch.no_grad():
                for target_key in target_keys:
                    target_state = self.model.tokenizers[target_key].state_dict()
                    for name in cross_attention_names:
                        target_state[name].copy_(source_state[name])
                    report['cross_attention_copied'][target_key] = cross_attention_names
        return report
```
- `external/humanoid-touch-dream/htd_policy/train_act.py`
```python
"""Train ACT or decoder-only ACT (HIT)."""

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import torch
import numpy as np
import os
import pickle
import argparse
import contextlib
from copy import deepcopy
from itertools import repeat
from tqdm import tqdm
import json
import yaml
import wandb
from act_utils import compute_dict_mean, find_all_hdf5, set_seed, load_data
from policy import make_policy, make_optimizer

def forward_pass(data, policy):
    image_data, *state_data = data

    def prepare_image(image):
        image = image.cuda(non_blocking=True)
        if image.dtype == torch.uint8:
            image = image.float()
            # A tensor divisor preserves the CPU FP32 normalization on CUDA.
            image.div_(image.new_tensor(255.0))
        return image

    image_data = ({name: prepare_image(image) for name, image in image_data.items()}
                  if isinstance(image_data, dict) else prepare_image(image_data))
    qpos_data, action_data, is_pad, action_mask_data = (
        tensor.cuda(non_blocking=True) for tensor in state_data
    )
    return policy(qpos_data, image_data, action_data, is_pad, action_mask_data)

def train_bc(train_dataloader, val_dataloader, config):
    num_steps = config['num_steps']
    ckpt_dir = config['ckpt_dir']
    seed = config['seed']
    policy_class = config['policy_class']
    policy_config = config['policy_config']
    validate_every = config['validate_every']
    save_every = config['save_every']
    use_amp = config.get('bf16', False)
    max_validation_batches = config.get('max_validation_batches', 52)
    if max_validation_batches < 1:
        raise ValueError('max_validation_batches must be positive')

    set_seed(seed)

    policy = make_policy(policy_class, policy_config)
    if config['load_pretrain']:
        loading_status = policy.deserialize(torch.load(f'{config["pretrained_path"]}/policy_last.ckpt', map_location='cuda'))
        print(f'loaded! {loading_status}')
    if config['resume_ckpt_path'] is not None:
        loading_status = policy.deserialize(torch.load(config['resume_ckpt_path']))
        print(f'Resume policy from: {config["resume_ckpt_path"]}, Status: {loading_status}')
    policy.cuda()
    optimizer = make_optimizer(policy_class, policy)
    if config['load_pretrain']:
        optimizer.load_state_dict(torch.load(f'{config["pretrained_path"]}/optimizer_last.ckpt', map_location='cuda'))
        

    min_val_loss = np.inf
    best_ckpt_info = None
    
    train_dataloader = repeater(train_dataloader)
    loss_list = []
    l1_list = []
    if policy_class == 'HIT':
        feature_loss_list = []
    val_loss_list = []
    amp_ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
    for step in tqdm(range(num_steps+1)):
        if step % validate_every == 0:
            print("training loss:", np.mean(loss_list) if len(loss_list) > 0 else "N/A")
            print("training l1 loss:", np.mean(l1_list) if len(l1_list) > 0 else "N/A")
            if policy_class == 'HIT':
                print("training feature loss:", np.mean(feature_loss_list) if len(feature_loss_list) > 0 else "N/A")
            l1_list = []
            if policy_class == 'HIT':
                feature_loss_list = []
            print('validating')

            with torch.inference_mode(), amp_ctx:
                policy.eval()
                validation_dicts = []
                for batch_idx, data in enumerate(val_dataloader):
                    forward_dict = forward_pass(data, policy)
                    validation_dicts.append(forward_dict)
                    if batch_idx + 1 >= max_validation_batches:
                        break

                validation_summary = compute_dict_mean(validation_dicts)

                epoch_val_loss = validation_summary['loss']
                if epoch_val_loss < min_val_loss:
                    min_val_loss = epoch_val_loss
                    best_ckpt_info = (step, min_val_loss, deepcopy(policy.serialize()))
            for k in list(validation_summary.keys()):
                validation_summary[f'val_{k}'] = validation_summary.pop(k)     
            if config['wandb']:       
                wandb.log(validation_summary, step=step)
            print(f'Val loss:   {epoch_val_loss:.5f}')
            summary_string = ''
            for k, v in validation_summary.items():
                summary_string += f'{k}: {v.item():.3f} '
            print(summary_string)
            val_loss_list.append(epoch_val_loss.item())
                
        # training
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        data = next(train_dataloader)
        with amp_ctx:
            forward_dict = forward_pass(data, policy)
            loss = forward_dict['loss']
        loss.backward()
        loss_list.append(loss.item())
        l1_list.append(forward_dict['l1'].item())
        if policy_class == 'HIT' and 'feature_loss' in forward_dict:
            feature_loss_list.append(forward_dict['feature_loss'].item())
        optimizer.step()
        if config['wandb']:
            wandb.log(forward_dict, step=step)

        if step % save_every == 0:
            ckpt_path = os.path.join(ckpt_dir, f'policy_step_{step}_seed_{seed}.ckpt')
            torch.save(policy.serialize(), ckpt_path)
            # Save optimizer state.
            optimizer_ckpt_path = os.path.join(ckpt_dir, f'optimizer_step_{step}_seed_{seed}.ckpt')
            torch.save(optimizer.state_dict(), optimizer_ckpt_path)
            # save plots
            plot_path = os.path.join(ckpt_dir, f'train_val_seed_{seed}.png')
            plt.figure()
            plt.plot(np.linspace(0, len(loss_list), len(loss_list)), loss_list, label='train')
            plt.plot(np.linspace(0, len(loss_list), len(val_loss_list)), val_loss_list, label='validation')
            plt.ylim([-0.1, 8.0])
            plt.tight_layout()
            plt.legend()
            plt.title('loss curve')
            plt.savefig(plot_path)
            plt.close()
            print(f'Saved plots to {ckpt_dir}')
        if step % 2000 == 0:
            ckpt_path = os.path.join(ckpt_dir, f'policy_last.ckpt')
            torch.save(policy.serialize(), ckpt_path)
            optimizer_ckpt_path = os.path.join(ckpt_dir, f'optimizer_last.ckpt')
            torch.save(optimizer.state_dict(), optimizer_ckpt_path)
            
    ckpt_path = os.path.join(ckpt_dir, f'policy_last.ckpt')
    torch.save(policy.serialize(), ckpt_path)
    optimizer_ckpt_path = os.path.join(ckpt_dir, f'optimizer_last.ckpt')
    torch.save(optimizer.state_dict(), optimizer_ckpt_path)

    return best_ckpt_info

def repeater(data_loader):
    epoch = 0
    for loader in repeat(data_loader):
        for data in loader:
            yield data
        print(f'Epoch {epoch} done')
        epoch += 1

import math

def _resnet_feat_size(dim):
    """Compute ResNet18 output spatial size for a given input dimension."""
    x = (dim - 1) // 2 + 1          # conv1: 7x7, stride 2, pad 3
    x = (x - 1) // 2 + 1            # maxpool: 3x3, stride 2, pad 1
    x = math.ceil(x / 2)            # layer2 stride
    x = math.ceil(x / 2)            # layer3 stride
    x = math.ceil(x / 2)            # layer4 stride
    return x

def _compute_num_image_tokens(camera_names, height, width, wrist_height=None, wrist_width=None):
    """Count spatial tokens using the size of each camera view."""
    has_split_main = any(c in ('main_left', 'main_right') for c in camera_names)
    h_feat = _resnet_feat_size(height)
    if has_split_main:
        w_feat = _resnet_feat_size(width // 2)
    else:
        w_feat = _resnet_feat_size(width)
    return sum(
        _resnet_feat_size(wrist_height) * _resnet_feat_size(wrist_width)
        if 'wrist' in name and wrist_width is not None else h_feat * w_feat
        for name in camera_names
    )

def main_train(args):
    set_seed(1)
    # command line parameters
    is_eval = args['eval']
    ckpt_dir = args['ckpt_dir']
    policy_class = args['policy_class']
    onscreen_render = args['onscreen_render']
    task_name = args['task_name']
    batch_size_train = args['batch_size']
    batch_size_val = args['batch_size']
    num_steps = args['num_steps']
    eval_every = args['eval_every']
    validate_every = args['validate_every']
    save_every = args['save_every']
    resume_ckpt_path = args['resume_ckpt_path']
    backbone = args['backbone']
    same_backbones = args['same_backbones']
    dataset_dir = args['dataset_dir']
    train_ratio = args['train_ratio']
    min_val_num = args['min_val_num']
    
    precomputed_features = args['precomputed_features']
    
    ckpt_dir = f'{ckpt_dir}_{task_name}_{policy_class}'
    if os.path.isdir(ckpt_dir):
        print(f'ckpt_dir {ckpt_dir} already exists, exiting')
        return
    args['ckpt_dir'] = ckpt_dir 
    # get task parameters
    data_source = args.get('data_source', 'auto')
    if data_source == 'auto':
        is_sim = task_name.startswith('sim_')
        print(
            f"Data source inferred as {'sim' if is_sim else 'real'} from task_name "
            f"'{task_name}'. Pass --data_source explicitly to avoid name-based inference."
        )
    else:
        is_sim = data_source == 'sim'
    print(f'data_source: {"sim" if is_sim else "real"}')
    
    name_filter = lambda _: True

    # Load observation, action, and camera fields from YAML.
    if args.get('config') is not None:
        with open(args['config'], 'r') as f:
            data_config = yaml.safe_load(f)
        observation_name = data_config['observation_name']
        action_name = data_config['action_name']
        camera_names = data_config['camera_names']
        backbone_map = data_config.get('backbone_map', None)
        tactile_config = data_config.get('tactile_config', None)
    else:
        backbone_map = None
        tactile_config = None
        observation_name = ['proprioceptions/body',
                            'proprioceptions/eef',
                            'proprioceptions/gripper',
                            'proprioceptions/eef_to_body']
        action_name = ['actions/body', 'actions/eef', 'actions/gripper']
        camera_names = ['main_left', 'main_right', 'wrist']

    has_split_main = any(name in ('main_left', 'main_right') for name in camera_names)
    if has_split_main and args['width'] % 2:
        raise ValueError('Combined stereo head width must be even')
    if args.get('wrist_cam_width') is None:
        args['wrist_cam_width'] = args['width'] // 2 if has_split_main else args['width']
        args['wrist_cam_height'] = args['height']

    print(f'===========================START===========================:')
    print(f"{task_name}")
    print(f'===========================Config===========================:')
    print(f'ckpt_dir: {ckpt_dir}')
    print(f'policy_class: {policy_class}')
    print(f'observation_name: {observation_name}')
    print(f'action_name: {action_name}')
    print(f'camera_names: {camera_names}')
    train_dataloader, val_dataloader, stats, _, qpos_dim, action_dim = load_data(dataset_dir, name_filter, camera_names, 
                                                                                batch_size_train, batch_size_val, args['chunk_size'], 
                                                                                args['skip_mirrored_data'], args['load_pretrain'], 
                                                                                policy_class,
                                                                                train_ratio=train_ratio,
                                                                                stats_dir_l=args.get('stats_dir'),
                                                                                num_workers=args.get('num_workers', 8),
                                                                                pin_memory=args.get('pin_memory', True),
                                                                                width=args['width'],
                                                                                height=args['height'],
                                                                                main_cam_size=(args['height'], args['width']),
                                                                                wrist_cam_size=(args['wrist_cam_height'], args['wrist_cam_width']),
                                                                                normalize_resnet=args['normalize_resnet'],
                                                                                data_aug=args['data_aug'],
                                                                                observation_name=observation_name,
                                                                                feature_loss = args['feature_loss_weight'] > 0,
                                                                                grayscale = args['grayscale'],
                                                                                randomize_color = args['randomize_color'],
                                                                                randomize_data_degree = args['randomize_data_degree'],
                                                                                randomize_data = args['randomize_data'],
                                                                                action_name=action_name,
                                                                                precomputed_features = precomputed_features,
                                                                                min_val_num=min_val_num,
                                                                                is_sim=is_sim,
                                                                                )
    state_dim = qpos_dim
    if tactile_config:
        tactile_total = tactile_config['num_hands'] * tactile_config['tactile_dim']
        hit_proprio_dim = state_dim - tactile_total
        stats['qpos_mean'][hit_proprio_dim:] = 0.0
        stats['qpos_std'][hit_proprio_dim:] = 1.0
        print(f'HIT: skipping z-norm for tactile dims [{hit_proprio_dim}:{state_dim}] '
              f'(proprio_dim={hit_proprio_dim}, tactile_total={tactile_total})')
    state_mask = np.ones(state_dim).tolist()
    action_mask = np.ones(action_dim).tolist()
    if args['use_mask']:
        state_dim = sum(state_mask)
        action_dim = sum(action_mask)
        state_idx = np.where(state_mask)[0].tolist()
        action_idx = np.where(action_mask)[0].tolist()
    else:
        state_idx = np.arange(state_dim).tolist()
        action_idx = np.arange(action_dim).tolist()
    lr_backbone = 1e-5
    backbone = args['backbone']
    if policy_class == 'ACT':
        policy_config = {'lr': args['lr'],
                         'num_queries': args['chunk_size'],
                         'kl_weight': args['kl_weight'],
                         'hidden_dim': args['hidden_dim'],
                         'dim_feedforward': args['dim_feedforward'],
                         'lr_backbone': lr_backbone,
                         'backbone': backbone,
                         'same_backbones': args['same_backbones'],
                         'enc_layers': args['enc_layers'],
                         'dec_layers': args['dec_layers'],
                         'nheads': args['nheads'],
                         'camera_names': camera_names,
                         'vq': False,
                         'action_dim': action_dim,
                         'state_dim': state_dim,
                         'no_vae_encoder': args['no_vae_encoder'],
                         'state_idx': state_idx,
                         'action_idx': action_idx,
                         'state_mask': state_mask,
                         'action_mask': action_mask,
                         'precomputed_features': precomputed_features,
                         'backbone_map': backbone_map,
                         }
    elif policy_class == 'HIT':
        num_image_tokens = _compute_num_image_tokens(
            camera_names, args['height'], args['width'],
            args['wrist_cam_height'], args['wrist_cam_width'],
        )
        num_tactile_tokens = tactile_config['num_hands'] if tactile_config else 0
        if tactile_config:
            tactile_total = tactile_config['num_hands'] * tactile_config['tactile_dim']
            proprio_dim = state_dim - tactile_total
        else:
            proprio_dim = state_dim
        context_len = 1 + num_image_tokens + num_tactile_tokens + args['chunk_size']
        print(f'HIT context_len: {context_len} (1 proprio + {num_image_tokens} image + {num_tactile_tokens} tactile + {args["chunk_size"]} action)')
        policy_config = {'lr': args['lr'],
                         'hidden_dim': args['hidden_dim'],
                         'dec_layers': args['dec_layers'],
                         'nheads': args['nheads'],
                         'num_queries': args['chunk_size'],
                         'camera_names': camera_names,
                         'action_dim': action_dim,
                         'state_dim': state_dim,
                         'backbone': backbone,
                         'same_backbones': args['same_backbones'],
                         'lr_backbone': lr_backbone,
                         'context_len': context_len,
                         'num_queries': args['chunk_size'], 
                         'use_pos_embd_image': args['use_pos_embd_image'],
                         'use_pos_embd_action': args['use_pos_embd_action'],
                         'feature_loss': args['feature_loss_weight']>0,
                         'feature_loss_weight': args['feature_loss_weight'],
                         'self_attention': args['self_attention']==1,
                         'state_idx': state_idx,
                         'action_idx': action_idx,
                         'state_mask': state_mask,
                         'action_mask': action_mask,
                         'width': args['width'],
                         'height': args['height'],
                         'precomputed_features': precomputed_features,
                         'backbone_map': backbone_map,
                         'tactile_config': tactile_config,
                         'proprio_dim': proprio_dim,
                         }
    else:
        raise NotImplementedError
    print(f'====================FINISH INIT POLICY========================:')
    config = {
        'num_steps': num_steps,
        'eval_every': eval_every,
        'validate_every': validate_every,
        'save_every': save_every,
        'max_validation_batches': args.get('max_validation_batches', 52),
        'ckpt_dir': ckpt_dir,
        'resume_ckpt_path': resume_ckpt_path,
        'state_dim': state_dim,
        'lr': args['lr'],
        'policy_class': policy_class,
        'onscreen_render': onscreen_render,
        'policy_config': policy_config,
        'task_name': task_name,
        'seed': args['seed'],
        'temporal_agg': False,
        'camera_names': camera_names,
        'real_robot': not is_sim,
        'load_pretrain': args['load_pretrain'],
        'height':args['height'],
        'width':args['width'],
        'wrist_cam_width': args['wrist_cam_width'],
        'wrist_cam_height': args['wrist_cam_height'],
        'normalize_resnet': args['normalize_resnet'],
        'wandb': args['wandb'],
        'bf16': args['bf16'],
        'pretrained_path': args['pretrained_path'],
        'randomize_data_degree': args['randomize_data_degree'],
        'randomize_data': args['randomize_data'],
    }
    all_configs = {**config, **args}
    all_configs['resolved_data_config'] = {
        'observation_name': observation_name, 'action_name': action_name,
        'camera_names': camera_names, 'backbone_map': backbone_map,
        'tactile_config': tactile_config,
    }
    print(all_configs)
    
    if args['width'] < 0:
        args['width'] = None
    if args['height'] < 0:
        args['height'] = None

    if not os.path.isdir(ckpt_dir):
        os.makedirs(ckpt_dir)
    config_path = os.path.join(ckpt_dir, 'config.pkl')
    all_config_path = os.path.join(ckpt_dir, 'all_configs.json')
    expr_name = ckpt_dir.split('/')[-1]
    if not is_eval and args['wandb']:
        wandb.init(project=PROJECT_NAME, reinit=True, name=expr_name)
        wandb.config.update(config)
    with open(config_path, 'wb') as f:
        pickle.dump(config, f)
    with open(all_config_path, 'w') as fp:
        json.dump(all_configs, fp, indent=4)

    # save dataset stats
    stats_path = os.path.join(ckpt_dir, f'dataset_stats.pkl')
    with open(stats_path, 'wb') as f:
        pickle.dump(stats, f)

    best_ckpt_info = train_bc(train_dataloader, val_dataloader, config)
    best_step, min_val_loss, best_state_dict = best_ckpt_info

    # save best checkpoint
    ckpt_path = os.path.join(ckpt_dir, f'policy_best.ckpt')
    torch.save(best_state_dict, ckpt_path)
    print(f'Best ckpt, val loss {min_val_loss:.6f} @ step{best_step}')
    if args['wandb']:
        wandb.finish()
        


def _resolve_act_variant(args, parser):
    """Select ACT or HIT from --decoder_only."""
    decoder_only = args.pop('decoder_only')

    if decoder_only and args['no_vae_encoder']:
        parser.error(
            '--no_vae_encoder only disables the standard ACT CVAE encoder; '
            'it cannot be combined with --decoder_only'
        )

    args['act_variant'] = 'decoder_only' if decoder_only else 'standard'
    args['policy_class'] = 'HIT' if decoder_only else 'ACT'
    args['model_type'] = args['policy_class']
    return args


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=str,
                        help='YAML defining G1 observation, action, and camera fields')
    parser.add_argument('--eval', action='store_true',
                        help='evaluation is not implemented by this trainer; decoder-only ACT robot inference is in policy_rollout/')
    parser.add_argument('--onscreen_render', action='store_true',
                        help='legacy compatibility flag; ignored by ACT training')
    parser.add_argument('--ckpt_dir', required=True, type=str, help='checkpoint output prefix')
    parser.add_argument(
        '--decoder_only',
        action='store_true',
        help='Use non-autoregressive decoder-only ACT (HIT).',
    )
    parser.add_argument('--task_name', required=True, type=str, help='task name for saved artifacts')
    parser.add_argument(
        '--data_source',
        choices=['auto', 'real', 'sim'],
        default='auto',
        help="Action alignment source. 'auto' infers from a 'sim_' task-name prefix.",
    )
    
    parser.add_argument('--batch_size', default=16, action='store', type=int, help='batch_size')
    parser.add_argument('--seed', default=6, action='store', type=int, help='seed')
    parser.add_argument('--num_steps', default=80000, action='store', type=int, help='num_steps')
    parser.add_argument('--num_workers', type=int, default=8, help='DataLoader workers; 0 loads in the training process')
    parser.add_argument('--pin_memory', action=argparse.BooleanOptionalAction, default=True,
                        help='Pin DataLoader memory for transfers to CUDA')
    parser.add_argument('--max_validation_batches', type=int, default=52, help='Number of validation batches per evaluation')
    parser.add_argument('--stats_dir', default=None, help='Directory used for normalization statistics; pass the training-only directory to exclude validation episodes')
    parser.add_argument('--lr', default=2e-5, action='store', type=float, help='lr')
    parser.add_argument('--bf16', action=argparse.BooleanOptionalAction, default=True,
                        help='Use BF16 autocast for training and validation; parameters remain FP32')
    parser.add_argument('--load_pretrain', action='store_true', default=False)
    parser.add_argument('--pretrained_path', action='store', type=str, help='pretrained_path', required=False)
    
    parser.add_argument('--eval_every', action='store', type=int, default=100000,
                        help='legacy compatibility option; use --validate_every', required=False)
    parser.add_argument('--validate_every', action='store', type=int, default=500, help='validate_every', required=False)
    parser.add_argument('--save_every', action='store', type=int, default=10000, help='save_every', required=False)
    parser.add_argument('--resume_ckpt_path', action='store', type=str, help='resume_ckpt_path', required=False)
    parser.add_argument('--skip_mirrored_data', action='store_true')
    parser.add_argument('--actuator_network_dir', action='store', type=str, help='actuator_network_dir', required=False)
    parser.add_argument('--history_len', action='store', type=int)
    parser.add_argument('--future_len', action='store', type=int)
    parser.add_argument('--prediction_len', action='store', type=int)

    # for ACT
    parser.add_argument('--kl_weight', action='store', type=float, help='KL Weight', default=0.1)
    parser.add_argument('--enc_layers', action='store', type=int, default=4, required=False)
    parser.add_argument('--chunk_size', action='store', type=int, help='chunk_size', required=False)
    parser.add_argument('--hidden_dim', action='store', type=int, help='hidden_dim', required=False)
    parser.add_argument('--dim_feedforward', action='store', type=int, help='dim_feedforward', default=2048)
    parser.add_argument(
        '--no_vae_encoder',
        action='store_true',
        help='Disable the standard ACT CVAE action encoder; this does not select decoder-only ACT.',
    )
    parser.add_argument(
        '--no_encoder',
        dest='no_vae_encoder',
        action='store_true',
        help=argparse.SUPPRESS,
    )
    #dec_layers
    parser.add_argument('--dec_layers', action='store', type=int, default=8, required=False)
    parser.add_argument('--nheads', action='store', type=int, default=8, required=False)
    parser.add_argument('--use_pos_embd_image', action='store', type=int, default=1, required=False)
    parser.add_argument('--use_pos_embd_action', action='store', type=int, default=1, required=False)
    
    # dataset
    parser.add_argument('--dataset_dir', required=True, type=str, help='processed dataset directory')
    parser.add_argument('--train_ratio', action='store', type=float, default=0.99, required=False)
    parser.add_argument('--min_val_num', action='store', type=int, default=1)
    
    #feature_loss_weight
    parser.add_argument('--feature_loss_weight', action='store', type=float, default=0.0,
                        help='visual feature loss weight for decoder-only ACT')
    #self_attention
    parser.add_argument('--self_attention', action="store", type=int, default=1)
    
    #for backbone 
    parser.add_argument('--backbone', type=str, default='resnet18')
    parser.add_argument('--same_backbones', action='store_true')
    #use mask
    parser.add_argument('--use_mask', action='store_true')
    
    parser.add_argument('--precomputed_features', action='store_true')
    
    # for image 
    parser.add_argument('--width', '--main_cam_width', type=int, default=1280,
                        help='combined stereo head width before splitting')
    parser.add_argument('--height', '--main_cam_height', type=int, default=480,
                        help='head image height')
    parser.add_argument('--wrist_cam_width', type=int, default=None,
                        help='wrist image width; defaults to the width of one head view')
    parser.add_argument('--wrist_cam_height', type=int, default=None,
                        help='wrist image height; defaults to the head image height')
    parser.add_argument('--data_aug', action='store_true')
    parser.add_argument('--normalize_resnet', action='store_true') ### not used - always normalize - in the model.forward
    parser.add_argument('--grayscale', action='store_true')
    parser.add_argument('--randomize_color', action='store_true')
    parser.add_argument('--randomize_data', action='store_true')
    parser.add_argument('--randomize_data_degree', action='store', type=int, default=3)
    
    parser.add_argument('--wandb', action='store_true')
    
    parser.add_argument('--gpu_id', type=int, default=0)
    
    parser.add_argument('--wandb_name', action='store', type=str, help='W&B project (default: htd)', default='htd')
    
    return parser


def _validate_training_inputs(args, parser):
    """Check CLI intent and split sizes without opening data or initializing CUDA."""
    if args['eval']:
        parser.error('--eval is not supported by this trainer; decoder-only ACT robot inference is in policy_rollout/')
    for name in ('batch_size', 'validate_every', 'save_every', 'max_validation_batches', 'min_val_num'):
        if args[name] < 1:
            parser.error(f'--{name} must be positive')
    if args['num_steps'] < 0:
        parser.error('--num_steps must be nonnegative')
    if args['num_workers'] < 0:
        parser.error('--num_workers must be nonnegative')
    for name in ('width', 'height'):
        if args[name] < 1:
            parser.error(f'--{name} must be positive')
    wrist_sizes = (args.get('wrist_cam_width'), args.get('wrist_cam_height'))
    if any(value is not None for value in wrist_sizes):
        if any(value is None or value < 1 for value in wrist_sizes):
            parser.error('Supply positive --wrist_cam_width and --wrist_cam_height together')
    for name in ('hidden_dim', 'chunk_size'):
        if args[name] is None or args[name] < 1:
            parser.error(f'--{name} must be supplied and positive')
    if not 0 < args['train_ratio'] <= 1:
        parser.error('--train_ratio must be in (0, 1]')
    if not os.path.isfile(args['config']):
        parser.error(f'data configuration file not found: {args["config"]}')
    dataset_dir = args['dataset_dir']
    if not os.path.isdir(dataset_dir):
        parser.error(f'dataset directory not found: {dataset_dir}')
    episodes = find_all_hdf5(dataset_dir, args['skip_mirrored_data'])
    if not episodes:
        parser.error(f'no HDF5 episodes found in dataset directory: {dataset_dir}')
    validation_count = max(args['min_val_num'], int(len(episodes) * (1 - args['train_ratio'])))
    if validation_count >= len(episodes):
        parser.error(
            f'dataset has {len(episodes)} episodes but the split reserves '
            f'{validation_count} for validation, leaving no training episodes; '
            'add episodes or reduce --min_val_num'
        )
    stats_dir = args.get('stats_dir')
    if stats_dir is not None:
        if not os.path.isdir(stats_dir):
            parser.error(f'normalization directory not found: {stats_dir}')
        if not find_all_hdf5(stats_dir, args['skip_mirrored_data']):
            parser.error(f'no HDF5 episodes found in normalization directory: {stats_dir}')


def main(argv=None):
    global PROJECT_NAME
    parser = build_parser()
    args = _resolve_act_variant(vars(parser.parse_args(argv)), parser)
    _validate_training_inputs(args, parser)
    torch.cuda.set_device(args['gpu_id'])
    if args['bf16'] and not torch.cuda.is_bf16_supported():
        parser.error('Selected CUDA device does not support BF16; pass --no-bf16 to use FP32')
    PROJECT_NAME = args['wandb_name']
    main_train(args)


if __name__ == '__main__':
    main()
```

```bash
conda activate htd_policy
cd htd_policy
python train_mxt.py --touch_dreaming \
  --dataset_dir /path/to/processed/my_task \
  --ckpt_dir ../runs/run --task_name my_task --min_val_num 1
```

Use your own processed demonstrations with at least two episodes. This example
uses DFTP hands with head and wrist cameras; see the
[training guide](htd_policy/README.md) for other camera/hand configurations.
Outputs go to `runs/run_my_task_HTD/` in the repository. Add `--wandb` to log to
the W&B project `htd`, or choose a project with `--wandb_name YOUR_PROJECT`.

## Deploy a manipulation policy

- Follow the following markdown file, README, and focus on ACT-related part for my application to deploy the training output at `runs/run_my_task_HTD/`, or another HTD, MXT, or ACT (HIT) run. 
- Keep its saved configuration and normalization statistics with the checkpoint, and use the same hand type and camera layout as training. Start the hand driver and robot
controller before launching rollout.
0 Touch dreaming is an auxiliary training objective; normal policy inference does
not require touch prediction. The examples below visualize dreaming outputs,
which you can optionally record during rollout with `--dream_touch True`.
```markdown
# Policy rollout

Run a trained HTD, MXT, or ACT (HIT) policy alongside the
[robot controller](../robot_control/README.md). HTD and MXT use `--policy_class MXT`;
ACT rollout requires a model trained with `--decoder_only` (HIT) and uses
`--policy_class HIT`. `--touch_dreaming` is only needed during training.

## Install

Complete the [policy installation](../htd_policy/README.md#installation).
Prepare CycloneDDS and the SDK checkouts from
[controller setup](../robot_control/README.md#install-from-the-repository-root),
and the camera utilities from [collection setup](../data_collect/README.md#requirements-and-installation).
Use a Linux graphical desktop for camera selection and keyboard input.
Then run these commands from the repository root:

```bash
export HTD_ROOT="$(pwd)"
export HTD_DEPS="$(dirname "$HTD_ROOT")/htd-deps"
conda activate htd_policy
python -m pip install -r "$HTD_ROOT/policy_rollout/requirements-hardware.txt"
```

Install the selected hand SDKs into this same `htd_policy` environment using the
[SDK commands in collection setup](../data_collect/README.md#requirements-and-installation):
Unitree and Inspire SDKs for DFTP, or the Inspire F1 SDK for F1.
If your SDK checkouts are elsewhere, set `HTD_DEPS` to their parent directory.

## Prepare the checkpoint and hardware

`--model_path` must point to your training output directory with
`policy_last.ckpt`, `all_configs.json`, and `dataset_stats.pkl` kept together.
Use the original normalization statistics. For HTD/MXT, use the same
embodiment/trunk YAMLs as training, including custom latent dimensions. Rollout
resizes camera images to the input dimensions recorded in the training configuration.

Start the matching hand driver and G1 controller using the
[hardware startup instructions](../robot_control/README.md#hardware-handoff-and-startup).
Complete that handoff before launching the controller; it can move the robot
before its `s` prompt.

Match the cameras and hand type to training:

- The head camera must appear as `3D USB Camera`. At the default `480p`, it
  supplies a combined 1280×480 stereo image, rotated 180 degrees by rollout.
- With `--use_wrist_camera True`, connect two `Global Shutter Camera` devices.
  Label the previewed camera `l` or `r` followed by Enter; the other gets the
  remaining side. Each wrist image is 640×480 at `480p`.
- Match the hand driver, controller's `--hand_type`, and rollout's
  `--inspire_hand_type` (`dftp` or `f1`) to the installed hands and trained model.

Add `--dds_interface YOUR_INTERFACE` if needed. It selects the rollout interface
when `CYCLONEDDS_URI` is unset; the controller and hand driver need matching DDS
network settings.

## Run HTD or MXT

Open a terminal at the repository root. To run your checkpoint from the
[HTD training example](../htd_policy/README.md#train-htd) with DFTP hands and
head/wrist cameras:

```bash
conda activate htd_policy
cd policy_rollout
OMP_NUM_THREADS=1 python policy_rollout.py \
  --model_path ../runs/run_my_task_HTD \
  --policy_class MXT --embodiment g1_inspire_wb \
  --inspire_hand_type dftp \
  --use_wrist_camera True --send_velocity_commands False \
  --device cuda:0 --control_freq 30 --inference_interval 45 \
  --embodiment_config_path ../htd_policy/configs/htd/dftp_nonwalk_latent16.yaml \
  --trunk_config_path ../htd_policy/configs/htd/trunk_nonwalk.yaml
```

For another [model configuration](../htd_policy/README.md#train-htd) or
[MXT baseline](../htd_policy/README.md#mxt-training), select its run directory
and training YAMLs. Set `--use_wrist_camera False` for head-only models and
`--inspire_hand_type f1` for F1 hands. Enable `--send_velocity_commands True`
to send walking commands from a model trained to predict them.

## Run ACT (HIT)

The [ACT training example](../htd_policy/README.md#act-training) already uses
`--decoder_only` to train HIT. To deploy its checkpoint, start at the repository root:

```bash
conda activate htd_policy
cd policy_rollout
OMP_NUM_THREADS=1 python policy_rollout.py \
  --model_path ../runs/run_my_task_HIT --policy_class HIT \
  --inspire_hand_type dftp \
  --use_wrist_camera True --send_velocity_commands False \
  --device cuda:0 --control_freq 30 --inference_interval 45
```

The observation and action configuration is loaded from the saved training
metadata. For a head-only walking model, set `--use_wrist_camera False` and
`--send_velocity_commands True`.

## Operate rollout

Confirm live camera, robot, hand, and required tactile feedback. Rollout uses
the latest received observations without rejecting stale feedback.
To start, press **`1`**, wait for the controller reset to finish, then press **`2`**.

| Key | Action |
| --- | --- |
| `1` | Request a controller reset and restart the action chunk. |
| `2` | Start after reset, or resume a paused rollout. |
| `3` | Pause command publishing. |
| Ctrl+C | Exit rollout. |

Pausing or exiting rollout leaves the robot controller running with the last
received targets. Press **`2`** to resume a paused rollout.

Keep `--inference_interval` positive and no greater than the checkpoint's action
horizon (60 in the example).

See [starting, resetting, and stopping the controller](../robot_control/README.md#start-reset-and-stop-the-controller).

Add `--dream_touch True` to record an HTD model's dream predictions and
corresponding sensor observations under `MODEL_DIR/dream_touch_results/TIMESTAMP/`.
```
- `external/humanoid-touch-dream/policy_rollout/policy_rollout.py`

```Python
import argparse
import copy
import json
import os
import time
import numpy as np
import cv2
import threading
import sys
import signal
from datetime import datetime
import tempfile
import pickle
import queue
import yaml
import torch
policy_source_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'htd_policy')
sys.path.insert(0, policy_source_dir)
from policy import make_policy
from pynput import keyboard
# DDS imports for synchronized teleoperation publishing
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.pub import DataWriter

# Add robot_control directory to path to import teleop_dds_msgs
robot_control_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'robot_control')
sys.path.insert(0, robot_control_dir)
from teleop_dds_msgs import TeleopDataWB
data_collect_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data_collect')
sys.path.insert(0, data_collect_dir)
from camera_utils import list_video_devices, find_device_path_by_name

# Tactile key -> (hand, start, end) for slicing full 1062-dim tactile
_TACTILE_KEY_SLICE = {
    'left_pinky_tactile': ('left', 0, 185), 'right_pinky_tactile': ('right', 0, 185),
    'left_ring_tactile': ('left', 185, 370), 'right_ring_tactile': ('right', 185, 370),
    'left_middle_tactile': ('left', 370, 555), 'right_middle_tactile': ('right', 370, 555),
    'left_index_tactile': ('left', 555, 740), 'right_index_tactile': ('right', 555, 740),
    'left_thumb_tactile': ('left', 740, 950), 'right_thumb_tactile': ('right', 740, 950),
    'left_palm_tactile': ('left', 950, 1062), 'right_palm_tactile': ('right', 950, 1062),
}

# F1 capacitive tactile: key -> (hand, start, end) for slicing 37-dim normalized data
_CAP_TACTILE_KEY_SLICE = {
    'left_pinky_tactile_cap': ('left', 0, 5), 'right_pinky_tactile_cap': ('right', 0, 5),
    'left_ring_tactile_cap': ('left', 5, 10), 'right_ring_tactile_cap': ('right', 5, 10),
    'left_middle_tactile_cap': ('left', 10, 15), 'right_middle_tactile_cap': ('right', 10, 15),
    'left_index_tactile_cap': ('left', 15, 20), 'right_index_tactile_cap': ('right', 15, 20),
    'left_thumb_tactile_cap': ('left', 20, 25), 'right_thumb_tactile_cap': ('right', 20, 25),
    'left_palm_tactile_cap': ('left', 25, 37), 'right_palm_tactile_cap': ('right', 25, 37),
    'left_tactile_cap': ('left', 0, 37), 'right_tactile_cap': ('right', 0, 37),
}

_INSPIRE_F1_TOUCH_RAW_FIELDS = [
    'little_normal_force', 'little_tangential_force', 'little_direction',
    'little_proximity_lo', 'little_proximity_hi',
    'ring_normal_force', 'ring_tangential_force', 'ring_direction',
    'ring_proximity_lo', 'ring_proximity_hi',
    'middle_normal_force', 'middle_tangential_force', 'middle_direction',
    'middle_proximity_lo', 'middle_proximity_hi',
    'index_normal_force', 'index_tangential_force', 'index_direction',
    'index_proximity_lo', 'index_proximity_hi',
    'thumb_normal_force', 'thumb_tangential_force', 'thumb_direction',
    'thumb_proximity_lo', 'thumb_proximity_hi',
    'palm_left_normal_force', 'palm_left_tangential_force', 'palm_left_direction',
    'palm_center_normal_force', 'palm_center_tangential_force', 'palm_center_direction',
    'palm_right_normal_force', 'palm_right_tangential_force', 'palm_right_direction',
]

def _mxt_inference_config(config):
    """Ignore image activation checkpointing, which is only used in training."""
    config = copy.deepcopy(config)
    if isinstance(config, dict):
        for embodiment in config.values():
            if not isinstance(embodiment, dict):
                continue
            tokenizers = embodiment.get('tokenizer', {})
            if isinstance(tokenizers, dict):
                for name, tokenizer in tokenizers.items():
                    if 'image' in name and isinstance(tokenizer, dict):
                        tokenizer.pop('gradient_checkpoint', None)
    return config


def _mxt_camera_size(config, camera):
    """Resolve saved (height, width) exactly as the MXT training loader does."""
    size = []
    for axis, fallback in (('height', 480), ('width', 640)):
        value = config.get(f'{camera}_cam_{axis}')
        if value is None:
            value = config.get(axis, fallback)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f'invalid saved {camera} camera {axis}: {value!r}')
        size.append(value)
    return tuple(size)


def _hit_camera_sizes(config):
    """Resolve saved (height, width) sizes, including legacy HIT metadata."""
    sizes = {}
    for camera in ('main', 'wrist'):
        size = []
        for axis, fallback in (('height', 480), ('width', 640)):
            value = config.get(f'{camera}_cam_{axis}')
            if value is None:
                value = config.get(axis, fallback)
                if camera == 'wrist' and axis == 'width':
                    if isinstance(value, int) and not isinstance(value, bool):
                        value //= 2
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'invalid saved HIT {camera} camera {axis}: {value!r}')
            size.append(value)
        sizes[camera] = tuple(size)
    if sizes['main'][1] % 2:
        raise ValueError('saved HIT main camera width must be even for stereo splitting')
    return sizes['main'], sizes['wrist']


def _process_f1_touch_raw(raw_uint16):
    """Convert 34 raw uint16 F1 touch values to 29 processed float values."""
    out = np.zeros(29, dtype=np.float32)
    o = 0
    for i in range(5):
        base = i * 5
        out[o]     = float(raw_uint16[base])     * 0.01
        out[o + 1] = float(raw_uint16[base + 1]) * 0.01
        d = int(raw_uint16[base + 2])
        out[o + 2] = -1.0 if d == 65535 else d * (np.pi / 180.0)
        prox = int(raw_uint16[base + 3]) | (int(raw_uint16[base + 4]) << 16)
        out[o + 3] = min(prox / 16_000_000.0, 1.0)
        o += 4
    for j in range(3):
        base = 25 + j * 3
        out[o]     = float(raw_uint16[base])     * 0.01
        out[o + 1] = float(raw_uint16[base + 1]) * 0.01
        d = int(raw_uint16[base + 2])
        out[o + 2] = -1.0 if d == 65535 else d * (np.pi / 180.0)
        o += 3
    return out

def _normalize_f1_touch(raw_29):
    """Normalize F1 tactile: 29-dim raw -> 37-dim (forces/20, sin/cos dir, proximity)."""
    out = np.zeros(37, dtype=np.float32)
    ri = 0; wi = 0
    for _ in range(5):
        n, t, d, p = raw_29[ri], raw_29[ri+1], raw_29[ri+2], raw_29[ri+3]
        contact = d != -1.0
        out[wi]   = n / 20.0
        out[wi+1] = t / 20.0
        out[wi+2] = np.sin(d) if contact else 0.0
        out[wi+3] = np.cos(d) if contact else 0.0
        out[wi+4] = p
        ri += 4; wi += 5
    for _ in range(3):
        n, t, d = raw_29[ri], raw_29[ri+1], raw_29[ri+2]
        contact = d != -1.0
        out[wi]   = n / 20.0
        out[wi+1] = t / 20.0
        out[wi+2] = np.sin(d) if contact else 0.0
        out[wi+3] = np.cos(d) if contact else 0.0
        ri += 3; wi += 4
    return out

class HTDPolicyRollout:
    def __init__(self, args):
        self.args = args
        self.running = True  # Flag to control main loop
        self.embodiment = self.args.embodiment
        self.device = self.args.device
        
        self.init_cameras()

        self.unified_to_unitree_left_eef_rot_remap = np.array([
            [1, 0, 0], [0, 0, -1], [0, 1, 0]
        ], dtype=np.float64)
        self.unified_to_unitree_right_eef_rot_remap = np.array([
            [1, 0, 0], [0, 0, 1], [0, -1, 0]
        ], dtype=np.float64)
        
        self.on_reset = False
        self.on_rollout = False
  
        inspire_hand_type = getattr(self.args, 'inspire_hand_type', 'dftp')
        if inspire_hand_type == 'f1':
            self.inspire_to_unified_eef = np.array([
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [-1, 0, 0, 0],
                [0, 0, 0, 1]
            ], dtype=np.float64)
        else:
            self.inspire_to_unified_eef = np.array([
                [0, -1, 0, 0],
                [0, 0, -1, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1]
            ], dtype=np.float64)

        self.pause_commands = False
        
        self.init_embodiment_states()
        self.init_policy()
        self.rollout_counter = 0
        self.infer_interval = self.args.inference_interval
        self.command_traj_dict = {}
        
        # Set up network interface if specified
        if self.args.dds_interface is not None:
            self._setup_dds_interface(self.args.dds_interface)
        
        # Initialize DDS teleoperation publisher
        self.init_dds_publisher()
        
        self.inspire_hand_type = getattr(self.args, 'inspire_hand_type', 'dftp')
        self.robot_state = None
        self.robot_state_lock = threading.Lock()
        self.init_dds_robot_state_subscriber()
        self.robot_eef_state = None
        self.robot_eef_state_lock = threading.Lock()
        self.init_dds_eef_state_subscriber()
        self.init_dds_reset_command_publisher()
        self.touch_state_lock = threading.Lock()
        if self.inspire_hand_type == 'f1':
            self.left_touch_raw = np.zeros(34, dtype=np.uint16)
            self.right_touch_raw = np.zeros(34, dtype=np.uint16)
        else:
            self.left_touch_raw = np.zeros(1062, dtype=np.int16)
            self.right_touch_raw = np.zeros(1062, dtype=np.int16)
        self.init_dds_touch_state_subscriber()
    


    def init_cameras(self):
        # initialize all cameras
        self.desired_stream_fps = self.args.desired_stream_fps
        
        # Resolution mapping for different camera types
        resolution_map = {
            "480p": (480, 640),
            "720p": (720, 1280), 
            "1080p": (1080, 1920)
        }
        
        self.head_camera_resolution = resolution_map[self.args.head_camera_res]
        self.head_view_resolution = resolution_map[self.args.head_camera_res]
        self.crop_size_w = 0
        self.crop_size_h = 0
        self.head_frame_res = (self.head_view_resolution[0] - self.crop_size_h, self.head_view_resolution[1] - 2 * self.crop_size_w)
        self.head_color_frame = np.zeros((self.head_frame_res[0], 2 * self.head_frame_res[1], 3), dtype=np.uint8)
        device_map = list_video_devices()
        head_camera_name = "3D USB Camera"
        device_path = find_device_path_by_name(device_map, head_camera_name)
        print(f"Head camera device path: {device_path}")
        self.head_cap = cv2.VideoCapture(device_path)
        self.head_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.head_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2 * self.head_camera_resolution[1])
        self.head_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.head_camera_resolution[0])
        self.head_cap.set(cv2.CAP_PROP_FPS, self.desired_stream_fps)
        
        if self.args.use_wrist_camera:
            self.wrist_camera_resolution = resolution_map[self.args.wrist_camera_res]
            self.wrist_view_resolution = resolution_map[self.args.wrist_camera_res]
            device_map = list_video_devices()
            wrist_camera_name = "Global Shutter Camera"
            self.wrist_left_color_frame = np.zeros((self.wrist_view_resolution[0], self.wrist_view_resolution[1], 3), dtype=np.uint8)
            self.wrist_right_color_frame = np.zeros_like(self.wrist_left_color_frame)
            wrist_paths = self._get_device_paths_by_name(device_map, wrist_camera_name)
            if len(wrist_paths) < 2:
                raise RuntimeError(f"Expected 2 wrist cameras for g1_inspire_wb, found {len(wrist_paths)}: {device_map}")
            left_path, right_path = self._select_wrist_cameras(wrist_paths)
            self.wrist_cap_left = self._create_wrist_capture(left_path)
            self.wrist_cap_right = self._create_wrist_capture(right_path)
            print(f"[wrist] Assigned left: {left_path}")
            print(f"[wrist] Assigned right: {right_path}")


    def _create_wrist_capture(self, device_path):
        """Create and configure a wrist camera VideoCapture."""
        cap = cv2.VideoCapture(device_path)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.wrist_camera_resolution[1])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.wrist_camera_resolution[0])
        cap.set(cv2.CAP_PROP_FPS, self.desired_stream_fps)
        return cap

    def _get_device_paths_by_name(self, device_map, name):
        device_paths = []
        for device_name, paths in device_map.items():
            if name in device_name:
                device_paths.append(paths[0])
        return device_paths

    def _select_wrist_cameras(self, device_paths):
        window_name = "Wrist Cam Preview"
        current_idx = 0
        selected_left = None
        selected_right = None
        cap = None
        print("[wrist] Type 'l' to set LEFT or 'r' to set RIGHT for current camera.")
        print("[wrist] Type 'q' to quit.")
        cmd_queue = queue.Queue()

        def _input_loop():
            while True:
                try:
                    cmd = input("> ").strip().lower()
                except EOFError:
                    cmd = "q"
                if cmd in ("l", "r", "q"):
                    cmd_queue.put(cmd)
        try:
            input_thread = threading.Thread(target=_input_loop, daemon=True)
            input_thread.start()
            while selected_left is None and selected_right is None:
                if cap is None:
                    cap = self._create_wrist_capture(device_paths[current_idx])

                ret, frame = cap.read()
                if ret and frame is not None:
                    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                    cv2.imshow(window_name, frame)

                try:
                    cmd = cmd_queue.get_nowait()
                except queue.Empty:
                    cmd = None

                if cmd == "l":
                    selected_left = device_paths[current_idx]
                elif cmd == "r":
                    selected_right = device_paths[current_idx]
                elif cmd == "q":
                    print("[wrist] Selection cancelled, defaulting to indices 0 and 1")
                    selected_left = device_paths[0]
                    selected_right = device_paths[1]
                cv2.waitKey(1)

            remaining_paths = [p for p in device_paths if p != selected_left and p != selected_right]
            if selected_left is None:
                selected_left = remaining_paths[0]
            elif selected_right is None:
                selected_right = remaining_paths[0]
        finally:
            if cap is not None:
                cap.release()
            cv2.destroyWindow(window_name)
        return selected_left, selected_right

    def head_camera_stream_thread(self):
        frame_duration = 1 / self.desired_stream_fps
        try:
            while self.running:
                start_time = time.time()
                ret, frame = self.head_cap.read()
                if 'g1' in self.args.embodiment:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                frame = cv2.resize(frame, (2 * self.head_frame_res[1], self.head_frame_res[0]))
                image_left = frame[:, :self.head_frame_res[1], :]
                image_right = frame[:, self.head_frame_res[1]:, :]
                if self.crop_size_w != 0:
                    bgr = np.hstack((image_left[self.crop_size_h:, self.crop_size_w:-self.crop_size_w],
                                    image_right[self.crop_size_h:, self.crop_size_w:-self.crop_size_w]))
                else:
                    bgr = np.hstack((image_left[self.crop_size_h:, :],
                                    image_right[self.crop_size_h:, :]))

                self.head_color_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                elapsed_time = time.time() - start_time
                sleep_time = frame_duration - elapsed_time
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            self.head_cap.release()

    def wrist_left_camera_stream_thread(self):
        frame_duration = 1 / self.desired_stream_fps
        try:
            while self.running:
                start_time = time.time()
                ret, frame = self.wrist_cap_left.read()
                if ret and frame is not None:
                    left_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self.wrist_left_color_frame = cv2.resize(left_rgb, (self.wrist_view_resolution[1], self.wrist_view_resolution[0]))
                elapsed_time = time.time() - start_time
                sleep_time = frame_duration - elapsed_time
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            self.wrist_cap_left.release()

    def wrist_right_camera_stream_thread(self):
        frame_duration = 1 / self.desired_stream_fps
        try:
            while self.running:
                start_time = time.time()
                ret, frame = self.wrist_cap_right.read()
                if ret and frame is not None:
                    right_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self.wrist_right_color_frame = cv2.resize(right_rgb, (self.wrist_view_resolution[1], self.wrist_view_resolution[0]))
                elapsed_time = time.time() - start_time
                sleep_time = frame_duration - elapsed_time
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            self.wrist_cap_right.release()

    
    def init_embodiment_states(self):
        self.body_pose_proprio = np.zeros(6)
        self.eef_pose_proprio = np.zeros(12)
        self.eef_to_body_pose_proprio = np.zeros(12)
        self.eef_link_proprio = np.zeros(30)  # 5*3*2, fingertip positions for both hands
        self.robot_joint_pos_proprio = np.zeros(29)
        self.left_eef_joint_pos_proprio = np.zeros(6)
        self.right_eef_joint_pos_proprio = np.zeros(6)
        self.left_eef_finger_force_proprio = np.zeros(6)
        self.right_eef_finger_force_proprio = np.zeros(6)
        # whole-hand tactile buffers (1062-dim, divided by 4095)
        self.left_tactile = np.zeros(1062, dtype=np.float32)
        self.right_tactile = np.zeros(1062, dtype=np.float32)
        # per-finger tactile buffers (flat, matching processed HDF5 structure)
        self.left_pinky_tactile = np.zeros(185, dtype=np.float32)
        self.right_pinky_tactile = np.zeros(185, dtype=np.float32)
        self.left_ring_tactile = np.zeros(185, dtype=np.float32)
        self.right_ring_tactile = np.zeros(185, dtype=np.float32)
        self.left_middle_tactile = np.zeros(185, dtype=np.float32)
        self.right_middle_tactile = np.zeros(185, dtype=np.float32)
        self.left_index_tactile = np.zeros(185, dtype=np.float32)
        self.right_index_tactile = np.zeros(185, dtype=np.float32)
        self.left_thumb_tactile = np.zeros(210, dtype=np.float32)
        self.right_thumb_tactile = np.zeros(210, dtype=np.float32)
        self.left_palm_tactile = np.zeros(112, dtype=np.float32)
        self.right_palm_tactile = np.zeros(112, dtype=np.float32)
        # F1 capacitive tactile buffers (37-dim whole hand, 5-dim per finger, 12-dim palm)
        self.left_tactile_cap = np.zeros(37, dtype=np.float32)
        self.right_tactile_cap = np.zeros(37, dtype=np.float32)
        self.left_pinky_tactile_cap = np.zeros(5, dtype=np.float32)
        self.right_pinky_tactile_cap = np.zeros(5, dtype=np.float32)
        self.left_ring_tactile_cap = np.zeros(5, dtype=np.float32)
        self.right_ring_tactile_cap = np.zeros(5, dtype=np.float32)
        self.left_middle_tactile_cap = np.zeros(5, dtype=np.float32)
        self.right_middle_tactile_cap = np.zeros(5, dtype=np.float32)
        self.left_index_tactile_cap = np.zeros(5, dtype=np.float32)
        self.right_index_tactile_cap = np.zeros(5, dtype=np.float32)
        self.left_thumb_tactile_cap = np.zeros(5, dtype=np.float32)
        self.right_thumb_tactile_cap = np.zeros(5, dtype=np.float32)
        self.left_palm_tactile_cap = np.zeros(12, dtype=np.float32)
        self.right_palm_tactile_cap = np.zeros(12, dtype=np.float32)
        # # wrist camera frame buffers (initialized for obs builder even before cameras start)
        # self.wrist_left_color_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # self.wrist_right_color_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def _setup_dds_interface(self, interface_name):
        """Set up CycloneDDS to use a specific network interface"""
        if not interface_name or 'CYCLONEDDS_URI' in os.environ:
            return
        
        config_content = f'''<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS xmlns="https://cdds.io/config" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="https://cdds.io/config https://raw.githubusercontent.com/eclipse-cyclonedds/cyclonedds/master/etc/cyclonedds.xsd">
    <Domain>
        <General>
            <Interfaces>
                <NetworkInterface name="{interface_name}"/>
            </Interfaces>
        </General>
    </Domain>
</CycloneDDS>'''
        
        fd, config_file = tempfile.mkstemp(suffix='.xml', prefix='cyclonedds_', text=True)
        os.close(fd)
        with open(config_file, 'w') as f:
            f.write(config_content)
        os.environ['CYCLONEDDS_URI'] = f'file://{config_file}'
        self._dds_config_file = config_file
        print(f"✓ Configured DDS network interface: {interface_name}")
    
    def init_dds_publisher(self):
        """Initialize DDS publisher for synchronized teleoperation data"""
        print("Initializing DDS publisher for synchronized teleoperation...")
        
        # Create DDS domain participant (domain 0)
        self.dds_participant = DomainParticipant(0)
        
        # Create synchronized teleoperation topic
        kTopicTeleopData = "rt/teleop/synchronized_data"
        
        self.teleop_data_type = TeleopDataWB
        print("Using TeleopDataWB for whole-body teleoperation")
        
        self.dds_topic_teleop = Topic(self.dds_participant, kTopicTeleopData, self.teleop_data_type)
        
        # Create data writer (publisher)
        self.dds_writer_teleop = DataWriter(self.dds_participant, self.dds_topic_teleop)
        
        print(f"✅ DDS publisher initialized on topic: {kTopicTeleopData}")
    
    def init_dds_robot_state_subscriber(self):
        """Initialize DDS subscriber for robot state"""
        print("Initializing DDS subscriber for robot state...")
        
        from cyclonedds.sub import DataReader
        from teleop_dds_msgs import G1RobotState
        
        kTopicRobotState = "rt/robot/state"
        self.dds_topic_robot_state = Topic(
            self.dds_participant,
            kTopicRobotState,
            G1RobotState,
        )
        self.dds_reader_robot_state = DataReader(self.dds_participant, self.dds_topic_robot_state)
        
        self.robot_state_thread = threading.Thread(target=self._robot_state_subscription_loop, daemon=True)
        self.robot_state_thread.start()
        
        print(f"✅ DDS robot state subscriber initialized on topic: {kTopicRobotState}")
    
    def init_dds_eef_state_subscriber(self):
        """Initialize DDS subscriber for EEF state (hand state)"""
        print("Initializing DDS subscriber for EEF state...")
        
        from cyclonedds.sub import DataReader
        from teleop_dds_msgs import EEFState
        
        # Create EEF state topic
        kTopicEEFState = "rt/robot/eef_state"
        self.dds_topic_eef_state = Topic(self.dds_participant, kTopicEEFState, EEFState)
        self.dds_reader_eef_state = DataReader(self.dds_participant, self.dds_topic_eef_state)
        
        # Start subscription thread
        self.eef_state_thread = threading.Thread(target=self._eef_state_subscription_loop, daemon=True)
        self.eef_state_thread.start()
        
        print(f"✅ DDS EEF state subscriber initialized on topic: {kTopicEEFState}")
    
    def _eef_state_subscription_loop(self):
        """DDS subscription loop for EEF state running in separate thread"""
        print("EEF state subscription loop started")
        
        while self.running:
            try:
                samples = self.dds_reader_eef_state.take(N=1)
                for sample in samples:
                    if sample is None:
                        continue
                    eef_state = {
                        'timestamp': sample.timestamp,
                        'joint_positions': np.array(sample.joint_positions),
                        'finger_forces': np.array(sample.finger_forces),
                        'hand_link_poses': np.array(sample.hand_link_poses),
                    }
                    with self.robot_eef_state_lock:
                        self.robot_eef_state = eef_state
                time.sleep(0.001)
                
            except Exception as e:
                print(f"Error in EEF state subscription loop: {e}")
                time.sleep(0.1)
        
        print("EEF state subscription loop ended")

    def init_dds_touch_state_subscriber(self):
        """Initialize DDS subscribers for Inspire hand touch topics."""
        print(f"Initializing DDS subscriber for Inspire hand touch state (hand_type={self.inspire_hand_type})...")
        try:
            from cyclonedds.sub import DataReader

            if self.inspire_hand_type == 'f1':
                from inspire_f1_sdk.inspire_dds import inspire_hand_f1_touch
                k_topic_left = "rt/inspire_hand_f1/touch/l"
                k_topic_right = "rt/inspire_hand_f1/touch/r"
                touch_msg_type = inspire_hand_f1_touch
            else:
                from inspire_sdkpy import inspire_dds
                k_topic_left = "rt/inspire_hand/touch/l"
                k_topic_right = "rt/inspire_hand/touch/r"
                touch_msg_type = inspire_dds.inspire_hand_touch

            self.dds_topic_touch_left = Topic(self.dds_participant, k_topic_left, touch_msg_type)
            self.dds_topic_touch_right = Topic(self.dds_participant, k_topic_right, touch_msg_type)
            self.left_touch_subscriber = DataReader(self.dds_participant, self.dds_topic_touch_left)
            self.right_touch_subscriber = DataReader(self.dds_participant, self.dds_topic_touch_right)

            self.touch_state_thread = threading.Thread(target=self._touch_state_subscription_loop, daemon=True)
            self.touch_state_thread.start()
            print(f"DDS Inspire touch subscribers initialized on topics: {k_topic_left}, {k_topic_right}")
        except Exception as e:
            self.left_touch_subscriber = None
            self.right_touch_subscriber = None
            print(f"Failed to initialize Inspire touch subscribers: {e}")

    def _flatten_touch_msg(self, msg):
        if self.inspire_hand_type == 'f1':
            return np.array(
                [getattr(msg, field, 0) for field in _INSPIRE_F1_TOUCH_RAW_FIELDS],
                dtype=np.uint16,
            )
        FIELD_SIZES = {
            "fingerone_tip_touch": 9, "fingerone_top_touch": 96, "fingerone_palm_touch": 80,
            "fingertwo_tip_touch": 9, "fingertwo_top_touch": 96, "fingertwo_palm_touch": 80,
            "fingerthree_tip_touch": 9, "fingerthree_top_touch": 96, "fingerthree_palm_touch": 80,
            "fingerfour_tip_touch": 9, "fingerfour_top_touch": 96, "fingerfour_palm_touch": 80,
            "fingerfive_tip_touch": 9, "fingerfive_top_touch": 96, "fingerfive_middle_touch": 9, "fingerfive_palm_touch": 96,
            "palm_touch": 112,
        }
        flat_values = []
        for field_name, expected_size in FIELD_SIZES.items():
            field_value = getattr(msg, field_name, None)
            if field_value is None:
                values = np.zeros(expected_size, dtype=np.int16)
            else:
                values = np.asarray(field_value, dtype=np.int16).reshape(-1)
            if values.size < expected_size:
                padded = np.zeros(expected_size, dtype=np.int16)
                padded[:values.size] = values
                values = padded
            elif values.size > expected_size:
                values = values[:expected_size]
            flat_values.append(values)
        return np.concatenate(flat_values)

    def _touch_state_subscription_loop(self):
        """Subscription loop for Inspire hand touch topics."""
        print("Inspire touch subscription loop started")
        while self.running:
            try:
                left_samples = self.left_touch_subscriber.take(N=1)
                for sample in left_samples:
                    if sample is not None:
                        with self.touch_state_lock:
                            self.left_touch_raw = self._flatten_touch_msg(sample)

                right_samples = self.right_touch_subscriber.take(N=1)
                for sample in right_samples:
                    if sample is not None:
                        with self.touch_state_lock:
                            self.right_touch_raw = self._flatten_touch_msg(sample)
                time.sleep(0.001)
            except Exception as e:
                print(f"Error in Inspire touch subscription loop: {e}")
                time.sleep(0.1)
        print("Inspire touch subscription loop ended")

    def init_dds_reset_command_publisher(self):
        """Initialize DDS publisher for reset commands"""
        print("Initializing DDS publisher for reset commands...")
        
        from teleop_dds_msgs import ResetCommand
        
        # Create reset command topic
        kTopicResetCommand = "rt/robot/reset_command"
        self.dds_topic_reset_command = Topic(self.dds_participant, kTopicResetCommand, ResetCommand)
        self.dds_writer_reset_command = DataWriter(self.dds_participant, self.dds_topic_reset_command)
        
        print(f"✅ DDS reset command publisher initialized on topic: {kTopicResetCommand}")
    
    def _robot_state_subscription_loop(self):
        """DDS subscription loop for robot state running in separate thread"""
        print("Robot state subscription loop started")
        
        while self.running:
            try:
                samples = self.dds_reader_robot_state.take(N=1)
                for sample in samples:
                    if sample is None:
                        continue
                    robot_state = {
                        'timestamp': sample.timestamp,
                        'torso_pose': np.array(sample.torso_pose),
                        'left_eef_pose': np.array(sample.left_end_effector_pose),
                        'right_eef_pose': np.array(sample.right_end_effector_pose),
                        'left_eef_to_torso_pose': np.array(sample.left_end_effector_to_torso_pose),
                        'right_eef_to_torso_pose': np.array(sample.right_end_effector_to_torso_pose),
                        'joint_positions': np.array(sample.joint_positions),
                        'joint_velocities': np.array(sample.joint_velocities),
                        'velocity_commands': np.array(sample.velocity_commands),
                        'imu_accelerometer': np.array(sample.imu_accelerometer),
                        'imu_gyroscope': np.array(sample.imu_gyroscope),
                        'imu_rpy': np.array(sample.imu_rpy),
                    }
                    with self.robot_state_lock:
                        self.robot_state = robot_state
                time.sleep(0.001)
                
            except Exception as e:
                print(f"Error in robot state subscription loop: {e}")
                time.sleep(0.1)
        
        print("Robot state subscription loop ended")
    

    def update_embodiment_proprio_states(self):
        with self.robot_state_lock:
            if self.robot_state is None:
                return
            self.body_pose_proprio = self.robot_state['torso_pose'].copy()
            right_eef_pose = self.robot_state['right_eef_pose'].copy()
            left_eef_pose = self.robot_state['left_eef_pose'].copy()
            right_eef_to_body = self.robot_state['right_eef_to_torso_pose'].copy()
            left_eef_to_body = self.robot_state['left_eef_to_torso_pose'].copy()
            self.robot_joint_pos_proprio = self.robot_state['joint_positions'].copy()
        # apply rotation remaps (same as data_collect)
        right_eef_rot = self.rpy_to_rot_mat(right_eef_pose[3:])
        right_eef_rot = right_eef_rot @ self.unified_to_unitree_right_eef_rot_remap.T
        right_eef_pose[3:] = self.rot_mat_to_rpy(right_eef_rot)
        left_eef_rot = self.rpy_to_rot_mat(left_eef_pose[3:])
        left_eef_rot = left_eef_rot @ self.unified_to_unitree_left_eef_rot_remap.T
        left_eef_pose[3:] = self.rot_mat_to_rpy(left_eef_rot)
        self.eef_pose_proprio = np.concatenate([right_eef_pose, left_eef_pose])
        right_rot = self.rpy_to_rot_mat(right_eef_to_body[3:])
        right_rot = right_rot @ self.unified_to_unitree_right_eef_rot_remap.T
        right_eef_to_body[3:] = self.rot_mat_to_rpy(right_rot)
        left_rot = self.rpy_to_rot_mat(left_eef_to_body[3:])
        left_rot = left_rot @ self.unified_to_unitree_left_eef_rot_remap.T
        left_eef_to_body[3:] = self.rot_mat_to_rpy(left_rot)
        self.eef_to_body_pose_proprio = np.concatenate([right_eef_to_body, left_eef_to_body])
        with self.robot_eef_state_lock:
            if self.robot_eef_state is None:
                return
            eef_link_raw = self.robot_eef_state['hand_link_poses'].copy()
            finger_forces = self.robot_eef_state.get('finger_forces', np.zeros(12))
            eef_joint_positions = self.robot_eef_state.get('joint_positions', np.zeros(12))
        right_eef_link = eef_link_raw[:15].reshape(-1, 3)
        left_eef_link = eef_link_raw[15:30].reshape(-1, 3)
        right_eef_link = (self.inspire_to_unified_eef[:3, :3] @ right_eef_link.T).T.flatten()
        left_eef_link = (self.inspire_to_unified_eef[:3, :3] @ left_eef_link.T).T.flatten()
        self.eef_link_proprio = np.concatenate([right_eef_link, left_eef_link])
        self.right_eef_finger_force_proprio = np.array(finger_forces[:6], dtype=np.float32)
        self.left_eef_finger_force_proprio = np.array(finger_forces[6:12], dtype=np.float32)
        self.right_eef_joint_pos_proprio = np.array(eef_joint_positions[:6], dtype=np.float32)
        self.left_eef_joint_pos_proprio = np.array(eef_joint_positions[6:12], dtype=np.float32)
        with self.touch_state_lock:
            left_raw = self.left_touch_raw.copy()
            right_raw = self.right_touch_raw.copy()
        if self.inspire_hand_type == 'f1':
            left_29 = _process_f1_touch_raw(left_raw)
            right_29 = _process_f1_touch_raw(right_raw)
            lt = _normalize_f1_touch(left_29)
            rt = _normalize_f1_touch(right_29)
            self.left_tactile_cap = lt
            self.right_tactile_cap = rt
            self.left_pinky_tactile_cap = lt[0:5]
            self.right_pinky_tactile_cap = rt[0:5]
            self.left_ring_tactile_cap = lt[5:10]
            self.right_ring_tactile_cap = rt[5:10]
            self.left_middle_tactile_cap = lt[10:15]
            self.right_middle_tactile_cap = rt[10:15]
            self.left_index_tactile_cap = lt[15:20]
            self.right_index_tactile_cap = rt[15:20]
            self.left_thumb_tactile_cap = lt[20:25]
            self.right_thumb_tactile_cap = rt[20:25]
            self.left_palm_tactile_cap = lt[25:37]
            self.right_palm_tactile_cap = rt[25:37]
        else:
            lt = left_raw.astype(np.float32) / 4095.0
            rt = right_raw.astype(np.float32) / 4095.0
            self.left_tactile = lt
            self.right_tactile = rt
            self.left_pinky_tactile = lt[:185]
            self.right_pinky_tactile = rt[:185]
            self.left_ring_tactile = lt[185:370]
            self.right_ring_tactile = rt[185:370]
            self.left_middle_tactile = lt[370:555]
            self.right_middle_tactile = rt[370:555]
            self.left_index_tactile = lt[555:740]
            self.right_index_tactile = rt[555:740]
            self.left_thumb_tactile = lt[740:950]
            self.right_thumb_tactile = rt[740:950]
            self.left_palm_tactile = lt[950:1062]
            self.right_palm_tactile = rt[950:1062]

    def send_reset_command(self):
        """Send reset command to robot controller via DDS"""
        if not hasattr(self, 'dds_writer_reset_command'):
            return
        from teleop_dds_msgs import ResetCommand
        msg = ResetCommand(
            timestamp=time.time(),
            reset_requested=True
        )
        self.dds_writer_reset_command.write(msg)
        print(f"Reset command sent to {self.embodiment} controller")
    
    def publish_wb_teleop_data(self, left_eef_pos, left_eef_rot, right_eef_pos, right_eef_rot, left_hand_joints, right_hand_joints, teleop_torso_rot_uni, teleop_torso_height, velocity_commands=None):
        """
        Publish synchronized whole-body teleoperation data via DDS (includes torso data)
        Args:
            left_eef_pos: 3D position of left end-effector
            left_eef_rot: RPY rotation of left end-effector
            right_eef_pos: 3D position of right end-effector
            right_eef_rot: RPY rotation of right end-effector
            left_hand_joints: 75D hand joints
            right_hand_joints: 75D hand joints
            teleop_torso_rot_uni: RPY rotation of torso (3D)
            teleop_torso_height: Height of torso (scalar)
            velocity_commands: 3D velocity [lin_vel_x, lin_vel_y, ang_vel_z] (optional)
        """
        # Convert RPY to rotation matrix
        left_rot_mat = self.rpy_to_rot_mat(left_eef_rot)
        right_rot_mat = self.rpy_to_rot_mat(right_eef_rot)
        
        # Construct 4x4 transformation matrices for arms
        left_arm_pose = np.eye(4)
        left_arm_pose[:3, :3] = left_rot_mat
        left_arm_pose[:3, 3] = left_eef_pos
        
        right_arm_pose = np.eye(4)
        right_arm_pose[:3, :3] = right_rot_mat
        right_arm_pose[:3, 3] = right_eef_pos

        if velocity_commands is None:
            vel_list = []
        else:
            vel_list = velocity_commands.tolist() if hasattr(velocity_commands, 'tolist') else list(velocity_commands)

        msg = TeleopDataWB(
            timestamp=time.time(),
            left_arm_pose=left_arm_pose.flatten().tolist(),
            right_arm_pose=right_arm_pose.flatten().tolist(),
            left_hand_pose=left_hand_joints.tolist(),
            right_hand_pose=right_hand_joints.tolist(),
            torso_rpy=teleop_torso_rot_uni.tolist() if hasattr(teleop_torso_rot_uni, 'tolist') else list(teleop_torso_rot_uni),
            torso_height=float(teleop_torso_height),
            velocity_commands=vel_list
        )
        self.dds_writer_teleop.write(msg)

    def policy_rollout(self):
        rollout_idx = self.rollout_counter % self.infer_interval
        if self.policy_class == 'HIT':
            if rollout_idx == 0:
                self.update_embodiment_proprio_states()
                qpos, curr_image = self._build_g1_hit_obs()
                with torch.no_grad():
                    a_hat = self.bc_model(qpos, curr_image)
                actions_np = a_hat.squeeze(0).cpu().detach().numpy()
                actions_np = self.hit_post_process(actions_np)
                self._process_g1_hit_action_trajectory(actions_np)
            self._execute_g1_action(rollout_idx)
        else:
            use_dream = self.args.dream_touch and self.has_dream_head
            if rollout_idx == 0:
                self.update_embodiment_proprio_states()
                obs_dict, obs_mask_dict = self._build_g1_obs()
                with torch.no_grad():
                    result = self.bc_model(obs_dict, self.embodiment, obs_mask_dict, infer_dream=use_dream)
                if use_dream:
                    self.act_dict, dream_dict = result
                    self._flush_dream_accum()
                    self._init_dream_accum(dream_dict)
                else:
                    self.act_dict = result
                self._process_g1_action_trajectory()
            self._execute_g1_action(rollout_idx)
            if use_dream and self._dream_accum is not None:
                self._record_dream_gt(rollout_idx)
        self.rollout_counter += 1

    def _build_g1_obs(self):
        """Build observation and mask dicts for g1_inspire_wb from current proprio state."""
        obs_dict = {}
        obs_mask_dict = {}
        # body_pose_proprio (6D)
        obs_dict['body_pose_proprio'] = torch.tensor(self.body_pose_proprio).float().to(self.device).unsqueeze(0)
        obs_mask_dict['body_pose_proprio'] = torch.ones(6).bool().to(self.device).unsqueeze(0)
        # eef_pose_proprio (12D absolute EEF pose)
        if 'eef_pose_proprio' in self.obs_keys:
            obs_dict['eef_pose_proprio'] = torch.tensor(self.eef_pose_proprio).float().to(self.device).unsqueeze(0)
            obs_mask_dict['eef_pose_proprio'] = torch.ones(12).bool().to(self.device).unsqueeze(0)
        # eef_to_body_pose: split or combined depending on model config
        if 'left_eef_to_body_pose_proprio' in self.obs_keys:
            obs_dict['right_eef_to_body_pose_proprio'] = torch.tensor(self.eef_to_body_pose_proprio[:6]).float().to(self.device).unsqueeze(0)
            obs_dict['left_eef_to_body_pose_proprio'] = torch.tensor(self.eef_to_body_pose_proprio[6:12]).float().to(self.device).unsqueeze(0)
            obs_mask_dict['right_eef_to_body_pose_proprio'] = torch.ones(6).bool().to(self.device).unsqueeze(0)
            obs_mask_dict['left_eef_to_body_pose_proprio'] = torch.ones(6).bool().to(self.device).unsqueeze(0)
        elif 'eef_to_body_pose_proprio' in self.obs_keys:
            obs_dict['eef_to_body_pose_proprio'] = torch.tensor(self.eef_to_body_pose_proprio).float().to(self.device).unsqueeze(0)
            obs_mask_dict['eef_to_body_pose_proprio'] = torch.ones(12).bool().to(self.device).unsqueeze(0)
        # eef_link_proprio: split or combined
        if 'left_eef_link_proprio' in self.obs_keys:
            obs_dict['right_eef_link_proprio'] = torch.tensor(self.eef_link_proprio[:15]).float().to(self.device).unsqueeze(0)
            obs_dict['left_eef_link_proprio'] = torch.tensor(self.eef_link_proprio[15:30]).float().to(self.device).unsqueeze(0)
            obs_mask_dict['right_eef_link_proprio'] = torch.ones(15).bool().to(self.device).unsqueeze(0)
            obs_mask_dict['left_eef_link_proprio'] = torch.ones(15).bool().to(self.device).unsqueeze(0)
        elif 'eef_link_proprio' in self.obs_keys:
            obs_dict['eef_link_proprio'] = torch.tensor(self.eef_link_proprio).float().to(self.device).unsqueeze(0)
            obs_mask_dict['eef_link_proprio'] = torch.ones(30).bool().to(self.device).unsqueeze(0)
        # main image
        main_frame = self.head_color_frame.copy()
        target_h, target_w = self.main_cam_size
        if main_frame.shape[:2] != (target_h, target_w):
            main_frame = cv2.resize(main_frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        main_image = torch.from_numpy(main_frame).float()
        main_image.div_(255.0)
        main_image = main_image.permute(2, 0, 1).to(self.device)
        obs_dict['main_image'] = main_image.unsqueeze(0)
        obs_mask_dict['main_image'] = torch.tensor([True]).to(self.device).unsqueeze(0)
        # wrist images (dual)
        if self.args.use_wrist_camera:
            target_h, target_w = self.wrist_cam_size
            if 'left_wrist_image' in self.obs_keys:
                left_frame = self.wrist_left_color_frame.copy()
                if left_frame.shape[1] != target_w or left_frame.shape[0] != target_h:
                    left_frame = cv2.resize(left_frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                left_wrist = torch.from_numpy(left_frame).float().div_(255.0)
                left_wrist = left_wrist.permute(2, 0, 1).to(self.device)
                obs_dict['left_wrist_image'] = left_wrist.unsqueeze(0)
                obs_mask_dict['left_wrist_image'] = torch.tensor([True]).to(self.device).unsqueeze(0)
            if 'right_wrist_image' in self.obs_keys:
                right_frame = self.wrist_right_color_frame.copy()
                if right_frame.shape[1] != target_w or right_frame.shape[0] != target_h:
                    right_frame = cv2.resize(right_frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                right_wrist = torch.from_numpy(right_frame).float().div_(255.0)
                right_wrist = right_wrist.permute(2, 0, 1).to(self.device)
                obs_dict['right_wrist_image'] = right_wrist.unsqueeze(0)
                obs_mask_dict['right_wrist_image'] = torch.tensor([True]).to(self.device).unsqueeze(0)
        # robot joint pos proprio (29-dim)
        if 'robot_joint_pos_proprio' in self.obs_keys:
            obs_dict['robot_joint_pos_proprio'] = torch.tensor(self.robot_joint_pos_proprio).float().to(self.device).unsqueeze(0)
            obs_mask_dict['robot_joint_pos_proprio'] = torch.ones(29).bool().to(self.device).unsqueeze(0)
        # eef joint pos proprio (6-dim each)
        if 'left_eef_joint_pos_proprio' in self.obs_keys:
            obs_dict['left_eef_joint_pos_proprio'] = torch.tensor(self.left_eef_joint_pos_proprio).float().to(self.device).unsqueeze(0)
            obs_mask_dict['left_eef_joint_pos_proprio'] = torch.ones(6).bool().to(self.device).unsqueeze(0)
        if 'right_eef_joint_pos_proprio' in self.obs_keys:
            obs_dict['right_eef_joint_pos_proprio'] = torch.tensor(self.right_eef_joint_pos_proprio).float().to(self.device).unsqueeze(0)
            obs_mask_dict['right_eef_joint_pos_proprio'] = torch.ones(6).bool().to(self.device).unsqueeze(0)
        # finger force proprio
        if 'left_eef_finger_force_proprio' in self.obs_keys:
            obs_dict['left_eef_finger_force_proprio'] = torch.tensor(self.left_eef_finger_force_proprio).float().to(self.device).unsqueeze(0)
            obs_mask_dict['left_eef_finger_force_proprio'] = torch.ones(6).bool().to(self.device).unsqueeze(0)
        if 'right_eef_finger_force_proprio' in self.obs_keys:
            obs_dict['right_eef_finger_force_proprio'] = torch.tensor(self.right_eef_finger_force_proprio).float().to(self.device).unsqueeze(0)
            obs_mask_dict['right_eef_finger_force_proprio'] = torch.ones(6).bool().to(self.device).unsqueeze(0)
        # tactile obs (per-finger)
        tactile_keys = [k for k in self.obs_keys if 'tactile' in k]
        for key in tactile_keys:
            buf = getattr(self, key, None)
            if buf is not None:
                obs_dict[key] = torch.tensor(buf).float().to(self.device).unsqueeze(0)
                obs_mask_dict[key] = torch.ones(buf.shape[0]).bool().to(self.device).unsqueeze(0)
        return obs_dict, obs_mask_dict

    def _process_g1_action_trajectory(self):
        """Process model output into teleop-ready trajectory for g1_inspire_wb."""
        body_pose_traj = self.act_dict['body_pose'].squeeze(0).cpu().detach().numpy()
        # eef_to_body: split or combined
        if 'left_eef_to_body_pose' in self.act_dict:
            right_eef_traj = self.act_dict['right_eef_to_body_pose'].squeeze(0).cpu().detach().numpy()
            left_eef_traj = self.act_dict['left_eef_to_body_pose'].squeeze(0).cpu().detach().numpy()
        else:
            combined = self.act_dict['eef_to_body_pose'].squeeze(0).cpu().detach().numpy()
            right_eef_traj = combined[:, :6]
            left_eef_traj = combined[:, 6:]
        # eef_link: split or combined
        if 'left_eef_link_pose' in self.act_dict:
            right_link_traj = self.act_dict['right_eef_link_pose'].squeeze(0).cpu().detach().numpy()
            left_link_traj = self.act_dict['left_eef_link_pose'].squeeze(0).cpu().detach().numpy()
        else:
            combined = self.act_dict['eef_link_pose'].squeeze(0).cpu().detach().numpy()
            right_link_traj = combined[:, :15]
            left_link_traj = combined[:, 15:]
        vel_traj = self.act_dict['velocity_commands'].squeeze(0).cpu().detach().numpy()
        self.command_traj_dict = {
            'body_pose': body_pose_traj,
            'right_eef_to_body': right_eef_traj,
            'left_eef_to_body': left_eef_traj,
            'right_eef_link': right_link_traj,
            'left_eef_link': left_link_traj,
            'velocity_commands': vel_traj,
        }

    def _init_dream_accum(self, dream_dict):
        """Start a new accumulation window: store dream predictions and allocate GT buffers."""
        horizon = self.infer_interval
        accum = {}
        for key, val in dream_dict.items():
            accum[f'dream_{key}'] = val.squeeze(0).cpu().numpy()
        if self.inspire_hand_type == 'f1':
            accum['gt_left_tactile'] = np.zeros((horizon, 37), dtype=np.float32)
            accum['gt_right_tactile'] = np.zeros((horizon, 37), dtype=np.float32)
        else:
            accum['gt_left_tactile'] = np.zeros((horizon, 1062), dtype=np.float32)
            accum['gt_right_tactile'] = np.zeros((horizon, 1062), dtype=np.float32)
        accum['gt_left_force'] = np.zeros((horizon, 6), dtype=np.float32)
        accum['gt_right_force'] = np.zeros((horizon, 6), dtype=np.float32)
        accum['timestamps'] = np.zeros(horizon, dtype=np.float64)
        h, w = self.head_color_frame.shape[:2]
        accum['head_cam'] = np.zeros((horizon, h, w, 3), dtype=np.uint8)
        ema_teachers = self.bc_model.model.ema_teachers[self.embodiment] if self.embodiment in self.bc_model.model.ema_teachers else {}
        for key in self.dream_keys:
            if not self.dream_is_latent.get(key, False):
                continue
            if key not in ema_teachers or key not in _TACTILE_KEY_SLICE:
                continue
            latent_dim = dream_dict[key].shape[-1]
            accum[f'gt_latent_{key}'] = np.zeros((horizon, latent_dim), dtype=np.float32)
        accum['rollout_counter'] = self.rollout_counter
        self._dream_accum = accum

    def _record_dream_gt(self, step_idx):
        """Record current GT tactile, force, and head cam into the accumulation buffer."""
        if self.inspire_hand_type == 'f1':
            with self.touch_state_lock:
                left_raw = self.left_touch_raw.copy()
                right_raw = self.right_touch_raw.copy()
            self._dream_accum['gt_left_tactile'][step_idx] = _normalize_f1_touch(
                _process_f1_touch_raw(left_raw))
            self._dream_accum['gt_right_tactile'][step_idx] = _normalize_f1_touch(
                _process_f1_touch_raw(right_raw))
        else:
            with self.touch_state_lock:
                lt = self.left_touch_raw.astype(np.float32) / 4095.0
                rt = self.right_touch_raw.astype(np.float32) / 4095.0
            self._dream_accum['gt_left_tactile'][step_idx] = lt
            self._dream_accum['gt_right_tactile'][step_idx] = rt
        with self.robot_eef_state_lock:
            eef = self.robot_eef_state
        if eef is not None:
            finger_forces = eef.get('finger_forces', np.zeros(12))
            self._dream_accum['gt_left_force'][step_idx] = np.array(finger_forces[6:12], dtype=np.float32)
            self._dream_accum['gt_right_force'][step_idx] = np.array(finger_forces[:6], dtype=np.float32)
        else:
            self._dream_accum['gt_left_force'][step_idx] = self.left_eef_finger_force_proprio
            self._dream_accum['gt_right_force'][step_idx] = self.right_eef_finger_force_proprio
        self._dream_accum['head_cam'][step_idx] = self.head_color_frame.copy()
        self._dream_accum['timestamps'][step_idx] = time.time()
        ema_teachers = self.bc_model.model.ema_teachers[self.embodiment] if self.embodiment in self.bc_model.model.ema_teachers else {}
        for key in self.dream_keys:
            if not self.dream_is_latent.get(key, False) or key not in ema_teachers or key not in _TACTILE_KEY_SLICE:
                continue
            if self.inspire_hand_type == 'f1':
                continue
            with self.touch_state_lock:
                lt_raw = self.left_touch_raw.astype(np.float32) / 4095.0
                rt_raw = self.right_touch_raw.astype(np.float32) / 4095.0
            hand, start, end = _TACTILE_KEY_SLICE[key]
            tactile = lt_raw[start:end] if hand == 'left' else rt_raw[start:end]
            with torch.no_grad():
                gt_tensor = torch.from_numpy(tactile).float().to(self.device).unsqueeze(0)
                gt_latent = ema_teachers[key](gt_tensor)
            self._dream_accum[f'gt_latent_{key}'][step_idx] = gt_latent.cpu().numpy().squeeze(0)

    def _flush_dream_accum(self):
        """Save the accumulated dream window to disk (synchronous). No-op if empty."""
        if self._dream_accum is None:
            return
        path = os.path.join(self.dream_touch_save_dir, f'step_{self.dream_save_counter:06d}.npz')
        np.savez(path, **self._dream_accum)
        self.dream_save_counter += 1
        self._dream_accum = None

    # ---- HIT observation / action helpers ----

    def _get_hit_proprio_value(self, obs_name):
        """Map an observation_name from HIT YAML to the corresponding runtime array."""
        mapping = {
            'proprioceptions/body_proprio': lambda: self.body_pose_proprio,
            'proprioceptions/eef_proprio': lambda: self.eef_pose_proprio,
            'proprioceptions/left_eef_to_body_proprio': lambda: self.eef_to_body_pose_proprio[6:12],
            'proprioceptions/right_eef_to_body_proprio': lambda: self.eef_to_body_pose_proprio[:6],
            'proprioceptions/left_eef_link_proprio': lambda: self.eef_link_proprio[15:30],
            'proprioceptions/right_eef_link_proprio': lambda: self.eef_link_proprio[:15],
            'proprioceptions/robot_joint_pos_proprio': lambda: self.robot_joint_pos_proprio,
            'proprioceptions/left_eef_joint_pos_proprio': lambda: self.left_eef_joint_pos_proprio,
            'proprioceptions/right_eef_joint_pos_proprio': lambda: self.right_eef_joint_pos_proprio,
            'proprioceptions/left_eef_finger_force_proprio': lambda: self.left_eef_finger_force_proprio,
            'proprioceptions/right_eef_finger_force_proprio': lambda: self.right_eef_finger_force_proprio,
            'proprioceptions/other/left_touch': lambda: self.left_tactile,
            'proprioceptions/other/right_touch': lambda: self.right_tactile,
        }
        fn = mapping.get(obs_name)
        if fn is None:
            raise ValueError(f"Unknown observation name for HIT rollout: {obs_name}")
        return fn()

    def _build_g1_hit_obs(self):
        """Build qpos tensor and image tensor for HIT inference on g1_inspire_wb."""
        # --- qpos ---
        obs_parts = [self._get_hit_proprio_value(name) for name in self.hit_observation_names]
        qpos_np = np.concatenate(obs_parts, axis=-1).astype(np.float32)
        qpos_np = self.hit_pre_process(qpos_np)
        qpos = torch.from_numpy(qpos_np).float().to(self.device).unsqueeze(0)

        # --- images ---
        main_frame = self.head_color_frame.copy()

        images = {}
        for cam_name in self.hit_camera_names:
            if cam_name == 'main_left':
                w_half = main_frame.shape[1] // 2
                img = main_frame[:, :w_half, :]
            elif cam_name == 'main_right':
                w_half = main_frame.shape[1] // 2
                img = main_frame[:, w_half:, :]
            elif cam_name == 'wrist_left':
                img = self.wrist_left_color_frame.copy()
            elif cam_name == 'wrist_right':
                img = self.wrist_right_color_frame.copy()
            else:
                raise ValueError(f"Unknown camera name: {cam_name}")
            if cam_name in ('main_left', 'main_right'):
                target_h, main_w = self.hit_main_cam_size
                target_w = main_w // 2
            else:
                target_h, target_w = self.hit_wrist_cam_size
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            img_tensor = torch.from_numpy(img).float().div_(255.0)
            img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW
            images[cam_name] = img_tensor

        if len({tuple(img.shape) for img in images.values()}) == 1:
            curr_image = torch.stack(list(images.values()), dim=0).to(self.device).unsqueeze(0)
        else:
            curr_image = {
                name: img.to(self.device).unsqueeze(0) for name, img in images.items()
            }
        return qpos, curr_image

    def _process_g1_hit_action_trajectory(self, actions_np):
        """Split flat denormalized action array (chunk_size, action_dim) into trajectory dict.

        Action order matches action_name in HIT YAML:
          actions/body(6), actions/left_eef_to_body(6), actions/right_eef_to_body(6),
          actions/left_eef_link(15), actions/right_eef_link(15), actions/velocity_commands(3)
        """
        action_dim_map = {
            'actions/body': 6,
            'actions/left_eef_to_body': 6,
            'actions/right_eef_to_body': 6,
            'actions/left_eef_link': 15,
            'actions/right_eef_link': 15,
            'actions/velocity_commands': 3,
        }
        offset = 0
        parsed = {}
        for name in self.hit_action_names:
            dim = action_dim_map[name]
            parsed[name] = actions_np[:, offset:offset + dim]
            offset += dim

        self.command_traj_dict = {
            'body_pose': parsed['actions/body'],
            'right_eef_to_body': parsed.get('actions/right_eef_to_body', np.zeros((actions_np.shape[0], 6))),
            'left_eef_to_body': parsed.get('actions/left_eef_to_body', np.zeros((actions_np.shape[0], 6))),
            'right_eef_link': parsed.get('actions/right_eef_link', np.zeros((actions_np.shape[0], 15))),
            'left_eef_link': parsed.get('actions/left_eef_link', np.zeros((actions_np.shape[0], 15))),
            'velocity_commands': parsed.get('actions/velocity_commands', np.zeros((actions_np.shape[0], 3))),
        }

    def _eef_link_to_hand_joints(self, eef_link_15d):
        """Convert 15D fingertip positions (5 fingers x 3D) to 75D hand joint array."""
        hand_25x3 = np.zeros((25, 3))
        hand_25x3[4] = eef_link_15d[0:3]    # thumb
        hand_25x3[9] = eef_link_15d[3:6]    # index
        hand_25x3[14] = eef_link_15d[6:9]   # middle
        hand_25x3[19] = eef_link_15d[9:12]  # ring
        hand_25x3[24] = eef_link_15d[12:15] # pinky
        unified_to_inspire = self.inspire_to_unified_eef[:3, :3].T
        return (unified_to_inspire @ hand_25x3.T).T.flatten()

    def _execute_g1_action(self, rollout_idx):
        """Send g1_inspire_wb action at given trajectory index as DDS teleop command."""
        body_pose = self.command_traj_dict['body_pose'][rollout_idx]
        left_eef = self.command_traj_dict['left_eef_to_body'][rollout_idx]
        right_eef = self.command_traj_dict['right_eef_to_body'][rollout_idx]
        left_link = self.command_traj_dict['left_eef_link'][rollout_idx]
        right_link = self.command_traj_dict['right_eef_link'][rollout_idx]
        # torso
        torso_rot = body_pose[3:6].copy()
        torso_height = body_pose[2] + 0.75
        # right EEF: offsets + rotation remap (same as teleop in data_collect)
        right_pos = right_eef[:3].copy()
        right_pos[0] += 0.15
        right_pos[2] += 0.45
        right_rot = self.rpy_to_rot_mat(right_eef[3:6]) @ self.unified_to_unitree_right_eef_rot_remap
        right_rot_rpy = self.rot_mat_to_rpy(right_rot)
        # left EEF
        left_pos = left_eef[:3].copy()
        left_pos[0] += 0.15
        left_pos[2] += 0.45
        left_rot = self.rpy_to_rot_mat(left_eef[3:6]) @ self.unified_to_unitree_left_eef_rot_remap
        left_rot_rpy = self.rot_mat_to_rpy(left_rot)
        # hand joints from fingertip positions
        right_hand_joints = self._eef_link_to_hand_joints(right_link)
        left_hand_joints = self._eef_link_to_hand_joints(left_link)
        # velocity commands from inferred model
        vel_cmds = None
        if self.args.send_velocity_commands and 'velocity_commands' in self.command_traj_dict:
            vel_cmds = self.command_traj_dict['velocity_commands'][rollout_idx]
        self.publish_wb_teleop_data(
            left_pos, left_rot_rpy, right_pos, right_rot_rpy,
            left_hand_joints, right_hand_joints,
            torso_rot, torso_height, vel_cmds
        )

    def init_policy(self):
        self.policy_class = self.args.policy_class
        model_path = self.args.model_path
        self.has_dream_head = False

        if self.policy_class == 'MXT':
            self._init_mxt_policy(model_path)
        elif self.policy_class == 'HIT':
            self._init_hit_policy(model_path)
        else:
            raise NotImplementedError(f"Unsupported policy_class: {self.policy_class}")

    def _init_mxt_policy(self, model_path):
        with open(os.path.join(model_path, 'all_configs.json'), 'r') as f:
            saved_config = json.load(f)
        self.main_cam_size = _mxt_camera_size(saved_config, 'main')
        self.wrist_cam_size = _mxt_camera_size(saved_config, 'wrist')
        embodiment_config_path = self.args.embodiment_config_path
        transformer_trunk_config_path = self.args.trunk_config_path
        with open(embodiment_config_path, 'r') as f:
            emb_dict = _mxt_inference_config(yaml.load(f, Loader=yaml.FullLoader))
        with open(transformer_trunk_config_path, 'r') as f:
            transformer_dict = yaml.load(f, Loader=yaml.FullLoader)

        stats_path = os.path.join(model_path, 'dataset_stats.pkl')
        with open(stats_path, 'rb') as f:
            stats_dict = pickle.load(f)
        share_cross_attn = False
        policy_config = {
            'norm_stats': stats_dict, 
            "embodiment_args_dict": emb_dict,
            "transformer_args": transformer_dict,
            "share_cross_attn": share_cross_attn,
            }
        policy = make_policy('MXT', policy_config)
        policy.deserialize(
            torch.load(
                f'{model_path}/policy_last.ckpt',
                map_location=self.device,
                weights_only=True,
            ),
            mode='strict',
        )
        policy.to(self.device)
        policy.eval()
        actual_device = next(policy.parameters()).device
        print(f'loaded MXT model from {model_path} on {actual_device}')
        self.bc_model = policy
        self.obs_keys = [k for k in emb_dict[self.embodiment]['tokenizer'].keys()
                         if 'proprio' in k or 'image' in k or 'tactile' in k]
        self.action_keys = list(emb_dict[self.embodiment]['action_head'].keys())
        print(f'Obs keys: {self.obs_keys}')
        print(f'Action keys: {self.action_keys}')

        dream_head_cfg = emb_dict[self.embodiment].get('dream_head', {})
        self.dream_keys = list(dream_head_cfg.keys())
        self.has_dream_head = len(self.dream_keys) > 0
        if self.args.dream_touch and self.has_dream_head:
            self.dream_is_latent = {
                k: ('tactile' in k and 'tactile_cap' not in k and not dream_head_cfg[k].get('dream_raw', False))
                for k in self.dream_keys
            }
            save_dir = self.args.dream_touch_save_dir or os.path.join(model_path, 'dream_touch_results')
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.dream_touch_save_dir = os.path.join(save_dir, ts)
            os.makedirs(self.dream_touch_save_dir, exist_ok=True)
            self.dream_save_counter = 0
            self._dream_accum = None
            print(f'Dream touch saving enabled -> {self.dream_touch_save_dir}')
            print(f'Dream keys: {self.dream_keys}')
            latent_keys = [k for k, v in self.dream_is_latent.items() if v]
            if latent_keys:
                print(f'Latent (EMA) dream keys (will encode GT): {latent_keys}')

    def _init_hit_policy(self, model_path):
        config_path = os.path.join(model_path, 'all_configs.json')
        with open(config_path, 'r') as f:
            all_config = json.load(f)
        policy_class = all_config['policy_class']
        policy_config = all_config['policy_config']

        stats_path = os.path.join(model_path, 'dataset_stats.pkl')
        with open(stats_path, 'rb') as f:
            stats_dict = pickle.load(f)
        self.hit_pre_process = lambda s: (s - stats_dict['qpos_mean']) / stats_dict['qpos_std']
        self.hit_post_process = lambda a: a * stats_dict['action_std'] + stats_dict['action_mean']

        policy = make_policy(policy_class, policy_config)
        policy.load_state_dict(torch.load(f'{model_path}/policy_last.ckpt', map_location=self.device))
        policy.to(self.device)
        policy.eval()
        actual_device = next(policy.parameters()).device
        print(f'loaded HIT model from {model_path} on {actual_device}')
        self.bc_model = policy

        self.hit_data_config = getattr(self.args, 'hit_data_config', None)
        if self.hit_data_config is None:
            hit_config_path = self.args.hit_config_path
            if not hit_config_path and 'resolved_data_config' in all_config:
                self.hit_data_config = all_config['resolved_data_config']
            else:
                hit_config_path = hit_config_path or all_config.get('config', '')
                with open(hit_config_path, 'r') as f:
                    self.hit_data_config = yaml.safe_load(f)
        self.hit_camera_names = self.hit_data_config['camera_names']
        self.hit_observation_names = self.hit_data_config['observation_name']
        self.hit_action_names = self.hit_data_config['action_name']
        self.hit_main_cam_size, self.hit_wrist_cam_size = _hit_camera_sizes(all_config)
        print(f'HIT cameras: {self.hit_camera_names}')
        print(f'HIT observations: {self.hit_observation_names}')
        print(f'HIT actions: {self.hit_action_names}')
        print(f'HIT main image size (H, W): {self.hit_main_cam_size}; wrist: {self.hit_wrist_cam_size}')

    def on_press_key(self, key):
        try:
            if not self.on_reset:
                if key.char == '1':
                    self.send_reset_command()
                    self.on_reset = True
                    self.on_rollout = False
            if self.on_reset:
                if key.char == '2':
                    self.on_rollout = True
                    self.on_reset = False
            if self.on_rollout:
                if key.char == '3':
                    self.pause_commands = True
                    print('Paused commands. Press 2 to resume.')
            if self.on_rollout and self.pause_commands:
                if key.char == '2':
                    self.pause_commands = False
        except AttributeError:
            # Handle special keys (like function keys, arrow keys, etc.)
            pass  #

    def keyboard_listener_thread(self):
        with keyboard.Listener(on_press=self.on_press_key) as listener:
            listener.join()

    def run(self):
        """Main loop for policy rollout and teleoperation publishing"""
        print("HTD Policy Rollout with DDS Teleoperation")
        print(f"Control frequency: {self.args.control_freq} Hz")
        print(f"Embodiment: {self.args.embodiment}")
        
        head_camera_streaming_thread = threading.Thread(target=self.head_camera_stream_thread, daemon=True)
        head_camera_streaming_thread.start()
        if self.args.use_wrist_camera:
            threading.Thread(target=self.wrist_left_camera_stream_thread, daemon=True).start()
            threading.Thread(target=self.wrist_right_camera_stream_thread, daemon=True).start()

        keyboard_listener_thread = threading.Thread(target=self.keyboard_listener_thread, daemon=True)
        keyboard_listener_thread.start()

        # Main control loop
        loop_period = 1.0 / self.args.control_freq
        
        try:
            while self.running:
                loop_start = time.time()
                if self.on_reset:
                    self.rollout_counter = 0
                elif self.on_rollout:
                    if not self.pause_commands:
                        self.policy_rollout()
                # Maintain loop rate
                elapsed = time.time() - loop_start
                sleep_time = loop_period - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                elif elapsed > loop_period * 1.5:
                    print(f"Warning: Control loop exceeded target rate: {elapsed:.4f}s > {loop_period:.4f}s")
                    
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received, shutting down...")
            self.running = False

    def rot_mat_to_rpy(self, R):
        """
        Convert a rotation matrix to Euler angles (roll, pitch, yaw) with ZYX order.
        This method is more numerically stable, especially near singularities.
        """
        sy = -R[2, 0]
        singular_threshold = 1e-6  # Threshold to check for singularity
        cy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)

        # Handle singularity
        if cy < singular_threshold:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(sy, cy)
            z = 0  # Yaw is indeterminate in this case
        else:
            x = np.arctan2(R[2, 1], R[2, 2])
            y = np.arctan2(sy, cy)
            z = np.arctan2(R[1, 0], R[0, 0])

        return np.array([x, y, z])

    def rpy_to_rot_mat(self, rpy):
        """
        Convert Euler angles (roll, pitch, yaw) with ZYX order to a rotation matrix.
        """
        x, y, z = rpy
        cx, sx = np.cos(x), np.sin(x)
        cy, sy = np.cos(y), np.sin(y)
        cz, sz = np.cos(z), np.sin(z)

        R = np.array([
            [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
            [-sy, cy * sx, cx * cy]
        ])
        return R

    def close(self):
        """Clean shutdown of data collector"""
        self.running = False

        if hasattr(self, '_dream_accum') and self._dream_accum is not None:
            self._flush_dream_accum()

        # Clean up DDS resources
        if hasattr(self, 'dds_participant'):
            try:
                # For cyclonedds, delete writer and topic first, then participant
                if hasattr(self, 'dds_writer_teleop'):
                    del self.dds_writer_teleop
                if hasattr(self, 'dds_topic_teleop'):
                    del self.dds_topic_teleop
                del self.dds_participant
                print("DDS resources cleaned up")
            except Exception as e:
                print(f"Error cleaning up DDS: {e}")
        
        # Clean up temporary config file
        if hasattr(self, '_dds_config_file') and os.path.exists(self._dds_config_file):
            try:
                if tempfile.gettempdir() in self._dds_config_file:
                    os.unlink(self._dds_config_file)
            except Exception:
                pass
        

def signal_handler(sig, frame):
    print('\npressed Ctrl+C! exiting...')
    # Force immediate exit - don't wait for cleanup
    import os
    os._exit(0)

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def _validate_policy_rollout_args(parser, args):
    """Validate policy artifacts and configs before initializing cameras or DDS."""
    if args.replay:
        parser.error(
            "--replay is not supported by the HTD g1_inspire_wb rollout; "
            "use live MXT or HIT policy inference"
        )

    if args.policy_class == 'HIT':
        policy_source_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'htd_policy')
        config_aliases = {
            'dream_touch_scripts/hit/g1_inspire_wb_visual_proprio.yaml': 'visual.yaml',
            'dream_touch_scripts/hit/g1_inspire_wb_visual_proprio_touch.yaml': 'touch.yaml',
            'dream_touch_scripts/hit/g1_inspire_wb_visual_proprio_walk.yaml': 'visual_walk.yaml',
            'dream_touch_scripts/hit/g1_inspire_wb_visual_proprio_touch_walk.yaml': 'touch_walk.yaml',
        }
        if not isinstance(args.model_path, str) or not args.model_path:
            parser.error("--model_path is required for HIT policy rollout")

        artifact_config_path = os.path.join(args.model_path, 'all_configs.json')
        required_artifact_paths = [
            artifact_config_path,
            os.path.join(args.model_path, 'dataset_stats.pkl'),
            os.path.join(args.model_path, 'policy_last.ckpt'),
        ]
        missing_artifact_paths = [
            path for path in required_artifact_paths if not os.path.isfile(path)
        ]
        if missing_artifact_paths:
            parser.error(
                "HIT --model_path is missing required artifact files: "
                f"{missing_artifact_paths}"
            )
        try:
            with open(artifact_config_path, 'r') as f:
                artifact_config = json.load(f)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            parser.error(f"invalid HIT artifact metadata {artifact_config_path}: {exc}")
        if not isinstance(artifact_config, dict):
            parser.error(
                f"HIT artifact metadata must be a JSON object: {artifact_config_path}"
            )
        if artifact_config.get('policy_class') != 'HIT':
            parser.error(
                "HIT artifact metadata must declare policy_class='HIT': "
                f"{artifact_config_path}"
            )
        policy_config = artifact_config.get('policy_config')
        if not isinstance(policy_config, dict):
            parser.error(
                f"HIT artifact policy_config must be a JSON object: "
                f"{artifact_config_path}"
            )
        try:
            _, wrist_size = _hit_camera_sizes(artifact_config)
        except ValueError as exc:
            parser.error(str(exc))
        for axis, recorded_size in zip(('height', 'width'), wrist_size):
            requested_size = getattr(args, f'wrist_cam_{axis}', None)
            if requested_size is not None and requested_size != recorded_size:
                parser.error(f'--wrist_cam_{axis} must match the recorded training size {recorded_size}')

        embedded_config = artifact_config.get('resolved_data_config')
        if 'resolved_data_config' in artifact_config and not isinstance(embedded_config, dict):
            parser.error('HIT resolved_data_config must be a JSON object')
        if not args.hit_config_path and embedded_config is not None:
            hit_config_path = '<embedded resolved_data_config>'
            hit_config = embedded_config
        else:
            hit_config_path = args.hit_config_path or artifact_config.get('config')
            if not isinstance(hit_config_path, str) or not hit_config_path:
                parser.error(
                    '--hit_config_path is required when the HIT artifact has neither '
                    'embedded data configuration nor a usable config path'
                )
            if not os.path.isfile(hit_config_path) and hit_config_path in config_aliases:
                hit_config_path = os.path.join(policy_source_dir, 'configs', 'act', config_aliases[hit_config_path])
            if not os.path.isfile(hit_config_path):
                parser.error(f'HIT config file not found: {hit_config_path}')
            try:
                with open(hit_config_path, 'r') as f:
                    hit_config = yaml.safe_load(f)
            except (OSError, UnicodeError, yaml.YAMLError) as exc:
                parser.error(f'invalid HIT config {hit_config_path}: {exc}')
            if not isinstance(hit_config, dict):
                parser.error(f'HIT config must be a YAML mapping: {hit_config_path}')

        camera_names = hit_config.get('camera_names')
        observation_names = hit_config.get('observation_name')
        action_names = hit_config.get('action_name')
        for field_name, values in (
            ('observation_name', observation_names),
            ('action_name', action_names),
        ):
            if (
                not isinstance(values, list)
                or not values
                or any(not isinstance(value, str) for value in values)
                or len(values) != len(set(values))
            ):
                parser.error(
                    f"HIT {field_name} must be a nonempty list of unique strings: "
                    f"{hit_config_path}"
                )

        observation_dims = {
            'proprioceptions/body_proprio': 6,
            'proprioceptions/eef_proprio': 12,
            'proprioceptions/left_eef_to_body_proprio': 6,
            'proprioceptions/right_eef_to_body_proprio': 6,
            'proprioceptions/left_eef_link_proprio': 15,
            'proprioceptions/right_eef_link_proprio': 15,
            'proprioceptions/robot_joint_pos_proprio': 29,
            'proprioceptions/left_eef_joint_pos_proprio': 6,
            'proprioceptions/right_eef_joint_pos_proprio': 6,
            'proprioceptions/left_eef_finger_force_proprio': 6,
            'proprioceptions/right_eef_finger_force_proprio': 6,
            'proprioceptions/other/left_touch': 1062,
            'proprioceptions/other/right_touch': 1062,
        }
        action_dims = {
            'actions/body': 6,
            'actions/left_eef_to_body': 6,
            'actions/right_eef_to_body': 6,
            'actions/left_eef_link': 15,
            'actions/right_eef_link': 15,
            'actions/velocity_commands': 3,
        }
        unknown_observations = [
            name for name in observation_names if name not in observation_dims
        ]
        if (getattr(args, 'inspire_hand_type', 'dftp') == 'f1'
                and {'proprioceptions/other/left_touch', 'proprioceptions/other/right_touch'}.intersection(observation_names)):
            parser.error('HIT DFTP tactile observations require --inspire_hand_type dftp')
        unknown_actions = [name for name in action_names if name not in action_dims]
        if unknown_observations:
            parser.error(
                f"unsupported G1 HIT observation_name entries in {hit_config_path}: "
                f"{unknown_observations}"
            )
        if unknown_actions:
            parser.error(
                f"unsupported G1 HIT action_name entries in {hit_config_path}: "
                f"{unknown_actions}"
            )
        if 'actions/body' not in action_names:
            parser.error(
                "G1 HIT action_name must include actions/body because rollout "
                f"always publishes a body pose: {hit_config_path}"
            )

        allowed_camera_names = {
            'main_left', 'main_right', 'wrist_left', 'wrist_right'
        }
        if (
            not isinstance(camera_names, list)
            or not camera_names
            or any(not isinstance(name, str) for name in camera_names)
            or len(camera_names) != len(set(camera_names))
        ):
            parser.error(
                f"HIT camera_names must be a nonempty list of unique strings: "
                f"{hit_config_path}"
            )
        unsupported = [
            name for name in camera_names if name not in allowed_camera_names
        ]
        if unsupported:
            parser.error(
                f"unsupported G1 HIT camera_names in {hit_config_path}: {unsupported}"
            )
        if camera_names[:2] != ['main_left', 'main_right']:
            parser.error(
                "G1 HIT camera_names must start with main_left, main_right in "
                f"that order: {hit_config_path}"
            )

        artifact_camera_names = policy_config.get('camera_names')
        if camera_names != artifact_camera_names:
            parser.error(
                "HIT YAML camera_names do not match the checkpoint artifact "
                f"camera order: yaml={camera_names}, artifact={artifact_camera_names}"
            )

        backbone_map = hit_config.get('backbone_map')
        if (
            not isinstance(backbone_map, list)
            or len(backbone_map) != len(camera_names)
            or any(
                not isinstance(index, int) or isinstance(index, bool)
                for index in backbone_map
            )
        ):
            parser.error(
                f"HIT backbone_map must contain one integer per camera: "
                f"{hit_config_path}"
            )
        if backbone_map != policy_config.get('backbone_map'):
            parser.error(
                "HIT YAML backbone_map does not match the checkpoint artifact: "
                f"yaml={backbone_map}, artifact={policy_config.get('backbone_map')}"
            )

        expected_state_dim = sum(observation_dims[name] for name in observation_names)
        expected_action_dim = sum(action_dims[name] for name in action_names)
        if expected_state_dim != policy_config.get('state_dim'):
            parser.error(
                "HIT YAML observation contract does not match checkpoint state_dim: "
                f"yaml={expected_state_dim}, artifact={policy_config.get('state_dim')}"
            )
        if expected_action_dim != policy_config.get('action_dim'):
            parser.error(
                "HIT YAML action contract does not match checkpoint action_dim: "
                f"yaml={expected_action_dim}, artifact={policy_config.get('action_dim')}"
            )
        if hit_config.get('tactile_config') != policy_config.get('tactile_config'):
            parser.error(
                "HIT YAML tactile_config does not match the checkpoint artifact"
            )

        if embedded_config is not None:
            recorded_config = embedded_config
        else:
            recorded_config_ref = artifact_config.get('config')
            if not isinstance(recorded_config_ref, str) or not recorded_config_ref:
                parser.error(
                    f"HIT artifact does not record its training config path: "
                    f"{artifact_config_path}"
                )
            recorded_config_candidates = [recorded_config_ref]
            if not os.path.isabs(recorded_config_ref):
                recorded_config_candidates.extend([
                    os.path.join(
                        policy_source_dir, recorded_config_ref
                    ),
                    os.path.join(args.model_path, recorded_config_ref),
                ])
            if recorded_config_ref in config_aliases:
                recorded_config_candidates.append(os.path.join(policy_source_dir, 'configs', 'act', config_aliases[recorded_config_ref]))
            recorded_config_path = next(
                (path for path in recorded_config_candidates if os.path.isfile(path)),
                None,
            )
            if recorded_config_path is None:
                parser.error(
                    "HIT artifact's recorded training config is unavailable; bundle or "
                    f"restore it before rollout: {recorded_config_ref}"
                )
            try:
                with open(recorded_config_path, 'r') as f:
                    recorded_config = yaml.safe_load(f)
            except (OSError, UnicodeError, yaml.YAMLError) as exc:
                parser.error(f"invalid recorded HIT config {recorded_config_path}: {exc}")
            if not isinstance(recorded_config, dict):
                parser.error(
                    f"recorded HIT config must be a YAML mapping: {recorded_config_path}"
                )
        contract_fields = (
            'camera_names',
            'backbone_map',
            'observation_name',
            'action_name',
            'tactile_config',
        )
        mismatched_fields = [
            field
            for field in contract_fields
            if hit_config.get(field) != recorded_config.get(field)
        ]
        if mismatched_fields:
            parser.error(
                "selected HIT YAML does not match the artifact's recorded training "
                f"config for fields: {mismatched_fields}"
            )

        wrist_camera_names = [
            name for name in camera_names if name.startswith('wrist_')
        ]
        if wrist_camera_names and wrist_camera_names != ['wrist_left', 'wrist_right']:
            parser.error(
                "G1 HIT wrist cameras must be wrist_left, wrist_right in that "
                f"order: {hit_config_path}"
            )
        config_uses_wrist = bool(wrist_camera_names)
        if args.use_wrist_camera != config_uses_wrist:
            parser.error(
                "--use_wrist_camera must match the HIT config/checkpoint camera "
                f"contract; expected {config_uses_wrist} for {camera_names}"
            )

        args.hit_config_path = '' if embedded_config is not None and not args.hit_config_path else hit_config_path
        args.hit_data_config = hit_config
        return

    if args.policy_class != 'MXT':
        return

    if not isinstance(args.model_path, str) or not args.model_path:
        parser.error("--model_path is required for MXT policy rollout")

    artifact_config_path = os.path.join(args.model_path, 'all_configs.json')
    required_artifact_paths = [
        artifact_config_path,
        os.path.join(args.model_path, 'dataset_stats.pkl'),
        os.path.join(args.model_path, 'policy_last.ckpt'),
    ]
    missing_artifact_paths = [
        path for path in required_artifact_paths if not os.path.isfile(path)
    ]
    if missing_artifact_paths:
        parser.error(
            "MXT --model_path is missing required artifact files: "
            f"{missing_artifact_paths}"
        )
    try:
        with open(artifact_config_path, 'r') as f:
            artifact_config = json.load(f)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        parser.error(f"invalid MXT artifact metadata {artifact_config_path}: {exc}")
    if not isinstance(artifact_config, dict):
        parser.error(
            f"MXT artifact metadata must be a JSON object: {artifact_config_path}"
        )
    if artifact_config.get('policy_class') != 'MXT':
        parser.error(
            "MXT artifact metadata must declare policy_class='MXT': "
            f"{artifact_config_path}"
        )
    policy_config = artifact_config.get('policy_config')
    if not isinstance(policy_config, dict):
        parser.error(
            f"MXT artifact policy_config must be a JSON object: "
            f"{artifact_config_path}"
        )

    try:
        _mxt_camera_size(artifact_config, 'main')
        wrist_size = _mxt_camera_size(artifact_config, 'wrist')
    except ValueError as exc:
        parser.error(str(exc))
    for axis, recorded_size in zip(('height', 'width'), wrist_size):
        override = getattr(args, f'wrist_cam_{axis}', None)
        if override is not None and override != recorded_size:
            parser.error(f'--wrist_cam_{axis} must match the recorded training size {recorded_size}')

    config_paths = (
        ('--embodiment_config_path', args.embodiment_config_path),
        ('--trunk_config_path', args.trunk_config_path),
    )
    missing = [flag for flag, value in config_paths if not value]
    if missing:
        parser.error(
            f"{' and '.join(missing)} required for MXT policy rollout; "
            "select the matching HTD/G1 config pair explicitly"
        )

    nonexistent = [
        f"{flag}={value}"
        for flag, value in config_paths
        if not os.path.isfile(value)
    ]
    if nonexistent:
        parser.error(f"MXT config file not found: {', '.join(nonexistent)}")

    parsed_configs = []
    for label, path in (
        ('embodiment', args.embodiment_config_path),
        ('trunk', args.trunk_config_path),
    ):
        try:
            with open(path, 'r') as f:
                parsed_config = yaml.safe_load(f)
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            parser.error(f"invalid MXT {label} config {path}: {exc}")
        if not isinstance(parsed_config, dict):
            parser.error(f"MXT {label} config must be a YAML mapping: {path}")
        parsed_configs.append(parsed_config)

    embodiment_config, trunk_config = parsed_configs
    saved_embodiment_config = policy_config.get('embodiment_args_dict')
    saved_trunk_config = policy_config.get('transformer_args')
    if _mxt_inference_config(embodiment_config) != _mxt_inference_config(saved_embodiment_config):
        parser.error(
            "selected MXT embodiment YAML does not match the checkpoint artifact"
        )
    if trunk_config != saved_trunk_config:
        parser.error(
            "selected MXT trunk YAML does not match the checkpoint artifact"
        )

    g1_config = embodiment_config.get('g1_inspire_wb')
    if not isinstance(g1_config, dict):
        parser.error(
            "MXT embodiment config must define the g1_inspire_wb rollout contract"
        )
    chunk_size = artifact_config.get('chunk_size')
    for group in ('action_head', 'dream_head'):
        heads = g1_config.get(group, {})
        if not isinstance(heads, dict):
            parser.error(f'MXT g1_inspire_wb {group} must be a mapping')
        for name, head in heads.items():
            horizon = head.get('action_horizon') if isinstance(head, dict) else None
            if (not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0
                    or (chunk_size is not None and horizon != chunk_size)):
                parser.error(f'MXT {group}.{name} action_horizon must be positive and match checkpoint chunk_size')

    tokenizer_config = g1_config.get('tokenizer')
    if not isinstance(tokenizer_config, dict):
        parser.error(
            "MXT g1_inspire_wb config must define a tokenizer mapping"
        )

    wrist_keys = {'left_wrist_image', 'right_wrist_image'}
    configured_wrist_keys = wrist_keys.intersection(tokenizer_config)
    if configured_wrist_keys and configured_wrist_keys != wrist_keys:
        parser.error(
            "MXT wrist-camera tokenizer contract must include both "
            "left_wrist_image and right_wrist_image"
        )
    config_uses_wrist = configured_wrist_keys == wrist_keys
    if args.use_wrist_camera != config_uses_wrist:
        parser.error(
            "--use_wrist_camera must match the MXT config/checkpoint tokenizer "
            f"contract; expected {config_uses_wrist}"
        )

    tactile_keys = {
        key for key in tokenizer_config if isinstance(key, str) and 'tactile' in key
    }
    uses_f1_touch = any('tactile_cap' in key for key in tactile_keys)
    uses_dftp_touch = any('tactile_cap' not in key for key in tactile_keys)
    if uses_f1_touch and uses_dftp_touch:
        parser.error(
            "MXT tokenizer contract cannot mix F1 tactile_cap and DFTP tactile inputs"
        )
    expected_hand_type = (
        'f1' if uses_f1_touch else 'dftp' if uses_dftp_touch else None
    )
    if expected_hand_type is not None and args.inspire_hand_type != expected_hand_type:
        parser.error(
            "--inspire_hand_type must match the MXT config/checkpoint tokenizer "
            f"contract; expected {expected_hand_type!r}"
        )


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)

    parser = argparse.ArgumentParser(prog="HTD G1 whole-body policy rollout")
    parser.add_argument('--embodiment', type=str, default="g1_inspire_wb", choices=["g1_inspire_wb"], help='HTD policy embodiment')
    parser.add_argument("--head_camera_res", type=str, default="480p", choices=["480p", "720p", "1080p"], help="head camera resolution: 480p, 720p, or 1080p")
    parser.add_argument("--use_wrist_camera", type=str2bool, default=False, help="whether to use wrist camera")
    parser.add_argument("--wrist_camera_res", type=str, default="480p", choices=["480p", "720p", "1080p"], help="wrist camera resolution: 480p, 720p, or 1080p")
    parser.add_argument("--desired_stream_fps", type=int, default=60, help="desired camera streaming fps")
    parser.add_argument("--control_freq", type=int, default=30, help="policy rollout control frequency")
    # exp_name
    parser.add_argument("--exp_name", type=str, default='test')
    parser.add_argument('--dds_interface', type=str, default=None,
                       help='Network interface name to use for DDS (e.g., enp4s0, wlxc83a35a4f24d)')
    parser.add_argument("--device", type=str, default='cuda:0', help="device to use for the model")
    parser.add_argument("--embodiment_config_path", type=str, default=None, help="path to the embodiment config YAML (required for MXT policy rollout)")
    parser.add_argument("--trunk_config_path", type=str, default=None, help="path to the transformer trunk YAML paired with the embodiment config (required for MXT policy rollout)")
    parser.add_argument("--model_path", type=str, default='', help="path to the model")
    parser.add_argument("--replay", type=str2bool, default=False, help="if replay a trajectory")
    parser.add_argument("--inference_interval", type=int, default=60, help="model inference interval within the control loop (coupled with the control frequency)") #
    parser.add_argument("--wrist_cam_width", type=int, default=None, help="optional wrist width check (input size is read from the training metadata)")
    parser.add_argument("--wrist_cam_height", type=int, default=None, help="optional wrist height check (input size is read from the training metadata)")
    parser.add_argument("--policy_class", type=str, default='MXT', choices=['MXT', 'HIT'], help="policy class: MXT or HIT")
    parser.add_argument("--hit_config_path", type=str, default='', help="path to HIT data config YAML (observation/action/camera names)")
    parser.add_argument("--dream_touch", type=str2bool, default=False, help="save dream touch predictions, GT tactile/force, and head cam during MXT rollout")
    parser.add_argument("--dream_touch_save_dir", type=str, default='', help="directory for dream touch results (default: dream_touch_results/ under model_path)")
    parser.add_argument("--send_velocity_commands", type=str2bool, default=False, help="send inferred velocity commands to the robot for locomotion control")
    parser.add_argument("--inspire_hand_type", type=str, default='dftp', choices=['dftp', 'f1'], help="Inspire hand type: dftp (default) or f1 (capacitive)")

    args = parser.parse_args()
    _validate_policy_rollout_args(parser, args)
    
    # Create data collector
    htd_policy_rollout = HTDPolicyRollout(args)
    try:
        htd_policy_rollout.run()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        htd_policy_rollout.close()
        print("Program exited")
        
```