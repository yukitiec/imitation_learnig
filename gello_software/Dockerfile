# syntax=docker/dockerfile:1

# =============================================================================
# GELLO + ROS 2 Humble + MuJoCo + NVIDIA CUDA + UR RTDE
# + selectable dual-XIMEA or RealSense RGB/depth data collection
# =============================================================================

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=humble \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/gello:/gello/third_party/oculus_reader \
    CMAKE_PREFIX_PATH=/usr/local \
    LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64:/usr/local/lib/x86_64-linux-gnu:/usr/lib

ARG UR_RTDE_REF=master
ARG XIMEA_SDK_URL=https://updates.ximea.com/public/ximea_linux_sp_beta.tgz

WORKDIR /gello

# =============================================================================
# Base system, Python, C++ build tools, USB, image/video, and storage utilities
# =============================================================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    apt-transport-https \
    bash-completion \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    gnupg2 \
    locales \
    lsb-release \
    nano \
    pkg-config \
    software-properties-common \
    sudo \
    unzip \
    wget \
    python3 \
    python3-dev \
    python3-pip \
    python3-setuptools \
    python3-venv \
    python3-yaml \
    python-is-python3 \
    libboost-system-dev \
    libboost-thread-dev \
    libboost-program-options-dev \
    libssl-dev \
    libeigen3-dev \
    libhidapi-dev \
    libusb-1.0-0-dev \
    libopencv-dev \
    libtiff-dev \
    libjpeg-dev \
    libpng-dev \
    ffmpeg \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    android-tools-adb \
    lsof \
    psmisc \
    usbutils \
    udev \
    && rm -rf /var/lib/apt/lists/*

# =============================================================================
# Locale
# =============================================================================

RUN locale-gen en_US en_US.UTF-8 && \
    update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

# =============================================================================
# ROS 2 Humble repository
# =============================================================================

RUN curl -fsSL \
    https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME}") main" \
    > /etc/apt/sources.list.d/ros2.list

# =============================================================================
# ROS 2 packages, camera transport, synchronization, and RealSense wrapper
# =============================================================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-desktop \
    python3-argcomplete \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool \
    ros-humble-ament-cmake \
    ros-humble-ament-cmake-python \
    ros-humble-launch \
    ros-humble-launch-ros \
    ros-humble-rclcpp \
    ros-humble-rclpy \
    ros-humble-std-msgs \
    ros-humble-std-srvs \
    ros-humble-sensor-msgs \
    ros-humble-geometry-msgs \
    ros-humble-trajectory-msgs \
    ros-humble-control-msgs \
    ros-humble-joint-state-publisher \
    ros-humble-joint-state-publisher-gui \
    ros-humble-robot-state-publisher \
    ros-humble-xacro \
    ros-humble-message-filters \
    ros-humble-cv-bridge \
    ros-humble-image-transport \
    ros-humble-camera-info-manager \
    ros-humble-compressed-image-transport \
    ros-humble-tf2 \
    ros-humble-tf2-ros \
    ros-humble-tf2-geometry-msgs \
    ros-humble-realsense2-camera \
    ros-humble-realsense2-description \
    && rm -rf /var/lib/apt/lists/*

# =============================================================================
# rosdep initialization
# =============================================================================

RUN if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then \
      rosdep init; \
    fi && \
    rosdep update --rosdistro humble

# =============================================================================
# MuJoCo, GLFW, OpenGL, EGL, and X11 dependencies
# =============================================================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 \
    libegl1-mesa \
    libegl1-mesa-dev \
    libgl1 \
    libgl1-mesa-dev \
    libgl1-mesa-dri \
    libgl1-mesa-glx \
    libglu1-mesa \
    libglu1-mesa-dev \
    libglfw3 \
    libglfw3-dev \
    mesa-utils \
    libx11-6 \
    libx11-dev \
    libxau6 \
    libxdmcp6 \
    libxext6 \
    libxfixes3 \
    libxi6 \
    libxinerama1 \
    libxrandr2 \
    libxrender1 \
    libxcursor1 \
    libxxf86vm1 \
    libosmesa6 \
    libosmesa6-dev \
    patchelf \
    && rm -rf /var/lib/apt/lists/*

# =============================================================================
# XIMEA xiAPI userspace SDK
#
# The container needs libm3api, xiAPI headers, and xiAPIplusOpenCV sources.
# USB device access and udev behavior are supplied at runtime by the host and
# the --privileged /dev/bus/usb mapping.
# =============================================================================

RUN set -eux; \
    mkdir -p /tmp/ximea /opt/XIMEA/include /opt/XIMEA/samples/_libs; \
    wget -O /tmp/ximea_sdk.tgz "${XIMEA_SDK_URL}"; \
    tar -xzf /tmp/ximea_sdk.tgz -C /tmp/ximea; \
    package_dir="$(find /tmp/ximea -maxdepth 2 -type d -name package | head -n 1)"; \
    if [ -z "${package_dir}" ]; then package_dir=/tmp/ximea; fi; \
    header="$(find "${package_dir}" -type f -name xiApi.h | head -n 1)"; \
    library="$(find "${package_dir}" -type f \( -name 'libm3api.so' -o -name 'libm3api.so.*' \) | sort | tail -n 1)"; \
    wrapper_header="$(find "${package_dir}" -type f -name xiApiPlusOcv.hpp | head -n 1)"; \
    wrapper_source="$(find "${package_dir}" -type f -name xiApiPlusOcv.cpp | head -n 1)"; \
    test -n "${header}"; \
    test -n "${library}"; \
    test -n "${wrapper_header}"; \
    test -n "${wrapper_source}"; \
    cp -a "$(dirname "${header}")"/. /opt/XIMEA/include/; \
    cp -a "${library}" /usr/lib/libm3api.so; \
    mkdir -p /opt/XIMEA/samples/_libs/xiAPIplusOpenCV; \
    cp -a "$(dirname "${wrapper_header}")"/. /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/; \
    ldconfig; \
    test -f /opt/XIMEA/include/xiApi.h; \
    test -f /usr/lib/libm3api.so; \
    test -f /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.hpp; \
    test -f /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.cpp; \
    rm -rf /tmp/ximea /tmp/ximea_sdk.tgz

# =============================================================================
# Build and install ur_rtde
# =============================================================================

RUN set -eux; \
    git clone --recursive \
      https://gitlab.com/sdurobotics/ur_rtde.git \
      /tmp/ur_rtde; \
    cd /tmp/ur_rtde; \
    git checkout "${UR_RTDE_REF}"; \
    git submodule update --init --recursive; \
    cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DBUILD_PYTHON_BINDINGS=OFF; \
    cmake --build build --parallel "$(nproc)"; \
    cmake --install build; \
    ldconfig; \
    rm -rf /tmp/ur_rtde

# =============================================================================
# Verify native SDK discovery and linking
# =============================================================================

RUN set -eux; \
    test -f /usr/local/include/ur_rtde/rtde_control_interface.h; \
    test -f /usr/local/include/ur_rtde/rtde_receive_interface.h; \
    mkdir -p /tmp/verify_ur_rtde; \
    printf '%s\n' \
      'cmake_minimum_required(VERSION 3.16)' \
      'project(verify_ur_rtde LANGUAGES CXX)' \
      'find_package(ur_rtde CONFIG REQUIRED)' \
      'add_executable(verify main.cpp)' \
      'target_link_libraries(verify PRIVATE ur_rtde::rtde)' \
      > /tmp/verify_ur_rtde/CMakeLists.txt; \
    printf '%s\n' \
      '#include <ur_rtde/rtde_control_interface.h>' \
      '#include <ur_rtde/rtde_receive_interface.h>' \
      'int main() { return 0; }' \
      > /tmp/verify_ur_rtde/main.cpp; \
    cmake -S /tmp/verify_ur_rtde -B /tmp/verify_ur_rtde/build \
      -DCMAKE_PREFIX_PATH=/usr/local; \
    cmake --build /tmp/verify_ur_rtde/build; \
    rm -rf /tmp/verify_ur_rtde; \
    printf '%s\n' \
      '#include <xiApi.h>' \
      'int main() { return XI_OK == 0 ? 0 : 1; }' \
      > /tmp/verify_ximea.cpp; \
    c++ -std=c++17 /tmp/verify_ximea.cpp \
      -I/opt/XIMEA/include \
      -L/usr/lib -lm3api \
      -o /tmp/verify_ximea; \
    /tmp/verify_ximea; \
    rm -f /tmp/verify_ximea.cpp /tmp/verify_ximea

# =============================================================================
# Python packaging tools
#
# Pin setuptools for compatibility with ROS 2 Humble ament_python/colcon.
# =============================================================================

RUN python3 -m pip install --no-cache-dir --upgrade \
    "pip<25" \
    "setuptools==68.2.2" \
    wheel

# =============================================================================
# GELLO Python dependencies
# =============================================================================

COPY requirements.txt /tmp/gello-requirements.txt

RUN python3 -m pip install --no-cache-dir \
    -r /tmp/gello-requirements.txt && \
    rm -f /tmp/gello-requirements.txt

# =============================================================================
# GELLO source and editable Python installation
#
# At runtime /gello may be replaced by a bind mount. The launch command should
# still run `python3 -m pip install -e /gello` after mounting, as already used
# by scripts/launch.py, so the editable metadata points to the mounted source.
# =============================================================================

COPY . /gello

RUN python3 -m pip install --no-cache-dir -e /gello

# =============================================================================
# DynamixelSDK Python package
# =============================================================================

COPY third_party/DynamixelSDK/python /opt/DynamixelSDK/python

RUN python3 -m pip install --no-cache-dir /opt/DynamixelSDK/python

# =============================================================================
# Runtime directories and shell initialization
# =============================================================================

RUN mkdir -p /gello/datasets && \
    printf '%s\n' \
      '' \
      '# ROS 2 Humble' \
      'source /opt/ros/humble/setup.bash' \
      '' \
      '# GELLO ROS 2 workspace, if already built' \
      'if [ -f /gello/ros2_ws/install/setup.bash ]; then' \
      '  source /gello/ros2_ws/install/setup.bash' \
      'fi' \
      '' \
      '# GELLO Python source' \
      'export PYTHONPATH="/gello:/gello/third_party/oculus_reader:${PYTHONPATH:-}"' \
      '' \
      '# Local CMake libraries, including ur_rtde' \
      'export CMAKE_PREFIX_PATH="/usr/local:${CMAKE_PREFIX_PATH:-}"' \
      'export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/lib/x86_64-linux-gnu:/usr/lib:${LD_LIBRARY_PATH:-}"' \
      >> /root/.bashrc

# =============================================================================
# Build-time verification of ROS camera packages and Python launch dependency
# =============================================================================

RUN bash -lc 'source /opt/ros/humble/setup.bash && \
    ros2 pkg prefix cv_bridge && \
    ros2 pkg prefix message_filters && \
    ros2 pkg prefix realsense2_camera && \
    python3 -c "import yaml; print(\"PyYAML OK\")"'

# =============================================================================
# Runtime defaults
# =============================================================================

WORKDIR /gello
CMD ["/bin/bash"]
