# syntax=docker/dockerfile:1

# =============================================================================
# GELLO + ROS 2 Humble + MuJoCo + NVIDIA CUDA + Universal Robots RTDE
# =============================================================================

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

# Avoid interactive prompts during installation.
ENV DEBIAN_FRONTEND=noninteractive

# ROS 2 configuration.
ENV ROS_DISTRO=humble

# GELLO Python package paths.
ENV PYTHONPATH=/gello:/gello/third_party/oculus_reader

# Libraries installed from source are placed under /usr/local.
ENV CMAKE_PREFIX_PATH=/usr/local
ENV LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64:/usr/local/lib/x86_64-linux-gnu

# Reduce Python buffering so ROS and GELLO logs appear immediately.
ENV PYTHONUNBUFFERED=1

# Allow the ur_rtde source reference to be selected at build time.
#
# For experimental development, "master" is convenient.
# For reproducible experiments, replace this with a tested ur_rtde tag
# or commit hash.
ARG UR_RTDE_REF=master

WORKDIR /gello


# =============================================================================
# Base system and development dependencies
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
    \
    python3 \
    python3-dev \
    python3-pip \
    python3-setuptools \
    python3-venv \
	python-is-python3 \
    \
    libboost-system-dev \
    libboost-thread-dev \
    libboost-program-options-dev \
    libssl-dev \
    \
    libeigen3-dev \
    libhidapi-dev \
    libusb-1.0-0-dev \
    \
    android-tools-adb \
    \
    lsof \
    psmisc \
    usbutils \
    udev \
    && rm -rf /var/lib/apt/lists/*


# =============================================================================
# Locale
# =============================================================================
#
# ROS 2 expects a UTF-8 locale.

RUN locale-gen en_US en_US.UTF-8 && \
    update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8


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
# ROS 2 Humble packages
# =============================================================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-desktop \
    \
    python3-argcomplete \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool \
    \
    ros-humble-ament-cmake \
    ros-humble-ament-cmake-python \
    ros-humble-launch \
    ros-humble-launch-ros \
    ros-humble-rclcpp \
    ros-humble-rclpy \
    \
    ros-humble-std-msgs \
    ros-humble-std-srvs \
    ros-humble-sensor-msgs \
    ros-humble-geometry-msgs \
    ros-humble-trajectory-msgs \
    ros-humble-control-msgs \
    \
    ros-humble-joint-state-publisher \
    ros-humble-joint-state-publisher-gui \
    ros-humble-robot-state-publisher \
    ros-humble-xacro \
    \
    ros-humble-message-filters \
    ros-humble-cv-bridge \
    ros-humble-image-transport \
    \
    ros-humble-tf2 \
    ros-humble-tf2-ros \
    ros-humble-tf2-geometry-msgs \
    && rm -rf /var/lib/apt/lists/*


# =============================================================================
# rosdep initialization
# =============================================================================
#
# rosdep init fails when its source file already exists. The conditional keeps
# the Docker build idempotent while still reporting unexpected errors.

RUN if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then \
        rosdep init; \
    fi && \
    rosdep update --rosdistro humble


# =============================================================================
# MuJoCo, GLFW, OpenGL, EGL, and X11 dependencies
# =============================================================================
#
# The native MuJoCo viewer uses GLFW and requires access to the host X server.
# X11 authorization and DISPLAY forwarding are configured at docker run time,
# not during docker build.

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
    \
    libglfw3 \
    libglfw3-dev \
    mesa-utils \
    \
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
    \
    libosmesa6 \
    libosmesa6-dev \
    patchelf \
    && rm -rf /var/lib/apt/lists/*


# =============================================================================
# Build and install ur_rtde
# =============================================================================
#
# ur_rtde is installed into /usr/local:
#
#   /usr/local/include/ur_rtde
#   /usr/local/lib
#   /usr/local/lib/cmake/ur_rtde
#
# ROS packages can therefore use:
#
#   find_package(ur_rtde REQUIRED)
#   target_link_libraries(target ur_rtde::rtde)
#
# ur_rtde is a normal CMake library. It does not need to be sourced like ROS.

RUN set -eux; \
    git clone \
        --recursive \
        https://gitlab.com/sdurobotics/ur_rtde.git \
        /tmp/ur_rtde; \
    cd /tmp/ur_rtde; \
    git checkout "${UR_RTDE_REF}"; \
    git submodule update --init --recursive; \
    cmake \
        -S . \
        -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DBUILD_PYTHON_BINDINGS=OFF; \
    cmake --build build --parallel "$(nproc)"; \
    cmake --install build; \
    ldconfig; \
    rm -rf /tmp/ur_rtde


# =============================================================================
# Verify CMake discovery and linking
# =============================================================================

RUN set -eux; \
    echo "ur_rtde-related installed files:"; \
    find /usr/local \
        -type f \
        \( -path '*ur_rtde*' -o -name 'librtde.so*' \) \
        -print; \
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
    cmake \
        -S /tmp/verify_ur_rtde \
        -B /tmp/verify_ur_rtde/build \
        -DCMAKE_PREFIX_PATH=/usr/local; \
    cmake --build /tmp/verify_ur_rtde/build; \
    rm -rf /tmp/verify_ur_rtde


# =============================================================================
# Python packaging tools
# =============================================================================

RUN python3 -m pip install --no-cache-dir --upgrade \
    pip \
    setuptools \
    wheel


# =============================================================================
# GELLO Python dependencies
# =============================================================================
#
# Only requirements.txt is copied here so this layer remains cached when
# project source code changes.

COPY requirements.txt /tmp/gello-requirements.txt

RUN python3 -m pip install --no-cache-dir \
    -r /tmp/gello-requirements.txt && \
    rm -f /tmp/gello-requirements.txt

# =============================================================================
# Install GELLO python package
# =============================================================================

COPY . /gello

RUN python3 -m pip install --no-cache-dir -e /gello


# =============================================================================
# DynamixelSDK Python package
# =============================================================================
#
# Copy only the Python SDK into the image. At runtime, /gello is bind-mounted
# from the host, so the editable installation resolves to the current source.
#
# If third_party/DynamixelSDK is a Git submodule, initialize submodules on the
# host before running docker build.

COPY third_party/DynamixelSDK/python \
    /opt/DynamixelSDK/python

RUN python3 -m pip install --no-cache-dir \
    /opt/DynamixelSDK/python


# =============================================================================
# Shell initialization
# =============================================================================
#
# The workspace setup file may not exist when the image is built because
# ros2_ws is mounted and built later. Test for it before sourcing it.

RUN printf '%s\n' \
    '' \
    '# ROS 2 Humble' \
    'source /opt/ros/humble/setup.bash' \
    '' \
    '# GELLO ROS 2 workspace, if already built' \
    'if [ -f /gello/ros2_ws/install/setup.bash ]; then' \
    '    source /gello/ros2_ws/install/setup.bash' \
    'fi' \
    '' \
    '# Local CMake libraries, including ur_rtde' \
    'export CMAKE_PREFIX_PATH="/usr/local:${CMAKE_PREFIX_PATH:-}"' \
    'export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"' \
    >> /root/.bashrc


# =============================================================================
# Runtime defaults
# =============================================================================

WORKDIR /gello

CMD ["/bin/bash"]