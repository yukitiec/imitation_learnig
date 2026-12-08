- `Dockerfile`
```text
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
    "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo \"${UBUNTU_CODENAME}\") main" \
    > /etc/apt/sources.list.d/ros2.list

# =============================================================================
# ROS 2 Humble, image pipeline, synchronization, and RealSense wrapper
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
# =============================================================================

RUN set -eux; \
    mkdir -p \
      /tmp/ximea \
      /opt/XIMEA/include/m3api \
      /opt/XIMEA/samples/_libs/xiAPIplusOpenCV; \
    wget \
      -O /tmp/ximea_sdk.tgz \
      "${XIMEA_SDK_URL}"; \
    tar \
      -xzf /tmp/ximea_sdk.tgz \
      -C /tmp/ximea; \
    \
    package_dir="$(find /tmp/ximea \
      -maxdepth 3 \
      -type d \
      -name package \
      | head -n 1)"; \
    \
    if [ -z "${package_dir}" ]; then \
      package_dir="/tmp/ximea"; \
    fi; \
    \
    header="$(find "${package_dir}" \
      -type f \
      -path '*/m3api/xiApi.h' \
      | head -n 1)"; \
    \
    if [ -z "${header}" ]; then \
      header="$(find "${package_dir}" \
        -type f \
        -name xiApi.h \
        | head -n 1)"; \
    fi; \
    \
    header_dir="$(dirname "${header}")"; \
    \
    library="$(find "${package_dir}" \
      -type f \
      \( \
        -name 'libm3api.so' \
        -o \
        -name 'libm3api.so.*' \
      \) \
      | sort \
      | tail -n 1)"; \
    \
    wrapper_header="$(find "${package_dir}" \
      -type f \
      -name xiApiPlusOcv.hpp \
      | head -n 1)"; \
    \
    wrapper_source="$(find "${package_dir}" \
      -type f \
      -name xiApiPlusOcv.cpp \
      | head -n 1)"; \
    \
    test -n "${header}"; \
    test -n "${library}"; \
    test -n "${wrapper_header}"; \
    test -n "${wrapper_source}"; \
    \
    cp -a \
      "${header_dir}/." \
      /opt/XIMEA/include/m3api/; \
    \
    ln -sf \
      /opt/XIMEA/include/m3api/xiApi.h \
      /opt/XIMEA/include/xiApi.h; \
    \
    cp -a \
      "${library}" \
      /usr/lib/libm3api.so; \
    \
    cp -a \
      "$(dirname "${wrapper_header}")/." \
      /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/; \
    \
    ldconfig; \
    \
    test -f \
      /opt/XIMEA/include/m3api/xiApi.h; \
    \
    test -f \
      /opt/XIMEA/include/xiApi.h; \
    \
    test -f \
      /usr/lib/libm3api.so; \
    \
    test -f \
      /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.hpp; \
    \
    test -f \
      /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.cpp; \
    \
    rm -rf \
      /tmp/ximea \
      /tmp/ximea_sdk.tgz

# =============================================================================
# Build and install ur_rtde
# =============================================================================

RUN set -eux; \
    git clone --recursive https://gitlab.com/sdurobotics/ur_rtde.git /tmp/ur_rtde; \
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
	  '#include <m3api/xiApi.h>' \
      'int main() { return XI_OK == 0 ? 0 : 1; }' \
      > /tmp/verify_ximea.cpp; \
    c++ -std=c++17 /tmp/verify_ximea.cpp \
      -I/opt/XIMEA/include -L/usr/lib -lm3api \
      -o /tmp/verify_ximea; \
    /tmp/verify_ximea; \
    rm -f /tmp/verify_ximea.cpp /tmp/verify_ximea

# =============================================================================
# Python packaging and GELLO dependencies
# =============================================================================

RUN python3 -m pip install --no-cache-dir --upgrade \
    "pip<25" \
    "setuptools==68.2.2" \
    wheel

COPY requirements.txt /tmp/gello-requirements.txt
RUN python3 -m pip install --no-cache-dir \
    -r /tmp/gello-requirements.txt && \
    rm -f /tmp/gello-requirements.txt

# Keep the immutable image usable without a bind mount. At normal runtime,
# scripts/launch.py mounts the host checkout at /gello and refreshes the
# editable installation against that mounted source.
COPY . /gello
RUN python3 -m pip install --no-cache-dir -e /gello

COPY third_party/DynamixelSDK/python /opt/DynamixelSDK/python
RUN python3 -m pip install --no-cache-dir /opt/DynamixelSDK/python

# =============================================================================
# Runtime bootstrap
# =============================================================================

COPY scripts/container_entrypoint.sh /usr/local/bin/gello-container-entrypoint
RUN chmod 0755 /usr/local/bin/gello-container-entrypoint && \
    mkdir -p /gello/datasets

RUN printf '%s\n' \
    '' \
    '# ROS 2 Humble' \
    'source /opt/ros/humble/setup.bash' \
    '' \
    '# GELLO workspace, if built' \
    'if [ -f /gello/ros2_ws/install/setup.bash ]; then' \
    '  source /gello/ros2_ws/install/setup.bash' \
    'fi' \
    '' \
    'export PYTHONPATH="/gello:/gello/third_party/oculus_reader:${PYTHONPATH:-}"' \
    'export CMAKE_PREFIX_PATH="/usr/local:${CMAKE_PREFIX_PATH:-}"' \
    'export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/lib/x86_64-linux-gnu:/usr/lib:${LD_LIBRARY_PATH:-}"' \
    >> /root/.bashrc

# =============================================================================
# Build-time verification
# =============================================================================

RUN bash -lc 'source /opt/ros/humble/setup.bash && \
    ros2 pkg prefix cv_bridge && \
    ros2 pkg prefix message_filters && \
    ros2 pkg prefix realsense2_camera && \
    python3 -c "import yaml; print(\"PyYAML OK\")"'

WORKDIR /gello
ENTRYPOINT ["/usr/local/bin/gello-container-entrypoint"]
CMD ["bash"]
```

- `.docker_ignore`
```text
# Version-control and editor metadata
.git
.gitignore
.gitattributes
.vscode
.idea

# Python caches and local environments
**/__pycache__
**/*.py[cod]
**/*.egg-info
.venv
venv
.env

# ROS and native build outputs
ros2_ws/build
ros2_ws/install
ros2_ws/log
build
install
log
**/CMakeFiles
**/CMakeCache.txt

# Collected datasets and large runtime output
datasets
recordings
outputs
*.bag
*.db3
*.mcap
*.mp4

# Temporary and OS files
*.tmp
*.swp
*~
.DS_Store

# Documentation artifacts not required to build
*.pdf
```

- `scripts/container_entrypoint.sh`
```sh
#!/usr/bin/env bash

set -Eeuo pipefail


# =============================================================================
# Constants
# =============================================================================

readonly ROS_SETUP="/opt/ros/humble/setup.bash"
readonly GELLO_ROOT="/gello"
readonly GELLO_WORKSPACE_SETUP="/gello/ros2_ws/install/setup.bash"
readonly DYNAMIXEL_PYTHON_ROOT="/gello/third_party/DynamixelSDK/python"

readonly GELLO_INSTALL_LOG="/tmp/gello_editable_install.log"
readonly DYNAMIXEL_INSTALL_LOG="/tmp/dynamixel_editable_install.log"


# =============================================================================
# Logging and error handling
# =============================================================================

log_info()
{
    printf '[gello-entrypoint] %s\n' "$*"
}


log_warning()
{
    printf '[gello-entrypoint] WARNING: %s\n' "$*" >&2
}


log_error()
{
    printf '[gello-entrypoint] ERROR: %s\n' "$*" >&2
}


handle_error()
{
    local exit_code=$?
    local line_number="${1:-unknown}"

    log_error \
        "Initialization failed at line ${line_number} " \
        "with exit code ${exit_code}."

    exit "${exit_code}"
}


trap 'handle_error "${LINENO}"' ERR


# =============================================================================
# Environment
# =============================================================================

prepend_path()
{
    local variable_name="$1"
    local new_value="$2"
    local current_value="${!variable_name:-}"

    if [[ -z "${current_value}" ]]; then
        printf -v "${variable_name}" \
            '%s' \
            "${new_value}"

        export "${variable_name}"
        return
    fi

    case ":${current_value}:" in
        *":${new_value}:"*)
            ;;
        *)
            printf -v "${variable_name}" \
                '%s:%s' \
                "${new_value}" \
                "${current_value}"

            export "${variable_name}"
            ;;
    esac
}


configure_environment()
{
    prepend_path \
        PYTHONPATH \
        "/gello"

    prepend_path \
        PYTHONPATH \
        "/gello/third_party/oculus_reader"

    prepend_path \
        CMAKE_PREFIX_PATH \
        "/usr/local"

    prepend_path \
        LD_LIBRARY_PATH \
        "/usr/local/lib"

    prepend_path \
        LD_LIBRARY_PATH \
        "/usr/local/lib64"

    prepend_path \
        LD_LIBRARY_PATH \
        "/usr/local/lib/x86_64-linux-gnu"

    prepend_path \
        LD_LIBRARY_PATH \
        "/usr/lib"
}


# =============================================================================
# ROS and ament setup
# =============================================================================

source_ros_setup()
{
    local setup_file="$1"
    local description="$2"
    local source_status=0

    if [[ ! -f "${setup_file}" ]]; then
        log_warning \
            "${description} was not found: ${setup_file}"

        return 1
    fi

    log_info \
        "Sourcing ${description}: ${setup_file}"

    # ROS and ament-generated setup files may read optional variables,
    # including AMENT_TRACE_SETUP_FILES, before defining them. Temporarily
    # disable Bash nounset while sourcing the generated setup file.
    set +u

    # shellcheck disable=SC1090
    source "${setup_file}" || source_status=$?

    set -u

    if (( source_status != 0 )); then
        log_error \
            "Failed to source ${description}: ${setup_file}"

        return "${source_status}"
    fi

    return 0
}


# =============================================================================
# Editable Python package installation
# =============================================================================

install_editable_package()
{
    local package_root="$1"
    local package_name="$2"
    local log_file="$3"

    if [[ ! -d "${package_root}" ]]; then
        log_warning \
            "${package_name} directory does not exist: ${package_root}"

        return 0
    fi

    if [[ ! -f "${package_root}/setup.py" &&
          ! -f "${package_root}/pyproject.toml" ]]
    then
        log_warning \
            "${package_name} has no setup.py or pyproject.toml: " \
            "${package_root}"

        return 0
    fi

    log_info \
        "Installing ${package_name} in editable mode from ${package_root}"

    rm -f "${log_file}"

    if ! python3 -m pip install \
        --disable-pip-version-check \
        --no-cache-dir \
        --editable "${package_root}" \
        >"${log_file}" 2>&1
    then
        log_error \
            "Editable installation failed for ${package_name}."

        if [[ -f "${log_file}" ]]; then
            printf '\n' >&2
            cat "${log_file}" >&2
        fi

        return 1
    fi

    rm -f "${log_file}"

    log_info \
        "${package_name} editable installation is ready."
}


install_gello()
{
    if [[ ! -d "${GELLO_ROOT}" ]]; then
        log_error \
            "The GELLO repository is not mounted at ${GELLO_ROOT}."

        return 1
    fi

    install_editable_package \
        "${GELLO_ROOT}" \
        "GELLO" \
        "${GELLO_INSTALL_LOG}"
}


install_dynamixel_sdk()
{
    install_editable_package \
        "${DYNAMIXEL_PYTHON_ROOT}" \
        "DynamixelSDK" \
        "${DYNAMIXEL_INSTALL_LOG}"
}


# =============================================================================
# Verification
# =============================================================================

verify_python_environment()
{
    if ! python3 -c \
        "from gello.agents.gello_agent import GelloAgent" \
        >/dev/null 2>&1
    then
        log_error \
            "GELLO import verification failed: " \
            "gello.agents.gello_agent could not be imported."

        return 1
    fi

    if ! python3 -c \
        "import dynamixel_sdk" \
        >/dev/null 2>&1
    then
        log_error \
            "DynamixelSDK import verification failed."

        return 1
    fi

    log_info \
        "Python package verification passed."
}


# =============================================================================
# Command execution
# =============================================================================

execute_command()
{
    if (( $# == 0 )); then
        set -- bash
    fi

    log_info \
        "Starting command: $*"

    exec "$@"
}


# =============================================================================
# Main
# =============================================================================

main()
{
    configure_environment

    if ! source_ros_setup \
        "${ROS_SETUP}" \
        "ROS 2 Humble setup"
    then
        log_error \
            "ROS 2 Humble is required but its setup file could not be sourced."

        return 1
    fi

    install_gello
    install_dynamixel_sdk
    verify_python_environment

    # The workspace can legitimately be absent or unbuilt on the first
    # container start. Warn rather than failing so the user can build it.
    source_ros_setup \
        "${GELLO_WORKSPACE_SETUP}" \
        "GELLO ROS 2 workspace setup" ||
        true

    execute_command "$@"
}


main "$@"
```

- `scripts/launch.py`
```python
#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys
from pathlib import Path

IMAGE = os.environ.get("GELLO_DOCKER_IMAGE", "gello:latest")
SERIAL_BY_ID = Path(
    os.environ.get(
        "GELLO_SERIAL_BY_ID",
        "/dev/serial/by-id/"
        "usb-FTDI_USB__-__Serial_Converter_FTB8HNLG-if00-port0",
    )
)


def require_path(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} was not found: {path}")


def remove_stale_container(container_name: str) -> None:
    result = subprocess.run(
        ["docker", "container", "inspect", container_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode == 0:
        print(f"Removing stale container: {container_name}")
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            check=True,
        )


def run_docker_container() -> None:
    if shutil.which("docker") is None:
        raise RuntimeError("docker was not found in PATH")

    user = os.environ.get("USER") or str(os.getuid())
    container_name = f"gello_{user}"

    script_dir = Path(__file__).resolve().parent
    gello_path = script_dir.parent.resolve()
    require_path(gello_path / "setup.py", "GELLO setup.py")
    require_path(SERIAL_BY_ID, "GELLO FTDI serial device")

    serial_device = SERIAL_BY_ID.resolve(strict=True)
    print(f"Repository: {gello_path}")
    print(f"GELLO serial device: {SERIAL_BY_ID} -> {serial_device}")

    remove_stale_container(container_name)

    cmd = [
        "docker", "run",
        "--runtime=nvidia",
        "--rm",
        "--name", container_name,
        "--privileged",
        "--network=host",
        "--ipc=host",
        "--workdir=/gello",
        "--env", f"DISPLAY={os.environ.get('DISPLAY', ':0')}",
        "--env", "QT_X11_NO_MITSHM=1",
        "--volume", f"{gello_path}:/gello:rw",
        "--volume", "/tmp/.X11-unix:/tmp/.X11-unix:rw",
        "--volume", "/dev/bus/usb:/dev/bus/usb:rw",
        "--device", f"{serial_device}:{serial_device}",
        "--volume", "/dev/serial/by-id:/dev/serial/by-id:ro",
    ]

    # Optional persistent host directory retained from the existing workflow.
    host_homefolder = Path("/home/gello")
    if host_homefolder.exists():
        cmd += ["--volume", f"{host_homefolder}:/homefolder:rw"]

    # Xauthority options must appear before the image name.
    xauth = Path(
        os.environ.get("XAUTHORITY", str(Path.home() / ".Xauthority"))
    ).expanduser()
    if xauth.is_file():
        cmd += [
            "--env", "XAUTHORITY=/tmp/.docker.xauth",
            "--volume", f"{xauth}:/tmp/.docker.xauth:ro",
        ]
    else:
        print(
            f"Warning: Xauthority file not found at {xauth}; "
            "OpenCV/MuJoCo windows may require `xhost +si:localuser:root`.",
            file=sys.stderr,
        )

    if sys.stdin.isatty() and sys.stdout.isatty():
        cmd.append("--interactive")
        cmd.append("--tty")
    else:
        cmd.append("--interactive")

    # ENTRYPOINT performs editable GELLO and DynamixelSDK installation.
    cmd += [IMAGE, "bash"]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    run_docker_container()
```

- `requirements.txt`
	- lerobot and tensorboard should be necessary.
```text
# keep in alphabetical order
dm_control
omegaconf==2.3.0
Pillow
pin==3.7.0
pygame
pyspacemouse
PyQt6
pyquaternion
pyrealsense2
pyzmq
pure-python-adb
quaternion
setuptools
tyro
ur-rtde
zmq
xarm
xarm-python-sdk
numpy-quaternion
termcolor
```

- `requirements_dev.txt`
```text
# keep in alphabetical order
# for development
black
flake8
flake8-docstrings
isort
ipdb
jupyterlab
mypy
neovim
pyright
pytest
python-lsp-server[all]
```