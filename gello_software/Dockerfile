FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

WORKDIR /gello

ENV PYTHONPATH=/gello:/gello/third_party/oculus_reader/
ENV DEBIAN_FRONTEND=noninteractive

# Basic dependencies
RUN apt-get update && apt-get install -y \
    curl \
    gnupg2 \
    lsb-release \
    software-properties-common \
    libhidapi-dev \
    python3-pip \
    android-tools-adb \
    libegl1-mesa-dev \
	lsof \
    psmisc \
    && rm -rf /var/lib/apt/lists/*

# ROS 2 Humble repository
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
    http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
    > /etc/apt/sources.list.d/ros2.list

# Install ROS 2 Humble
RUN apt-get update && apt-get install -y \
    ros-humble-desktop \
    python3-colcon-common-extensions \
    python3-rosdep \
    && rm -rf /var/lib/apt/lists/*

# Initialize rosdep
RUN rosdep init || true
RUN rosdep update

# Source ROS automatically
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc

# Python alias
RUN echo "alias python=python3" >> /root/.bashrc

# OpenGL for Mujoco
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglfw3 \
    libglfw3-dev \
    mesa-utils \
    libxrender1 \
    libxext6 \
    libx11-6 \
    libxrandr2 \
    libxi6 \
    libxxf86vm1 \
    && rm -rf /var/lib/apt/lists/*

# setup bashrc
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc
RUN echo "source /gello/ros2_ws/install/setup.bash" >> /root/.bashrc

# Python dependencies
COPY requirements.txt /gello/
RUN pip install -r requirements.txt