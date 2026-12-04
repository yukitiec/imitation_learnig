## ROS2-based software setup
- I will implement **[GELLO](https://github.com/wuphilipp/gello_software)**-based robot controller for data collection step by step. 
- Now, I have completed hardware gello setup and software environemental setup using docker as done in the above.
- Now I will move on to step 1 by implementing ROS2-based file referring to the official source. At step 1, I guess three nodes for gello controller data subscription, data logging, and visualization node will be necessary.
- Please implement one by one.
- Please focus on step 1, and other steps will be implemented after each step completes.

#### Rule
- Mainly, please follow the official implementations:​‌
Your Step 1 architecture is reasonable, but one interface should be corrected before implementation: GelloAgent.act() returns joint positions, not joint velocities. Therefore, publishing its output as /qdot_gello would be misleading. For Step 1, I recommend publishing:
/q_gello: six GELLO joint positions in radians
/gripper_gello: normalized gripper command
/joint_states: GELLO state for ROS 2 visualization
Later, the robot-control node can derive a velocity command or map /q_gello to the simulated UR5e joint target.​‌



### Procedure	
Step 1. GELLO calibration and setup for Dynamixel.
	- First test in simulation.
	- I will not use gripper, but use GELLO, so for now, publish gripper command too, but not use for moving robot.
	- basic settings : `configs/gello_ur_sim_test.yaml`
		- `third_party/mujoco_managerie/universal_robots_ur5e/`
	- setup of connection with GELLO.
	- Visualize the UR5e motion based on `gello/factr/urdf/yam_active_gello/robot.urdf`
Step 2. GELLO and UR5e configuration setup
Step 3. Link GELLO motion with UR5e.
Step 4. Synchronize the image capturing
	- XIMEA and RealSense
Step 5. Data Collection Platform

## Setup

### Step 1.1 : GELLO offset calibration & GELLO State Observation 
```bash
cd batting_ws
chmod +x setup_ros2_ws.sh

# create necessary directories.
./setup_ros2_ws.sh

# launch docker image
# Launch GELLO (starts the Docker container automatically)
# run once to give execution authority
# Allow Docker to acess X11
xhost +SI:localuser:root
chmod +x run_gello.sh
./run_gello.sh

## ^ Outside Docker Image
## v Inside Docker Image
# 1.1 build the package in the container
source /opt/ros/humble/setup.bash

cd /gello/ros2_ws
colcon build --symlink-install
source install/setup.bash

###############################################
##################### Start from here on Monday.
###############################################
# 1.2 calibrate gello before launching. 
cd /gello
ls -l /dev/serial/by-id/
ls -l /dev/ttyUSB*

# Get gello offset.
# Place GELLO in the desired UR5e start configuration, then run:
# Set the GELLO pose to match the initial pose.
# Change the --start-joints to initial UR5e joint settings.
#If use Gripper
cd /gello && python3 scripts/gello_get_offset.py \
  --port /dev/ttyUSB0 \
  --start-joints \
  3.15 \
  0.0 \
  0.0 \
  -1.571 \
  -4.722 \
  1.573 \
  --joint-signs 1 1 -1 1 1 1 \
  --gripper
#If not use gripper,
python scripts/gello_get_offset.py \
  --port /dev/ttyUSB0 \
  --start-joints \
  3.15 \
  0.0 \
  0.0 \
  -1.571 \
  -4.722 \
  1.573 \
  --joint-signs 1 -1 -1 -1 1 1 \
  --no-gripper
# Copy the reported offset to joint_offset in `ros2_ws/src/gello_ros2/config/gello_publisher.yaml`

# 1.3 :  Run Step1.1
source /opt/ros/humble/setup.bash
source /gello/ros2_ws/install/setup.bash

ros2 launch gello_ros2 gello_step1.launch.py
# In other terminal
docker ps
docker exec -it gello_yuki bash

source /opt/ros/humble/setup.bash
source /gello/ros2_ws/install/setup.bash

ros2 topic list
# Expected topic
# /q_gello
# /gripper_gello
# /joint_states

# check publication frequency.
ros2 topic hz /q_gello
```

### Step 1.2 : Simulation Robot-Control Node

- subscribes to /q_gello;
- drives MujocoRobotServer;
- publishes /q_ur, /pose_ee, /f_ee, and /tau_ee;
- exposes the UR5e state on /joint_states for URDF/RViz visualization.
- data structure
```text
GELLO hardware
    |
    v
gello_publisher_node
    |
    +--> /q_gello          [6 joint-position targets]
    +--> /gripper_gello    [published but not used]
    +--> /gello/joint_states
              |
              v
mujoco_robot_control_node
    |
    +--> MuJoCo UR5e
    |
    +--> /q_ur
    +--> /pose_ee
    +--> /f_ee
    +--> /tau_ee
    +--> /joint_states
```
#### Setup
```bash
cd ~/batting_ws
./run_gello.sh
#build & source
source /opt/ros/humble/setup.bash

cd /gello/ros2_ws

colcon build \
  --symlink-install \
  --packages-select gello_ros2

# If build process fails, delete the log and install directory first
#  rm -rf build install log && colcon build --symlink-install

source install/setup.bash

#Confirm that the executable is registered
ros2 pkg executables gello_ros2

# Test the simulation node without GELLO first
source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash

ros2 run gello_ros2 mujoco_robot_control
# Error: Authorization required, but no authorization protocol specified
#GLFWError: (65550) b'X11: Failed to open display :0'
#ERROR: could not initialize GLFW
#>>Troubleshooting2
#```bah
#xhost +SI:localuser:root
#cd ~/batting_ws
#./run_gello.sh


# Check in another container
docker exec -it gello_yuki bash
source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash
# Publish a small test target
ros2 topic pub --once /q_gello \
  std_msgs/msg/Float64MultiArray \
  "{data: [0.2, -0.3, 0.4, -0.2, 0.1, 0.0]}"

#Inspect the result
ros2 topic echo --once /q_ur
ros2 topic echo --once /pose_ee
# If work well, proceed with the main test

#Place GELLO in the calibrated start pose before launching.
source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash
#Display terminal 2 and 3
docker exec -it gello_yuki bash
source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash

cd /gello && ros2 launch gello_ros2 gello_step1.launch.py

#In a second shell
docker exec -it gello_yuki bash
source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash
#confirm node
ros2 node list
#confirme topic
ros2 topic list
#confirm the connection graph
ros2 node info /mujoco_robot_control
#check rate
ros2 topic hz /q_gello
ros2 topic hz /q_ur
ros2 topic hz /pose_ee

# Evaluate tracking performance
# Terminal 2:
ros2 topic echo /q_gello
#Terminal 3:
ros2 topic echo /q_ur
```

### Step 3:
- Additional **safeguards** will be required:
- maximum joint-velocity limits;
- maximum joint-acceleration limits;
- start-pose agreement;
- emergency-stop handling;
- watchdog-based deceleration;
- explicit enable/disable state;
- separation between simulation and physical-robot launch configurations.

- Structure
```text
GELLO hardware
    |
    v
gello_publisher
    |
    +--> /q_gello [rad]
    +--> /gripper_gello [unused]
              |
              v
gello_ur_safety_controller
    |
    +--> /robot_qdot_cmd [rad/s]
              |
              v
URDriverNode
    |
    +--> speedJ()
    +--> /q_robot
    +--> /robot_ee_pose
    +--> /robot_ee_twist
    +--> /ur_ft
```

##### Setup
- **Terminal settings**
```bash
sudo apt update && sudo apt install tmux
chmod +x ~/batting_ws/start_gello_tmux.sh

nano ~/.tmux.conf
# add this line in the file and save : set-hook -g client-resized "select-layout tiled"
# Run four terminals of docker image, gello.
# top-left is the main, and the other 3 is subterminal.
cd ~/batting_ws && ./start_gello_tmux.sh
# To switch among displays
# Ctrl + b -> q : check the pane number
# Ctrl+b -> ← 	: to the left pane
# Ctrl+b -> →	: to the right pane
# Ctrl+b -> ↑	: to the upper pane
# Ctrl+b -> ↓	: to the lower pane
```

```bash
# Run four terminals of docker image, gello.
# top-left is the main, and the other 3 is subterminal.
cd ~/batting_ws && ./start_gello_tmux.sh
# But for bugging the following command will be better.
cd ~/batting_ws && ./run_gello.sh

# Build ROS package
source /opt/ros/humble/setup.bash

cd /gello/ros2_ws && colcon build --symlink-install --packages-select ur_pkg

source install/setup.bash

# verify the executable node
ros2 pkg executables ur_pkg | grep -E 'ur_driver_node|gello_ur_safety_controller'
```
########################### START FROM HERE ########################
###### Test A : Safety controller with synthetic data

```bash
# Run four terminals of docker image, gello.
# top-left is the main, and the other 3 is subterminal.
cd ~/batting_ws && ./start_gello_tmux.sh
# But for bugging the following command will be better.
cd ~/batting_ws && ./run_gello.sh
## Start UR5e as `remote` mode.
ros2 run ur_pkg gello_ur_safety_controller \
  --ros-args \
  --params-file \
  /gello/ros2_ws/src/ur_pkg/config/gello_ur_safety.yaml

## Launch Docker image in another terminal.
cd ~/batting_ws && docker exec -it gello_yuki bash
source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash
## publish aligned leader and robot states
ros2 topic pub -r 100 /q_robot \
  sensor_msgs/msg/JointState \
  "{
    name: [
      shoulder_pan_joint,
      shoulder_lift_joint,
      elbow_joint,
      wrist_1_joint,
      wrist_2_joint,
      wrist_3_joint
    ],
    position: [1.111, -2.091, 1.559, -2.206, 3.113, 2.116],
    velocity: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  }"
## GELLO
ros2 topic pub -r 30 /q_gello \
  std_msgs/msg/Float64MultiArray \
  "{
    data: [1.111, -2.091, 1.559, -2.206, 3.113, 2.116]
  }"
## Manipulability
ros2 topic pub -r 20 /ur_manipulability \
  std_msgs/msg/Float64 \
  "{data: 0.05}"
## Arm:
ros2 service call /gello/arm \
  std_srvs/srv/SetBool \
  "{data: true}"
## verify 0 output
ros2 topic echo /robot_qdot_cmd
```

###### Test B : small position error
```bash
## Start UR5e as `remote` mode.
ros2 run ur_pkg gello_ur_safety_controller \
  --ros-args \
  --params-file \
  /gello/ros2_ws/src/ur_pkg/config/gello_ur_safety.yaml

## Launch Docker image in another terminal.
cd ~/batting_ws
docker exec -it gello_yuki bash
source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash
## Change GELLO joint 1 by 0.02 rad:
ros2 topic pub -r 30 /q_gello \
  std_msgs/msg/Float64MultiArray \
  "{
    data: [1.131, -2.091, 1.559, -2.206, 3.113, 2.116]
  }"
```

###### Test C : Simulated GELLO Drop
```bash
## Start UR5e as `remote` mode.
ros2 run ur_pkg gello_ur_safety_controller \
  --ros-args \
  --params-file \
  /gello/ros2_ws/src/ur_pkg/config/gello_ur_safety.yaml

## Launch Docker image in another terminal.
cd ~/batting_ws
docker exec -it gello_yuki bash
source /opt/ros/humble/setup.bash && source /gello/ros2_ws/install/setup.bash
## Publish a discontinuity
ros2 topic pub --once /q_gello \
  std_msgs/msg/Float64MultiArray \
  "{
    data: [2.0, -2.091, 1.559, -2.206, 3.113, 2.116]
  }"
## Expected output
## ros2 topic echo /~
## /robot_qdot_cmd = [0, 0, 0, 0, 0, 0]
## /gello/control_status = STOP_LATCHED: ...
## /ur_driver/software_stop = true

# Reset
ros2 service call /gello/reset_stop \
  std_srvs/srv/Trigger \
  "{}"
```

###### Test D : Real-world test
```bash
cd ~/batting_ws && ./start_gello_tmux.sh
## check connection with UR5e
## RPLACE IP ADDRESS with YOUR OWN.
ping -c 3 192.168.58.1

# terminal 1 : run UR controller
ros2 run ur_pkg ur_driver_node   --ros-args│root@tk-Endeavor-MR8300-W:/gello# ^C
   --params-file   /gello/ros2_ws/src/ur_pkg/config/ur_driver_gello.yaml  
#terminal 2 : run gello controller
ros2 launch gello_ros2 gello_step1.launch.py   use_simulation:=false
#terminal 3 : run UR safety controller for emergency
ros2 run ur_pkg gello_ur_safety_controller --ros-args --params-file /gello/ros2_ws/src/ur_pkg/config/gello_ur_safety.yaml
#terminal 4 : start gello-based ur controller if alignment is precise enough
ros2 service call /gello/arm std_srvs/srv/SetBool "{data: true}"

# Terminal 4 : Disarm the robot
ros2 service call /gello/arm \
  std_srvs/srv/SetBool \
  "{data: false}"

# if rebuild is necessary
cd /gello/ros2_ws && source /opt/ros/humble/setup.bash
colcon build --symlink-install --event-handlers console_direct+ 
source install/setup.bash
```

####### (Optional but Recommended) Safety Check ; at least try Step 0.
- Required stop tests before normal use
- Perform each test at 0.10 rad/s or less:
	0. Create GELLO discontinuity
		- expected: drop detector latches stop.
	1. Stop GELLO publisher
	2. expected: zero velocity within 0.10 s, stop latched.
	3. Stop safety controller
		- expected: UR driver’s independent watchdog sends zero within 0.10 s.
	4. Send NaN or malformed command
		- expected: rejected and zeroed.
	6. Approach configured joint limit
		- expected: motion toward the limit becomes zero.
	7. Cross 0.020 manipulability
		- expected: velocity scales down.
	8. Cross 0.018 manipulability
		- expected: software stop latches.
	9. Press the pendant emergency stop
	10. verify the physical safety path independently of ROS.
	11. Disconnect Ethernet
		- expected: RTDE failure and no continued motion.
	12. Restart after a software stop
	13. reset must not automatically arm motion.

#### Impelementation Lists
- **URDriverNode**
	- sole RTDE owner;
	- validates /robot_qdot_cmd;
	- enforces an independent watchdog and final velocity limit;
	- reads and publishes UR5e state;
	- publishes manipulability;
	- sends zero velocity after stale or invalid commands;
	- calls speedStop() during shutdown or RTDE failure.

- **GelloUrSafetyController**
	- subscribes to /q_gello and /q_robot;
	- checks initial alignment;
	- calculates position-error-based joint velocity;
	- limits velocity and acceleration;
	- protects joint boundaries;
	- detects likely GELLO drops from excessive leader velocity, acceleration, or discontinuity;
	- latches an emergency-like software stop;
	- requires explicit reset and rearming.

- **Build and launch integration**
	- build ur_rtde;
	- ensure CMake can find it;
	- test the command path without a physical robot;
	- test the UR driver with zero velocity;
	- enable single-joint teleoperation at low speed.

### Step 4 & 5 : Synchronize the image capturing and Dashboard for captured data
- XIMEA and RealSense (cam_node)
	- capture synchronized multiple images
		- refer to ``
		- two images will be captured.
		- 60 fps are expected, but designate from .yaml file.
		- `cam_publish_node.cpp` ; no depth is necessary, since I will not do camera calibration in this project.
- Dashboard (visualizer node)
	- real-time data display 
		- UR5e & GELLO joint angular transition (figure-like  display ; x-axis=time, y-axis=angle [rad])
		- UR5e end-effector force / torque (figure-like display ; ; x-axis=time, y-axis=force [N], torque [N $\cdot& m])
		- captured images (horizontally arranged)
		- these three information are displayed in a designated way
		- this is mainly for showing the current progress properly in real-time.
		- this will not be used for training, but for offline visual censorship, I want you to save data once the process had finished.
		- reference : `cam_display_node.cpp` but raw image is sufficient, since no camera calibration is performed here.
- Data Collection Platform (data_logger_node)
	- I will use this human demonstration for imitation learning by
		- [Action Chunking with Transformer(ACT)](https://github.com/tonyzhaozh/act)
			- hugging face would be helpful for data management.
		- [Touch Dreaming](https://humanoid-touch-dream.github.io/)

	- data to log
		- time # elapsed time from the first captured image. first time should be 0.
		- /q_gello #GELLO joint angle
		- /gripper_gello #gello gripper
		- /q_robot #UR joint angle
    	- /robot_ee_pose #UR end-effector pose (3D? or 6D?)
    	- /robot_ee_twist # EE twist (7D? pos + quat.?)
    	- /ur_ft # force and torque (6D)
		- imgs (img1 and img2)
		- image will be obtained at the lowest frame rate (60 fps is expected)
		- all the data should be synchronized using timestamp in ROS or relevant timer, and each proprioception, force, and torque at the same time of image are saved. time from the initial image timing also save at the front
		- I don't want you to loose any of images and other obtained data at the moment when the image is obtained.
		- reference `data_logger_node.cpp`

#### Logged data
```text
time
frame_index
stamp_ns
camera_source
image1_name
image2_name
sync_error_sec

q_gello[6]
gripper_gello[1]
q_robot[6]

robot_ee_pose[7]
robot_ee_twist[6]
ur_ft[6]

image1_path
image2_path
```
- pose: 	[x, y, z, qx, qy, qz, qw]
- twist: 	[vx, vy, vz, wx, wy, wz]
- force/torque: [fx, fy, fz, tx, ty, tz]
- time : first camera pair defines 0.
	- time = current_pair_timestamp - first_pair_timestamp

- Dataset directories
- XIMEA version
```text
episode_000001/
├── data.csv
├── metadata.json
├── dashboard.mp4
└── images/
    ├── image1/             # XIMEA left
    │   ├── 0000000000.png
    │   └── ...
    └── image2/             # XIMEA right
        ├── 0000000000.png
        └── ...
```
- RealSense version
```text
episode_000002/
├── data.csv
├── metadata.json
├── dashboard.mp4
└── images/
    ├── image1/             # RGB
    │   ├── 0000000000.jpg
    │   └── ...
    └── image2/             # depth
        ├── 0000000000.png
        └── ...
```

#### Detail structure within cam_pkg
```text
cam_pkg/
├── CMakeLists.txt (done)
├── package.xml (done)
│
├── msg/ (done)
│   └── SynchronizedImages.msg
│
├── include/
│   └── cam_pkg/ (done)
│       └── cam_publish_node.h
│
├── src/
│   ├── cam_publish_node.cpp (done)
│   ├── data_logger_node.cpp (done)
│   └── display_node.cpp (done)
│
├── config/
│   └── data_collection.yaml (done)
│
├── launch/
│   └── data_collection.launch.py (done)
│
└── scripts/
    └── validate_episode.py (done)
```

#### Procedure
##### Camera selection
`cam_pkg/config/data_collection.yaml`
- In ximea camera, **two cameras** are necessary.
	- `image1_name` = `left`
	- `image2_name` = `right`
```yaml
cam_publish_node:
  ros__parameters:
    camera_mode: "ximea"
```
- In RealSense
	- RGB and depth are enabled;
	- the RGB and depth streams become one paired dataset sample.
	- `image1_name` = `rgb`
	- `image2_name` = `depth`

```yaml
cam_publish_node:
  ros__parameters:
    camera_mode: "realsense"
```

###### TODO before each episode
- Change both episode paths before each demonstration in `cam_pkg/config/data_collection.yaml`
```yaml
episode_name: "episode_000001"
dashboard_video: "/gello/datasets/episode_000001/dashboard.mp4"
```
- start
```bash
cd ~/batting_ws && ./start_gello_tmux.sh
## check connection with UR5e
## RPLACE IP ADDRESS with YOUR OWN.
ping -c 3 192.168.58.1

# terminal 1 : run UR controller
ros2 run ur_pkg ur_driver_node \
  --ros-args \
  --params-file \
  /gello/ros2_ws/src/ur_pkg/config/ur_driver_gello.yaml

#terminal 2 : run gello controller
ros2 launch gello_ros2 gello_step1.launch.py \
  use_simulation:=false

#terminal 3 : run UR safety controller for emergency
ros2 run ur_pkg gello_ur_safety_controller \
  --ros-args \
  --params-file \
  /gello/ros2_ws/src/ur_pkg/config/gello_ur_safety.yaml

#terminal 4 : start gello-based ur controller if alignment is precise enough
# Reset if required
ros2 service call /gello/reset_stop \
  std_srvs/srv/Trigger \
  "{}"

# Arm
ros2 service call /gello/arm \
  std_srvs/srv/SetBool \
  "{data: true}"

# Disarm
ros2 service call /gello/arm \
  std_srvs/srv/SetBool \
  "{data: false}"

#terminal 5 : Dashboard, image capturing, logging
ros2 launch cam_pkg \
  data_collection.launch.py \
  config:=/gello/ros2_ws/src/cam_pkg/config/data_collection.yaml

# if rebuild is necessary
cd /gello/ros2_ws && source /opt/ros/humble/setup.bash
colcon build --symlink-install --event-handlers console_direct+ 
source install/setup.bash
```
- **End an episode**
- Disarm teleoperation in Terminal 4.
- Stop Terminal 5 with Ctrl+C.
- Wait until the dashboard video and CSV close.
- Inspect the episode.
```bash
python3 \
  /gello/ros2_ws/src/cam_pkg/scripts/validate_episode.py \
  /gello/datasets/episode_000001
#{
#  "episode": "/gello/datasets/episode_000001",
#  "frames": 1800,
#  "source": "ximea",
#  "valid": true
#}

# Check the count of csv samples, image 1 and image 2
awk 'END {print NR - 1}' \
  /gello/datasets/episode_000001/data.csv
find \
  /gello/datasets/episode_000001/images/image1 \
  -type f \
  | wc -l
find \
  /gello/datasets/episode_000001/images/image2 \
  -type f \
  | wc -l

# check missing robot data
grep -i nan \
  /gello/datasets/episode_000001/data.csv \
  | head
```
- Assign a new episode name before restarting.

###### ACT and Hugging Face Preparation
For ximea mode
```text
observation.images.left
observation.images.right
```
For RealSense mode
```text
observation.images.rgb
observation.images.depth
```

- state
```text
observation.state:
    q_robot[6]
    gripper state[1]

action:
    q_gello[6]
    gripper_gello[1]
```
- additional observations
```text
ee_pose[7]
ee_twist[6]
ft[6]
```

#### Setup
- build docker image
```bash
cd ~/batting_ws/gello_software

chmod +x \
  scripts/launch.py \
  scripts/container_entrypoint.sh

docker build \
  --progress=plain \
  -t gello:latest \
  .

#verify the image
docker image inspect gello:latest \
  --format '{{json .Config.Entrypoint}}'

#Expected: ["/usr/local/bin/gello-container-entrypoint"]

# device check
# GELLO serial device
ls -l /dev/serial/by-id
# usb camera
lsusb
# docker gpu access
nvidia-smi
docker run --rm \
  --runtime=nvidia \
  nvidia/cuda:11.8.0-base-ubuntu22.04 \
  nvidia-smi

# x11
echo "${XAUTHORITY:-$HOME/.Xauthority}"
# if not permitted
xhost +si:localuser:root

# launch the container
cd ~/batting_ws && ./start_gello_tmux.sh
# or for building
cd ~/batting_ws && ./run_gello.sh
```

- Post-build verification 
- **XIMEA**
```bash
test -f /opt/XIMEA/include/xiApi.h
test -f /usr/lib/libm3api.so

test -f \
  /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.hpp

test -f \
  /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.cpp

# check dynamic linkage
ldconfig -p | grep m3api
```
- **RealSense**
```bash
source /opt/ros/humble/setup.bash

ros2 pkg prefix realsense2_camera
ros2 pkg prefix realsense2_description

#check hardware
rs-enumerate-devices
```

- **OpenCV**
```sh
pkg-config \
  --modversion \
  opencv4
```
- **YAML**
```sh
python3 -c \
"import yaml; print(yaml.__version__)"
```
- UR RTDE
```sh
test -f \
  /usr/local/include/ur_rtde/rtde_control_interface.h

ldconfig -p | grep rtde
```

- Inside the docker, build ROS workspace
```bash
cd /gello/ros2_ws && source /opt/ros/humble/setup.bash

# Clean only the updated camera package first
rm -rf \
  build/cam_pkg \
  install/cam_pkg
# Resolve dependencies
# UR is installed and built manually, so skip in rosdep
rosdep install \
  --from-paths src \
  --ignore-src \
  --skip-keys "ur_rtde" \
  -r \
  -y

# Build
colcon build \
  --symlink-install \
  --packages-select cam_pkg ur_pkg gello_ros2 \
  --event-handlers console_direct+

# source
source /gello/ros2_ws/install/setup.bash

# verify
ros2 pkg prefix cam_pkg
ros2 interface show \
  cam_pkg/msg/SynchronizedImages
```

- **dual XIMEA mode**
```yaml
camera_mode: "ximea"
```
- launch
```bash
ros2 launch cam_pkg \
  data_collection.launch.py \
  config:=/gello/ros2_ws/src/cam_pkg/config/data_collection.yaml

# verify
ros2 topic hz \
  /camera/synchronized_images

#chek the realsense was not started
ros2 node list | grep realsense
```
- **RealSense mode**
```yaml
camera_mode: "realsense"
```
```bash
ros2 launch cam_pkg data_collection.launch.py

#verify
ros2 topic hz \
  /camera/camera/color/image_raw

ros2 topic hz \
  /camera/camera/depth/image_rect_raw

ros2 topic hz \
  /camera/synchronized_images
```



#### XIMEA mode
```text
XIMEA leader ─────┐
                  ├── hardware-synchronized capture
XIMEA follower ───┘
                          │
                          ▼
            /camera/synchronized_images
          image1 = left, image2 = right
                          │
                ┌─────────┴─────────┐
                ▼                   ▼
        data_logger_node      display_node
```

#### ReaslSense mode

```text
RealSense RGB ────┐
                  ├── RGB-depth pairing
RealSense depth ──┘
                          │
                          ▼
            /camera/synchronized_images
          image1 = rgb, image2 = depth
                          │
                ┌─────────┴─────────┐
                ▼                   ▼
        data_logger_node      display_node
```

#### File Structure
```text
ros2_ws/
│
├── src/
│   │
│   ├── gello_ros2/
│   │   │
│   │   ├── gello_ros2/
│   │   │   ├── __init__.py
│   │   │   ├── gello_publisher_node.py
│   │   │   ├── mujoco_robot_control.py
│   │   │   └── urdf_visualizer_node.py #TBD
│   │   │
│   │   ├── config/
│   │   │   ├── gello_publisher.yaml
│   │   │   └── mujoco_robot_control.yaml
│   │   │
│   │   ├── launch/
│   │   │   ├── gello_step1.launch.py
│   │   │   ├── gello_sim.launch.py
│   │   │   └── gello_visualize.launch.py
│   │   │
│   │   ├── package.xml
│   │   ├── setup.py
│   │   └── resource/
│   │
│   └── ur_pkg/
│       │
│       ├── src/
│       │   │
│       │   ├── robot/
│       │   │   ├── ur_custom.cpp (done)
│       │   │   └── ik.cpp (done)
│       │   │
│       │   ├── ur_driver_node.cpp (done)
│       │   │
│       │   ├── gello_ur_safety_controller_node.cpp
│       │   │
│       │   ├── dashboard_logger_node.cpp
│       │   │
│       │   └── camera_sync_node.cpp
│       │
│       ├── include/
│       │   └── ur_pkg/
│       │       └── robot/
│       │           ├── ur_custom.h (done)
│       │           └── ik.h (done)
│       │   └── common_include.h (done) -> need to update Dockerfile & CMakeLists.txt
│       │
│       ├── config/
│       │   ├── ur_driver_gello.yaml (done)
│       │   └── gello_ur_safety.yaml
│       │
│       ├── launch/
│       │   ├── ur_driver.launch.py
│       │   ├── gello_teleop.launch.py
│       │   └── data_collection.launch.py
│       │
│       ├── package.xml
│       └── CMakeLists.txt (Need to revise torch settings in DockerFile.)
│   └── cam_pkg/
│       │
│       ├── src/
│       │   │
│       │   ├── display_node.cpp (need to implement)
│       │   │
│       │   ├── cam_publish_node.cpp (need to implement)
│       │   │
│       │   ├── data_logger_node.cpp (need to implement)
│       │
│       ├── include/
│       │   └── cam_pkg/ 
│       │       └── ximea/ (necessary files are implemented : done)
│       │       ├── common_include.h # need update
│       │       └── cam_publish_node.h # need update
│       │
│       ├── config/
│       │   ├── data_collection.yaml #basic settings for data collection
│       │
│       ├── launch/
│       │   ├── data_collection.launch.py (proper name and necessary launch file)
│       │
│       ├── package.xml (done)
│       └── CMakeLists.txt (done)
│
└── install/
```

##### URDriverNode
- **Publish**
```text
/q_robot
/robot_ee_pose
/robot_ee_twist
/ur_ft
/ur_manipulability
/ur_driver_status
```
- **Subscribe**
```text
/robot_qdot_cmd
/ur_driver/enable
/ur_driver/software_stop
```

##### GelloUrSafetyController
- latched software stop for a likely GELLO drop. 
- A drop is inferred when any of these occurs:
	- leader joint step exceeds 0.25 rad between received messages;
	- leader inferred velocity exceeds 2.0 rad/s;
	- leader inferred acceleration exceeds 20 rad/s²;
	- tracking error exceeds 0.30 rad;
	- GELLO or robot message becomes stale;
	- nonfinite data is received;
	- driver reports insufficient manipulability;
	- joint position enters the configured hard-limit margin.
- The stop publishes
```text
/robot_qdot_cmd = [0, 0, 0, 0, 0, 0]
/ur_driver/software_stop = true
```

### Reference
- If you use Frank (Not for UR user) 	: go to `gello_software/ros2/README.md`
- Source files 		: `gello_software/gello/`
	- `robot/ur.py` 					: UR robot controller (follower)
	- `dm_control_tasks/arms/ur5e.py`	: GELLO controller (leader)
	- `zmq_core/robot_node.py`			: Robot controller node
	- `env.py`							: Foundational UI for robot state management.
- Script files 		: `gello_software/`
	- `gello_get_offset.py` : seems to GELLO calibration.
	- `visualize_example.py`: Franka on MuJoCo env.
	- `arm_blocks_play.py`

- Download .urdf file for target robot.
- [UR5e](https://github.com/Daniella1/urdf_files_dataset/blob/main/urdf_files/ros-industrial/xacro_generated/universal_robots/ur_description/urdf/ur5e.urdf)
- move to `gello_software/gello/factr/urdf/yam_active_gello/ur5e.urdf`
```bash
cd ~/batting_ws && curl -L https://raw.githubusercontent.com/Daniella1/urdf_files_dataset/main/urdf_files/ros-industrial/xacro_generated/universal_robots/ur_description/urdf/ur5e.urdf -o gello_software/gello/factr/urdf/yam_active_gello/ur5e.urdf
```

# Software Structure
```text
gello_software/
├── configs/
│   └── gello_ur_sim_test.yaml
├── ros2_ws/
│   └── src/
│       └── gello_ros2/
│           ├── gello_ros2/
│           │   ├── __init__.py
│           │   └── gello_publisher_node.py
│           ├── launch/
│           │   └── gello_step1.launch.py
│           ├── config/
│           │   └── gello_publisher.yaml
│           ├── resource/
│           │   └── gello_ros2
│           ├── package.xml
│           ├── setup.cfg
│           └── setup.py
```

## Setup
```bash
cd /gello/ros2_ws/
chmod +x setup_ros2_directory.sh
./setup_ros2_directory.sh
```


## Data Collection

### Nodes
1. **Dashboard** Node
	- Data logging for trainig the deep learning model.
	- Display current robot status.
	- (future implementation: TBD) capture images.
	- Termination handling : Timer-based termination (10 seconds or designated time duration) 
	- subscribe
		- `\q_gello`
		- `\q_ur`
		- `\pose_ee`
		- `\f_ee`
		- `\tau_ee`
		- Not necessary now
		 	- `\img1`,`\img2` for XIMEA
			- `\rgb`,`\depth` for RealSense  
2. **GELLO** Node
	- acquire teleoperator commands
	- process the commands for UR robot
	- publish robot motion command `\q_gello`
3. **Robot Control** Node
	- subscribe robot motion command `\q_gello`
	- publish robot status.
		- `\q_ur` 		: current robot joint configuration
		- `\pose_ee` 	: End-effector (EE) 6D pose (x,y,z,rot_x,rot_y,rot_z)
		- `\f_ee`		: EE 3D force (fx,fy,fz)
		- `\tau_ee`		: EE 3D torque (tau_x,tau_y,tau_z)
4. **Camera** Node (Not necessary at the first implementation)
	- Publish image data
		- Two types of cameras : Selected by the arguments in launch file
			- 4.1 **Ximea camera** (args.cam="ximea", args.fps=60 (default))
				- publish two images : `\img1`,`\img2` 
			- 4.2 **Intel RealSense** (args.cam="realsense", args.fps=30 (default))
				- publish two images : `\rgb`,`\depth` (TBD)
				- `gello_software/gello/cameras/realsense_camera.py`

# Problem Shooting
## 1. Bytes are being received, but the SDK cannot parse them as a valid status packet
### Check 1 : same ID is assigned to the Dynamixel motors
- Check with Dynamixel Wizards for assigned ID
- Mutually exclusive ID settings are necessary.

- Change IDs using [DYNAMIXEL Wizard 2.0](https://docs.robotis.com/docs/software/dynamixel_wizard_2_0/introduction/)
1. Turn off motor power.
2. Connect only one motor to the U2D2.
3. Turn on power.
4. Open DYNAMIXEL Wizard 2.0.
5. Exit Docker
```bash
exit
```
6. Scan with:
	- Protocol 2.0
	- Baud rate 57600
	- Select the motor.
	- Change its ID to the intended value.
	- Repeat for every motor.
	- Connect the full chain only after every motor has a unique ID.

### Check 2 : authority for the docker image
6. Give authority
```bash
sudo usermod -aG dialout "$USER"
#verify the group
getent group dialout
#reboot
sudo reboot
#check group
groups
# check dialout is listed.
# check the U2D2 device
ls -l /dev/ttyUSB0
# expected output : crw-rw---- 1 root dialout ... /dev/ttyUSB0
# test whehter your user can open it
test -r /dev/ttyUSB0 && test -w /dev/ttyUSB0 \
&& echo "U2D2 permission OK" \
|| echo "U2D2 permission denied"
```

```bash
python scripts/gello_get_offset.py   --port /dev/ttyUSB0   --start-joints 0 0 0 0 0 0   --joint-signs 1 -1 -1 -1 1 1   --gripper
### Output
/dev/ttyUSB0"

Attempting to initialize Dynamixel driver (attempt 1/3)
-3001
0
port: /dev/ttyUSB0, Failed to set torque mode for Dynamixel with ID 2
Successfully initialized Dynamixel driver on /dev/ttyUSB0
warning, comm failed: -3002
warning, comm failed: -3002
warning, comm failed: -3002
```
- Check compatible settings
- Crate a scaner for 1st motor
```bash
cat > /tmp/scan_dynamixel.py <<'PY'
from dynamixel_sdk import PortHandler, PacketHandler

PORT = "/dev/ttyUSB0"
DXL_ID = 1

BAUDRATES = [
    57600,
    115200,
    1000000,
    2000000,
    3000000,
]

PROTOCOLS = [1.0, 2.0]

for protocol in PROTOCOLS:
    for baudrate in BAUDRATES:
        port = PortHandler(PORT)
        packet = PacketHandler(protocol)

        try:
            if not port.openPort():
                print(
                    f"Protocol {protocol}, baud {baudrate}: "
                    "failed to open port"
                )
                continue

            if not port.setBaudRate(baudrate):
                print(
                    f"Protocol {protocol}, baud {baudrate}: "
                    "failed to set baud rate"
                )
                continue

            model, result, error = packet.ping(port, DXL_ID)

            print(
                f"Protocol={protocol}, baud={baudrate}, ID={DXL_ID}: "
                f"model={model}, result={result}, error={error}, "
                f"message={packet.getTxRxResult(result)}"
            )

            if result == 0 and error == 0:
                print()
                print("SUCCESS")
                print(f"Protocol: {protocol}")
                print(f"Baud rate: {baudrate}")
                print(f"DYNAMIXEL ID: {DXL_ID}")
                print(f"Model number: {model}")
                raise SystemExit(0)

        finally:
            port.closePort()

print()
print("No valid response was found.")
raise SystemExit(1)
PY
```
- Run Scanner
```bash
python /tmp/scan_dynamixel.py
```
- Check the result
```bash
Protocol=1.0, baud=57600, ID=1:
model=..., result=0, error=0
```

- Create scanner for all expected GELLO IDs
```bash
cat > /tmp/scan_gello_ids.py <<'PY'
from dynamixel_sdk import PacketHandler, PortHandler

PORT = "/dev/ttyUSB0"
BAUDRATE = 57600
PROTOCOL_VERSION = 2.0

port = PortHandler(PORT)
packet = PacketHandler(PROTOCOL_VERSION)

if not port.openPort():
    raise RuntimeError(f"Failed to open {PORT}")

if not port.setBaudRate(BAUDRATE):
    port.closePort()
    raise RuntimeError(f"Failed to set baud rate to {BAUDRATE}")

detected_ids = []

try:
    for dxl_id in range(1, 8):
        model, result, error = packet.ping(port, dxl_id)

        if result == 0 and error == 0:
            detected_ids.append(dxl_id)
            print(
                f"ID {dxl_id}: OK, "
                f"model={model}, "
                f"protocol={PROTOCOL_VERSION}, "
                f"baud={BAUDRATE}"
            )
        else:
            print(
                f"ID {dxl_id}: FAILED, "
                f"result={result}, "
                f"error={error}, "
                f"message={packet.getTxRxResult(result)}"
            )
finally:
    port.closePort()

print()
print(f"Detected IDs: {detected_ids}")

expected_arm_ids = list(range(1, 7))

if all(dxl_id in detected_ids for dxl_id in expected_arm_ids):
    print("All six GELLO arm joints were detected.")
else:
    missing = [
        dxl_id
        for dxl_id in expected_arm_ids
        if dxl_id not in detected_ids
    ]
    print(f"Missing GELLO arm IDs: {missing}")

if 7 in detected_ids:
    print("Gripper ID 7 was detected. Use --gripper.")
else:
    print("Gripper ID 7 was not detected. Use --no-gripper.")
PY
```
- Run
```bash
python /tmp/scan_gello_ids.py
```
- have error of `-3001`
- Stop other processes and reset the adapter
```bash
fuser -k /dev/ttyUSB0 2>/dev/null || true
lsof /dev/ttyUSB0 || true
```
- Turn off the GELLO motor power.
- Unplug the USB/FTDI adapter.
- Wait five seconds.
- Reconnect USB.
- Turn GELLO power back on.
- Exit and relaunch the container because its device mapping was established at startup.
- run
```bash
ls -l /dev/ttyUSB0
python /tmp/scan_gello_ids.py
```

## Troubleshooting2
- X11 authorization is failing
```bash
Authorization required, but no authorization protocol specified
GLFWError: (65550) b'X11: Failed to open display :0'
ERROR: could not initialize GLFW
```
- Investigate the authority
```bash
#Within a docker image
echo $DISPLAY
echo $XAUTHORITY
#root@tk-Endeavor-MR8300-W:/gello/ros2_ws# echo $DISPLAY
#:0
#root@tk-Endeavor-MR8300-W:/gello/ros2_ws# echo $XAUTHORITY
#

#On the host machine
xhost +SI:localuser:root
```



# Reference

## `gello_ur5e_sim.yaml`
```yaml
# Simulation configuration for YAM robot - equivalent to sim_yam + gello
robot:
  _target_: gello.robots.sim_robot.MujocoRobotServer
  xml_path: "third_party/mujoco_menagerie/universal_robots_ur5e/ur5e.xml"
  gripper_xml_path: null
  host: "127.0.0.1"
  port: 6001

agent:
  _target_: gello.agents.gello_agent.GelloAgent
  port: "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTB8HNLG-if00-port0"
  dynamixel_config:
    _target_: gello.agents.gello_agent.DynamixelRobotConfig
    joint_ids: [1, 2, 3, 4, 5, 6]
    joint_offsets: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    joint_signs: [1, -1, -1, -1, 1, 1]
    gripper_config: [7, 0, 0]
  start_joints: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

hz: 30
```

## `third_party/mujoco_managerie/universal_robots_ur5e/README.md`
```markdown
# Universal Robots UR5e Description (MJCF)

> [!IMPORTANT]
> Requires MuJoCo 2.3.3 or later.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md) for a full history of changes.

## Overview

This package contains a simplified robot description (MJCF) of the
[UR5e](https://www.universal-robots.com/products/ur5-robot/) developed by
[Universal Robots](https://www.universal-robots.com/). It is derived from the
[publicly available URDF
description](https://github.com/ros-industrial/universal_robot/tree/kinetic-devel/ur_e_description).

<p float="left">
  <img src="ur5e.png" width="400">
</p>

### URDF → MJCF derivation steps

1. Converted the DAE [mesh
   files](https://github.com/ros-industrial/universal_robot/tree/kinetic-devel/ur_e_description/meshes/ur5e/visual)
   to OBJ format using [Blender](https://www.blender.org/).
2. Processed `.obj` files with  [`obj2mjcf`](https://github.com/kevinzakka/obj2mjcf).
3. Added `<mujoco> <compiler discardvisual="false"/> </mujoco>` to the URDF's
   `<robot>` clause in order to preserve visual geometries.
4. Loaded the URDF into MuJoCo and saved a corresponding MJCF.
5. Added a tracking light to the base.
6. Manually edited the MJCF to extract common properties into the `<default>` section.
7. Added position-controlled actuators. Max joint torque values were taken from
   [here](https://www.universal-robots.com/articles/ur/robot-care-maintenance/max-joint-torques/).
8. Added home joint configuration as a `keyframe`.
9. Manually designed collision geometries.
10. Added `scene.xml` which includes the robot, with a textured ground plane, skybox and haze.

## License

This model is released under a [BSD-3-Clause License](LICENSE).
```

## `gello/robots/sim_robot.py` for MujocoRobotServer class
```python
import pickle
import threading
import time
from typing import Any, Dict, Optional

import mujoco
import mujoco.viewer
import numpy as np
import zmq
from dm_control import mjcf

from gello.robots.robot import Robot

assert mujoco.viewer is mujoco.viewer


def attach_hand_to_arm(
    arm_mjcf: mjcf.RootElement,
    hand_mjcf: mjcf.RootElement,
) -> None:
    """Attaches a hand to an arm.

    The arm must have a site named "attachment_site".

    Taken from https://github.com/deepmind/mujoco_menagerie/blob/main/FAQ.md#how-do-i-attach-a-hand-to-an-arm

    Args:
      arm_mjcf: The mjcf.RootElement of the arm.
      hand_mjcf: The mjcf.RootElement of the hand.

    Raises:
      ValueError: If the arm does not have a site named "attachment_site".
    """
    physics = mjcf.Physics.from_mjcf_model(hand_mjcf)

    attachment_site = arm_mjcf.find("site", "attachment_site")
    if attachment_site is None:
        raise ValueError("No attachment site found in the arm model.")

    # Expand the ctrl and qpos keyframes to account for the new hand DoFs.
    arm_key = arm_mjcf.find("key", "home")
    if arm_key is not None:
        hand_key = hand_mjcf.find("key", "home")
        if hand_key is None:
            arm_key.ctrl = np.concatenate([arm_key.ctrl, np.zeros(physics.model.nu)])
            arm_key.qpos = np.concatenate([arm_key.qpos, np.zeros(physics.model.nq)])
        else:
            arm_key.ctrl = np.concatenate([arm_key.ctrl, hand_key.ctrl])
            arm_key.qpos = np.concatenate([arm_key.qpos, hand_key.qpos])

    attachment_site.attach(hand_mjcf)


def build_scene(robot_xml_path: str, gripper_xml_path: Optional[str] = None):
    # assert robot_xml_path.endswith(".xml")

    arena = mjcf.RootElement()
    arm_simulate = mjcf.from_path(robot_xml_path)
    # arm_copy = mjcf.from_path(xml_path)

    if gripper_xml_path is not None:
        # attach gripper to the robot at "attachment_site"
        gripper_simulate = mjcf.from_path(gripper_xml_path)
        attach_hand_to_arm(arm_simulate, gripper_simulate)

    arena.worldbody.attach(arm_simulate)
    # arena.worldbody.attach(arm_copy)

    return arena


class ZMQServerThread(threading.Thread):
    def __init__(self, server):
        super().__init__()
        self._server = server

    def run(self):
        self._server.serve()

    def terminate(self):
        self._server.stop()


class ZMQRobotServer:
    """A class representing a ZMQ server for a robot."""

    def __init__(self, robot: Robot, host: str = "127.0.0.1", port: int = 5556):
        self._robot = robot
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REP)
        addr = f"tcp://{host}:{port}"
        self._socket.bind(addr)
        self._stop_event = threading.Event()

    def serve(self) -> None:
        """Serve the robot state and commands over ZMQ."""
        self._socket.setsockopt(zmq.RCVTIMEO, 1000)  # Set timeout to 1000 ms
        while not self._stop_event.is_set():
            try:
                message = self._socket.recv()
                request = pickle.loads(message)

                # Call the appropriate method based on the request
                method = request.get("method")
                args = request.get("args", {})
                result: Any
                if method == "num_dofs":
                    result = self._robot.num_dofs()
                elif method == "get_joint_state":
                    result = self._robot.get_joint_state()
                elif method == "command_joint_state":
                    result = self._robot.command_joint_state(**args)
                elif method == "get_observations":
                    result = self._robot.get_observations()
                else:
                    result = {"error": "Invalid method"}
                    print(result)
                    raise NotImplementedError(
                        f"Invalid method: {method}, {args, result}"
                    )

                self._socket.send(pickle.dumps(result))
            except zmq.error.Again:
                print("Timeout in ZMQLeaderServer serve")
                # Timeout occurred, check if the stop event is set

    def stop(self) -> None:
        self._stop_event.set()
        self._socket.close()
        self._context.term()


class MujocoRobotServer:
    def __init__(
        self,
        xml_path: str,
        gripper_xml_path: Optional[str] = None,
        host: str = "127.0.0.1",
        port: int = 5556,
        print_joints: bool = False,
    ):
        self._has_gripper = gripper_xml_path is not None
        arena = build_scene(xml_path, gripper_xml_path)

        assets: Dict[str, str] = {}
        for asset in arena.asset.all_children():
            if asset.tag == "mesh":
                f = asset.file
                assets[f.get_vfs_filename()] = asset.file.contents

        xml_string = arena.to_xml_string()
        # save xml_string to file
        with open("arena.xml", "w") as f:
            f.write(xml_string)

        self._model = mujoco.MjModel.from_xml_string(xml_string, assets)
        self._data = mujoco.MjData(self._model)

        self._num_joints = self._model.nu

        self._joint_state = np.zeros(self._num_joints)
        self._joint_cmd = self._joint_state

        self._zmq_server = ZMQRobotServer(robot=self, host=host, port=port)
        self._zmq_server_thread = ZMQServerThread(self._zmq_server)

        self._print_joints = print_joints

    def num_dofs(self) -> int:
        return self._num_joints

    def get_joint_state(self) -> np.ndarray:
        return self._joint_state

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        assert len(joint_state) == self._num_joints, (
            f"Expected joint state of length {self._num_joints}, "
            f"got {len(joint_state)}."
        )
        if self._has_gripper:
            _joint_state = joint_state.copy()
            _joint_state[-1] = _joint_state[-1] * 255
            self._joint_cmd = _joint_state
        else:
            self._joint_cmd = joint_state.copy()

    def freedrive_enabled(self) -> bool:
        return True

    def set_freedrive_mode(self, enable: bool):
        pass

    def get_observations(self) -> Dict[str, np.ndarray]:
        joint_positions = self._data.qpos.copy()[: self._num_joints]
        joint_velocities = self._data.qvel.copy()[: self._num_joints]
        ee_site = "attachment_site"
        try:
            ee_pos = self._data.site_xpos.copy()[
                mujoco.mj_name2id(self._model, 6, ee_site)
            ]
            ee_mat = self._data.site_xmat.copy()[
                mujoco.mj_name2id(self._model, 6, ee_site)
            ]
            ee_quat = np.zeros(4)
            mujoco.mju_mat2Quat(ee_quat, ee_mat)
        except Exception:
            ee_pos = np.zeros(3)
            ee_quat = np.zeros(4)
            ee_quat[0] = 1
        gripper_pos = self._data.qpos.copy()[self._num_joints - 1]
        return {
            "joint_positions": joint_positions,
            "joint_velocities": joint_velocities,
            "ee_pos_quat": np.concatenate([ee_pos, ee_quat]),
            "gripper_position": gripper_pos,
        }

    def serve(self) -> None:
        # start the zmq server
        self._zmq_server_thread.start()
        with mujoco.viewer.launch_passive(self._model, self._data) as viewer:
            while viewer.is_running():
                step_start = time.time()

                # mj_step can be replaced with code that also evaluates
                # a policy and applies a control signal before stepping the physics.
                self._data.ctrl[:] = self._joint_cmd
                # self._data.qpos[:] = self._joint_cmd
                mujoco.mj_step(self._model, self._data)
                self._joint_state = self._data.qpos.copy()[: self._num_joints]

                if self._print_joints:
                    print(self._joint_state)

                # Example modification of a viewer option: toggle contact points every two seconds.
                with viewer.lock():
                    # TODO remove?
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(
                        self._data.time % 2
                    )

                # Pick up changes to the physics state, apply perturbations, update options from GUI.
                viewer.sync()

                # Rudimentary time keeping, will drift relative to wall clock.
                time_until_next_step = self._model.opt.timestep - (
                    time.time() - step_start
                )
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)

    def stop(self) -> None:
        self._zmq_server_thread.join()

    def __del__(self) -> None:
        self.stop()
```

## `gello/agents/gello_agent.py` for GelloAgent and DynamixelRobotConfig classes
```python
import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from gello.agents.agent import Agent
from gello.robots.dynamixel import DynamixelRobot


@dataclass
class DynamixelRobotConfig:
    joint_ids: Sequence[int]
    """The joint ids of GELLO (not including the gripper). Usually (1, 2, 3 ...)."""

    joint_offsets: Sequence[float]
    """The joint offsets of GELLO. There needs to be a joint offset for each joint_id and should be a multiple of pi/2."""

    joint_signs: Sequence[int]
    """The joint signs of GELLO. There needs to be a joint sign for each joint_id and should be either 1 or -1.

    This will be different for each arm design. Refernce the examples below for the correct signs for your robot.
    """

    gripper_config: Tuple[int, int, int]
    """The gripper config of GELLO. This is a tuple of (gripper_joint_id, degrees in open_position, degrees in closed_position)."""

    def __post_init__(self):
        assert len(self.joint_ids) == len(self.joint_offsets)
        assert len(self.joint_ids) == len(self.joint_signs)

    def make_robot(
        self, port: str = "/dev/ttyUSB0", start_joints: Optional[np.ndarray] = None
    ) -> DynamixelRobot:
        return DynamixelRobot(
            joint_ids=self.joint_ids,
            joint_offsets=list(self.joint_offsets),
            real=True,
            joint_signs=list(self.joint_signs),
            port=port,
            gripper_config=self.gripper_config,
            start_joints=start_joints,
        )


PORT_CONFIG_MAP: Dict[str, DynamixelRobotConfig] = {
    # xArm
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT3M9NVB-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6, 7),
        joint_offsets=(
            3 * np.pi / 2,
            2 * np.pi / 2,
            1 * np.pi / 2,
            4 * np.pi / 2,
            -2 * np.pi / 2 + 2 * np.pi,
            3 * np.pi / 2,
            4 * np.pi / 2,
        ),
        joint_signs=(1, -1, 1, 1, 1, -1, 1),
        gripper_config=(8, 195, 152),
    ),
    # yam
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTA2U4GA-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6),
        joint_offsets=[
            0 * np.pi,
            2 * np.pi / 2,
            4 * np.pi / 2,
            6 * np.pi / 6,
            5 * np.pi / 3,
            2 * np.pi / 2,
        ],
        joint_signs=(1, -1, -1, -1, 1, 1),
        gripper_config=(
            7,
            -30,
            24,
        ),  # Reversed: now starts open (-30) and closes on press (24)
    ),
    # Left UR
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBEIA-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6),
        joint_offsets=(
            0,
            1 * np.pi / 2 + np.pi,
            np.pi / 2 + 0 * np.pi,
            0 * np.pi + np.pi / 2,
            np.pi - 2 * np.pi / 2,
            -1 * np.pi / 2 + 2 * np.pi,
        ),
        joint_signs=(1, 1, -1, 1, 1, 1),
        gripper_config=(7, 20, -22),
    ),
    # Right UR
    "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT7WBG6A-if00-port0": DynamixelRobotConfig(
        joint_ids=(1, 2, 3, 4, 5, 6),
        joint_offsets=(
            np.pi + 0 * np.pi,
            2 * np.pi + np.pi / 2,
            2 * np.pi + np.pi / 2,
            2 * np.pi + np.pi / 2,
            1 * np.pi,
            3 * np.pi / 2,
        ),
        joint_signs=(1, 1, -1, 1, 1, 1),
        gripper_config=(7, 286, 248),
    ),
}


class GelloAgent(Agent):
    def __init__(
        self,
        port: str,
        dynamixel_config: Optional[DynamixelRobotConfig] = None,
        start_joints: Optional[np.ndarray] = None,
    ):
        # Ensure start_joints is a numpy array if provided
        if start_joints is not None and not isinstance(start_joints, np.ndarray):
            start_joints = np.array(start_joints)
        if dynamixel_config is not None:
            self._robot = dynamixel_config.make_robot(
                port=port, start_joints=start_joints
            )
        else:
            assert os.path.exists(port), port
            assert port in PORT_CONFIG_MAP, f"Port {port} not in config map"

            config = PORT_CONFIG_MAP[port]
            self._robot = config.make_robot(port=port, start_joints=start_joints)

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        return self._robot.get_joint_state()
```


## `robots/ur.py`
```python
from typing import Dict

import numpy as np

from gello.robots.robot import Robot


class URRobot(Robot):
    """A class representing a UR robot."""

    def __init__(self, robot_ip: str = "192.168.1.10", no_gripper: bool = False):
        import rtde_control
        import rtde_receive

        [print("in ur robot") for _ in range(4)]
        try:
            self.robot = rtde_control.RTDEControlInterface(robot_ip)
        except Exception as e:
            print(e)
            print(robot_ip)

        self.r_inter = rtde_receive.RTDEReceiveInterface(robot_ip)
        if not no_gripper:
            from gello.robots.robotiq_gripper import RobotiqGripper

            self.gripper = RobotiqGripper()
            self.gripper.connect(hostname=robot_ip, port=63352)
            print("gripper connected")
            # gripper.activate()

        [print("connect") for _ in range(4)]

        self._free_drive = False
        self.robot.endFreedriveMode()
        self._use_gripper = not no_gripper

    def num_dofs(self) -> int:
        """Get the number of joints of the robot.

        Returns:
            int: The number of joints of the robot.
        """
        if self._use_gripper:
            return 7
        return 6

    def _get_gripper_pos(self) -> float:
        import time

        time.sleep(0.01)
        gripper_pos = self.gripper.get_current_position()
        assert 0 <= gripper_pos <= 255, "Gripper position must be between 0 and 255"
        return gripper_pos / 255

    def get_joint_state(self) -> np.ndarray:
        """Get the current state of the leader robot.

        Returns:
            T: The current state of the leader robot.
        """
        robot_joints = self.r_inter.getActualQ()
        if self._use_gripper:
            gripper_pos = self._get_gripper_pos()
            pos = np.append(robot_joints, gripper_pos)
        else:
            pos = robot_joints
        return pos

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        """Command the leader robot to a given state.

        Args:
            joint_state (np.ndarray): The state to command the leader robot to.
        """
        velocity = 0.5
        acceleration = 0.5
        dt = 1.0 / 500  # 2ms
        lookahead_time = 0.2
        gain = 100

        robot_joints = joint_state[:6]
        t_start = self.robot.initPeriod()
        self.robot.servoJ(
            robot_joints, velocity, acceleration, dt, lookahead_time, gain
        )
        if self._use_gripper:
            gripper_pos = joint_state[-1] * 255
            self.gripper.move(gripper_pos, 255, 10)
        self.robot.waitPeriod(t_start)

    def freedrive_enabled(self) -> bool:
        """Check if the robot is in freedrive mode.

        Returns:
            bool: True if the robot is in freedrive mode, False otherwise.
        """
        return self._free_drive

    def set_freedrive_mode(self, enable: bool) -> None:
        """Set the freedrive mode of the robot.

        Args:
            enable (bool): True to enable freedrive mode, False to disable it.
        """
        if enable and not self._free_drive:
            self._free_drive = True
            self.robot.freedriveMode()
        elif not enable and self._free_drive:
            self._free_drive = False
            self.robot.endFreedriveMode()

    def get_observations(self) -> Dict[str, np.ndarray]:
        joints = self.get_joint_state()
        pos_quat = np.zeros(7)
        gripper_pos = np.array([joints[-1]])
        return {
            "joint_positions": joints,
            "joint_velocities": joints,
            "ee_pos_quat": pos_quat,
            "gripper_position": gripper_pos,
        }


def main():
    robot_ip = "192.168.1.11"
    ur = URRobot(robot_ip, no_gripper=True)
    print(ur)
    ur.set_freedrive_mode(True)
    print(ur.get_observations())


if __name__ == "__main__":
    main()
```

## `dm_control_tasks/arms/ur5e.py`
```python
"""UR5e composer class."""

from pathlib import Path
from typing import Optional, Union

from dm_control import mjcf

from gello.dm_control_tasks.arms.manipulator import Manipulator
from gello.dm_control_tasks.mjcf_utils import MENAGERIE_ROOT


class UR5e(Manipulator):
    GRIPPER_XML = MENAGERIE_ROOT / "robotiq_2f85" / "2f85.xml"
    XML = MENAGERIE_ROOT / "universal_robots_ur5e" / "ur5e.xml"

    def _build(
        self,
        name: str = "UR5e",
        xml_path: Union[str, Path] = XML,
        gripper_xml_path: Optional[Union[str, Path]] = GRIPPER_XML,
    ) -> None:
        super()._build(name=name, xml_path=xml_path, gripper_xml_path=gripper_xml_path)

    @property
    def flange(self) -> mjcf.Element:
        return self._mjcf_root.find("site", "attachment_site")

```

## `zmq_core/robot_node.py`
```python
import pickle
import threading
from typing import Any, Dict

import numpy as np
import zmq

from gello.robots.robot import Robot

DEFAULT_ROBOT_PORT = 6000


class ZMQServerRobot:
    def __init__(
        self,
        robot: Robot,
        port: int = DEFAULT_ROBOT_PORT,
        host: str = "127.0.0.1",
    ):
        self._robot = robot
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REP)
        addr = f"tcp://{host}:{port}"
        debug_message = f"Robot Sever Binding to {addr}, Robot: {robot}"
        print(debug_message)
        self._timout_message = f"Timeout in Robot Server, Robot: {robot}"
        self._socket.bind(addr)
        self._stop_event = threading.Event()

    def serve(self) -> None:
        """Serve the leader robot state over ZMQ."""
        self._socket.setsockopt(zmq.RCVTIMEO, 1000)  # Set timeout to 1000 ms
        while not self._stop_event.is_set():
            try:
                # Wait for next request from client
                message = self._socket.recv()
                request = pickle.loads(message)

                # Call the appropriate method based on the request
                method = request.get("method")
                args = request.get("args", {})
                result: Any
                if method == "num_dofs":
                    result = self._robot.num_dofs()
                elif method == "get_joint_state":
                    result = self._robot.get_joint_state()
                elif method == "command_joint_state":
                    result = self._robot.command_joint_state(**args)
                elif method == "get_observations":
                    result = self._robot.get_observations()
                else:
                    result = {"error": "Invalid method"}
                    print(result)
                    raise NotImplementedError(
                        f"Invalid method: {method}, {args, result}"
                    )

                self._socket.send(pickle.dumps(result))
            except zmq.Again:
                # Timeout occurred - don't spam the console
                pass

    def stop(self) -> None:
        """Signal the server to stop serving."""
        self._stop_event.set()


class ZMQClientRobot(Robot):
    """A class representing a ZMQ client for a leader robot."""

    def __init__(self, port: int = DEFAULT_ROBOT_PORT, host: str = "127.0.0.1"):
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REQ)
        self._socket.connect(f"tcp://{host}:{port}")

    def num_dofs(self) -> int:
        """Get the number of joints in the robot.

        Returns:
            int: The number of joints in the robot.
        """
        request = {"method": "num_dofs"}
        send_message = pickle.dumps(request)
        self._socket.send(send_message)
        result = pickle.loads(self._socket.recv())
        return result

    def get_joint_state(self) -> np.ndarray:
        """Get the current state of the leader robot.

        Returns:
            T: The current state of the leader robot.
        """
        request = {"method": "get_joint_state"}
        send_message = pickle.dumps(request)
        try:
            self._socket.send(send_message)
            result = pickle.loads(self._socket.recv())
            if isinstance(result, dict) and "error" in result:
                raise RuntimeError(result["error"])
            return result
        except zmq.Again:
            raise RuntimeError("ZMQ timeout - robot may be disconnected")

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        """Command the leader robot to the given state.

        Args:
            joint_state (T): The state to command the leader robot to.
        """
        request = {
            "method": "command_joint_state",
            "args": {"joint_state": joint_state},
        }
        send_message = pickle.dumps(request)
        self._socket.send(send_message)
        result = pickle.loads(self._socket.recv())
        return result

    def get_observations(self) -> Dict[str, np.ndarray]:
        """Get the current observations of the leader robot.

        Returns:
            Dict[str, np.ndarray]: The current observations of the leader robot.
        """
        request = {"method": "get_observations"}
        send_message = pickle.dumps(request)
        try:
            self._socket.send(send_message)
            result = pickle.loads(self._socket.recv())
            if isinstance(result, dict) and "error" in result:
                raise RuntimeError(result["error"])
            return result
        except zmq.Again:
            raise RuntimeError("ZMQ timeout - robot may be disconnected")

    def close(self) -> None:
        """Close the ZMQ socket and context."""
        self._socket.close()
        self._context.term()

```

## `env.py`
```python
import time
from typing import Any, Dict, Optional

import numpy as np

from gello.cameras.camera import CameraDriver
from gello.robots.robot import Robot


class Rate:
    def __init__(self, rate: float):
        self.last = time.time()
        self.rate = rate

    def sleep(self) -> None:
        while self.last + 1.0 / self.rate > time.time():
            time.sleep(0.0001)
        self.last = time.time()


class RobotEnv:
    def __init__(
        self,
        robot: Robot,
        control_rate_hz: float = 100.0,
        camera_dict: Optional[Dict[str, CameraDriver]] = None,
    ) -> None:
        self._robot = robot
        self._rate = Rate(control_rate_hz)
        self._camera_dict = {} if camera_dict is None else camera_dict

    def robot(self) -> Robot:
        """Get the robot object.

        Returns:
            robot: the robot object.
        """
        return self._robot

    def __len__(self):
        return 0

    def step(self, joints: np.ndarray) -> Dict[str, Any]:
        """Step the environment forward.

        Args:
            joints: joint angles command to step the environment with.

        Returns:
            obs: observation from the environment.
        """
        assert len(joints) == (
            self._robot.num_dofs()
        ), f"input:{len(joints)}, robot:{self._robot.num_dofs()}"
        assert self._robot.num_dofs() == len(joints)
        self._robot.command_joint_state(joints)
        self._rate.sleep()
        return self.get_obs()

    def get_obs(self) -> Dict[str, Any]:
        """Get observation from the environment.

        Returns:
            obs: observation from the environment.
        """
        observations = {}
        for name, camera in self._camera_dict.items():
            image, depth = camera.read()
            observations[f"{name}_rgb"] = image
            observations[f"{name}_depth"] = depth

        robot_obs = self._robot.get_observations()
        assert "joint_positions" in robot_obs
        assert "joint_velocities" in robot_obs
        assert "ee_pos_quat" in robot_obs
        observations["joint_positions"] = robot_obs["joint_positions"]
        observations["joint_velocities"] = robot_obs["joint_velocities"]
        observations["ee_pos_quat"] = robot_obs["ee_pos_quat"]
        observations["gripper_position"] = robot_obs["gripper_position"]
        return observations


def main() -> None:
    pass


if __name__ == "__main__":
    main()

```

## `gello_get_offset.py`
```python
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import tyro

from gello.dynamixel.driver import DynamixelDriver

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

MENAGERIE_ROOT: Path = Path(__file__).parent / "third_party" / "mujoco_menagerie"


@dataclass
class Args:
    port: str = "/dev/ttyUSB0"
    """The port that GELLO is connected to."""

    start_joints: Tuple[float, ...] = (0, 0, 0, 0, 0, 0)
    """The joint angles that the GELLO is placed in at (in radians)."""

    joint_signs: Tuple[float, ...] = (1, 1, -1, 1, 1, 1)
    """The joint angles that the GELLO is placed in at (in radians)."""

    gripper: bool = True
    """Whether or not the gripper is attached."""

    def __post_init__(self):
        assert len(self.joint_signs) == len(self.start_joints)
        for idx, j in enumerate(self.joint_signs):
            assert (
                j == -1 or j == 1
            ), f"Joint idx: {idx} should be -1 or 1, but got {j}."

    @property
    def num_robot_joints(self) -> int:
        return len(self.start_joints)

    @property
    def num_joints(self) -> int:
        extra_joints = 1 if self.gripper else 0
        return self.num_robot_joints + extra_joints


def get_config(args: Args) -> None:
    joint_ids = list(range(1, args.num_joints + 1))
    driver = DynamixelDriver(joint_ids, port=args.port, baudrate=57600)

    # assume that the joint state shouold be args.start_joints
    # find the offset, which is a multiple of np.pi/2 that minimizes the error between the current joint state and args.start_joints
    # this is done by brute force, we seach in a range of +/- 8pi

    def get_error(offset: float, index: int, joint_state: np.ndarray) -> float:
        joint_sign_i = args.joint_signs[index]
        joint_i = joint_sign_i * (joint_state[index] - offset)
        start_i = args.start_joints[index]
        return np.abs(joint_i - start_i)

    for _ in range(10):
        driver.get_joints()  # warmup

    for _ in range(1):
        best_offsets = []
        curr_joints = driver.get_joints()
        for i in range(args.num_robot_joints):
            best_offset = 0
            best_error = 1e6
            for offset in np.linspace(
                -8 * np.pi, 8 * np.pi, 8 * 4 + 1
            ):  # intervals of pi/2
                error = get_error(offset, i, curr_joints)
                if error < best_error:
                    best_error = error
                    best_offset = offset
            best_offsets.append(best_offset)
        print()
        print("best offsets               : ", [f"{x:.3f}" for x in best_offsets])
        print(
            "best offsets function of pi: ["
            + ", ".join([f"{int(np.round(x/(np.pi/2)))}*np.pi/2" for x in best_offsets])
            + " ]",
        )
        if args.gripper:
            print(
                "gripper open (degrees)       ",
                np.rad2deg(driver.get_joints()[-1]) - 0.2,
            )
            print(
                "gripper close (degrees)      ",
                np.rad2deg(driver.get_joints()[-1]) - 42,
            )


def main(args: Args) -> None:
    get_config(args)


if __name__ == "__main__":
    main(tyro.cli(Args))

```

## `visualize_example.py`
```python
import time
from pathlib import Path

import mujoco
import mujoco.viewer


def main():
    _PROJECT_ROOT: Path = Path(__file__).parent.parent
    _MENAGERIE_ROOT: Path = _PROJECT_ROOT / "third_party" / "mujoco_menagerie"
    xml = _MENAGERIE_ROOT / "franka_emika_panda" / "panda.xml"

    # xml = _MENAGERIE_ROOT / "universal_robots_ur5e" / "ur5e.xml"

    m = mujoco.MjModel.from_xml_path(xml.as_posix())
    d = mujoco.MjData(m)

    with mujoco.viewer.launch_passive(m, d) as viewer:
        # Close the viewer automatically after 30 wall-seconds.
        while viewer.is_running():
            step_start = time.time()

            # mj_step can be replaced with code that also evaluates
            # a policy and applies a control signal before stepping the physics.
            mujoco.mj_step(m, d)

            # Example modification of a viewer option: toggle contact points every two seconds.
            with viewer.lock():
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(d.time % 2)

            # Pick up changes to the physics state, apply perturbations, update options from GUI.
            viewer.sync()

            # Rudimentary time keeping, will drift relative to wall clock.
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


if __name__ == "__main__":
    main()

```
