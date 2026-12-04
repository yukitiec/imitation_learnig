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
  0.0 \
  0.0 \
  0.0 \
  4.712\
  -4.712 \
  -1.571 \
  --joint-signs 1 1 -1 1 1 1 \
  --gripper
#If not use gripper,
python scripts/gello_get_offset.py \
  --port /dev/ttyUSB0 \
  --start-joints \
  0.0 \
  0.0 \
  0.0 \
  4.712\
  -4.712 \
  -1.571 \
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

# Arm (Start teleoperation)
ros2 service call /gello/arm \
  std_srvs/srv/SetBool \
  "{data: true}"
 
# Disarm (stop)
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