# Batting Robot based on Imitation Learning
- [Action Chunking with Transformer](https://huggingface.co/docs/lerobot/en/act)
- [Touch Dreaming](https://humanoid-touch-dream.github.io/)

# Environment
- Linux
```text
Description	:	Ubuntu 22.04.5 LTS
Release		:	22.04
Codename	:	jammy
ROS2		: 	humble
```

# Data Collection
- **[GELLO](https://github.com/wuphilipp/gello_software)**
-  

## Quick setup

### Quick run
**Check `docs/start_data_collection.md`**

### 1. GELLO
#### Environemtal Setup
```bash
cd batting_ws

# Clone the GELLO software repository
git clone https://github.com/wuphilipp/gello_software.git
# Replace Dockerfile with Dockerfile in batting_ws for ROS2 usage
# Test environment : Ubuntu22.04, ROS2 humble.

# Install uv (Python package and environment manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Perform the initial setup (required only once)
# - create a virtual environment
# - install dependencies
# - build the Docker image
chmod +x setup_gello_venv.sh
./setup_gello_venv.sh

# Launch GELLO (starts the Docker container automatically)
# Change the path to the port in gello_software/scripts/launch.py:
#serial_by_id = (
#    "/dev/serial/by-id/"
#    ## TO REWRITE ACCORDING TO YOU SETTINGS
#    ## RUN THIS COMMAND :
#    ## ls /dev/serial/by-id
#    #######################################
#    "usb-FTDI_USB__-__Serial_Converter_FTB8HNLG-if00-port0"
#)
# run once to give execution authority
# Allow Docker to acess X11
xhost +SI:localuser:root
chmod +x run_gello.sh
cd ~/batting_ws && ./run_gello.sh
# If error is yielded here, go to section of problem shootings.

# Rebuild Docker
cd ~/batting_ws/gello_software && docker build . -t gello:latest
```

- **Note: A warning such as**
```bash
groups: cannot find name for group ID 110
```
may appear when launching the Docker container. 
This warning is generally harmless and can be ignored unless device-access permission issues occur.
- you can ignore this error unless
	- permission errors accessing USB devices
	- permission errors accessing /dev/serial/by-id
	- permission errors accessing GPUs
	- failures communicating with Dynamixel motors
- Check GPU list from container
```bash
nvidia-smi
```
- Check serialdevice access (Dynamixel or etc.)
```bash
ls /dev/serial/by-id
```

#### ROS2-based software setup
- Procedure	
	1. GELLO calibration and setup for Dynamixel.
	2. GELLO and UR5e configuration setup
	3. Link GELLO motion with UR5e.
	4. Data Collection.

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

## Data Collection

### Nodes
1. **Dashboard** Node
	- Data logging for trainig the deep learning model.
	- Display current robot status.
	- (future implementation: TBD) capture images.
	- Termination handling : Timer-based termination (10 seconds or designated time duration) 
	- subscribe
		- `\qdot_gello`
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
	- publish robot motion command `\qdot_gello`
3. **Robot Control** Node
	- subscribe robot motion command `\qdot_gello`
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



# Problem Shootings

## 1. `./run_gello.sh` 
- Error message	: NVIDIA runtime is not installed.
```bash
docker: Error response from daemon: unknown or invalid runtime name: nvidia
Run 'docker run --help' for more information
```

- **If you have NVIDIA GPU**:
	- Run the following command
```bash
# Configure NVIDIA Docker support (required only if
# "unknown or invalid runtime name: nvidia" occurs)
chmod +x setup_nvidia_container_toolkit.sh
./setup_nvidia_container_toolkit.sh
```

- **If you do not have NVIDIA GPU**:
- remove this line from `gello_software/scripts/launch.py`
```bash
"--runtime=nvidia",
```

# Appendix
## Tips for development using Docker
- **Update on host**:
	- Python code
	- C++ source code
	- URDF files
	- ROS packages
	- Config files
	- Launch files

- **Update Dockerfile + rebuild image**:
	- Ubuntu packages (apt install)
	- ROS packages (ros-humble-*)
	- Python packages (pip install)
	- CUDA libraries
	- System dependencies