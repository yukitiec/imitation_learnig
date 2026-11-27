# Batting Robot based on Imitation Learning
- [Action Chunking with Transformer](https://huggingface.co/docs/lerobot/en/act)
- [Touch Dreaming](https://humanoid-touch-dream.github.io/)

# Environment
- Linux
```bash
Description:	Ubuntu 22.04.5 LTS
Release:	22.04
Codename:	jammy
```

# Data Collection
- **[GELLO](https://github.com/wuphilipp/gello_software)**
-  

## Quick setup

### 1. GELLO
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
# run once to give execution authority
chmod +x run_gello.sh
./run_gello.sh
# If error is yielded here, go to section of problem shootings.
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
