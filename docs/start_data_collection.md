# Quick summary of how to start data collection

## GELLO calibration
```bash
# Launch the docker image.
cd ~/batting_ws && ./run_gello.sh

# Inside docker image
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
```

## Start data collection with GELLO

1. Change both episode paths before each demonstration in `cam_pkg/config/data_collection.yaml`
```yaml
episode_name: "episode_000001"
dashboard_video: "/gello/datasets/episode_000001/dashboard.mp4"
```
2. start gello control.
```bash
cd ~/batting_ws && ./start_gello_tmux.sh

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
```
3. End an episode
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

### Dataset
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

## ROS build
```bash
# if rebuild is necessary
cd /gello/ros2_ws && source /opt/ros/humble/setup.bash
colcon build --symlink-install --event-handlers console_direct+ 
source install/setup.bash
```

## Rebuild Docker Image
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
```