# IBVS Step 4 verification commands

## Install (host, then Docker)

```bash
cd ~/imitation_ws && ./start_imitation_tmux.sh
# In the Docker shell:
cd /workspace
source /opt/ros/humble/setup.bash && source install/setup.bash
colcon build --packages-select ur_pkg mpc_pkg cam_pkg --symlink-install --event-handlers console_direct+
source install/setup.bash
```

## Step 4.1 and 4.2: tracking/prediction only, no robot movement

Terminal 1: no UR driver is necessary for image-only testing. Keep the robot disabled.

Terminal 2:
```bash
ros2 launch mpc_pkg tracking.launch.py camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml config_path:=/workspace/src/mpc_pkg/config/ibvs.yaml
```

Terminal 3:
```bash
ros2 node list
ros2 topic hz /camera/synchronized_images
ros2 topic hz /ibvs/tracking_json
ros2 topic echo /ibvs/tracking_json --once
ros2 topic echo /ibvs/adaptive_prediction --once
ros2 service list | grep adaptive_target
ros2 topic info /robot_qdot_cmd -v
cat /workspace/src/mpc_pkg/config/search_roi.csv
ls -lah /workspace/outputs/ibvs_runtime
```

The `tracking.launch.py` supplied in the Step 4 prototype includes the adaptive target node; your older installed version may not. If `/ibvs/adaptive_prediction` is missing, check `ros2 pkg executables mpc_pkg | grep adaptive_target_node` and `tracking.launch.py` before proceeding.

The adaptive node publishes predictions for observation even when target publishing is disabled. Do not enable `/ibvs/adaptive_target_enabled` until targets have been independently checked in both cameras.

### Plot results
```bash
cd /workspace && python3 src/mpc_pkg/scripts/plot_ibvs_tracking.py \
  --csv outputs/ibvs_runtime/tracking.csv \
  --output outputs/ibvs_runtime/plots
```

## Holistic launch: motion-disabled preflight

Terminal 1:
- Make sure that this is `true` in `ur_pkg/config/ur_driver.yaml` and `mpc_pkg/config/ibvs.yaml`
	- `move_to_initial_on_start: false # true for learning-based control.`
	- set initial configuration properly
```yaml
ur_driver_node:
  ros__parameters:
	# Remove dependency on the learning controller
	synchronize_with_filter: false

	move_to_initial_on_start: true # true for learning-based control.

	# for ibvs_control_node. manual target reaching.
	warmup_allowed: true
	start_enabled: false
	
	init_joints:
      - 0.0
      - 0.0
      - 0.0
      - 4.712
      - -4.722
      - -1.571
```

```bash
ros2 run ur_pkg ur_driver_node --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml
```

Terminal 2 (do not simultaneously launch manual_target_reach.launch.py):
```bash
ros2 launch mpc_pkg hit_ibvs.launch.py camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml config_path:=/workspace/src/mpc_pkg/config/ibvs.yaml
```

Terminal 3:
```bash
ros2 node list
ros2 service list | grep -E '/ibvs_hit/|/ibvs/adaptive|/ur_driver/'
ros2 topic echo /ur_driver/motion_mode --once
ros2 topic echo /ur_driver/enabled --once
ros2 topic echo /q_robot --once
ros2 topic echo /ibvs/tracking_json --once
ros2 topic echo /ibvs/adaptive_prediction --once
ros2 topic info /robot_qdot_cmd -v
```

Expect DISABLED, enabled=false, a single command publisher, and a loaded Jacobian. This is a **non-motion** verification only. Do not enable automatic targets or activate speedJ until target reachability, timing, and collision safeguards are validated separately.

Terminal 4: 
```bash
#Enable adaptive target publication
ros2 service call \
  /ibvs/adaptive_target_enabled \
  std_srvs/srv/SetBool \
  '{data: true}'

# enable pre_enable
ros2 service call \
  /ibvs_hit/set_pre_enable \
  std_srvs/srv/SetBool \
  '{data: true}'

# enable UR driver
ros2 service call \
  /ur_driver/set_enabled \
  std_srvs/srv/SetBool \
  '{data: true}'

# Activate IBVS hitting control
ros2 service call \
  /ibvs_hit/set_active \
  std_srvs/srv/SetBool \
  '{data: true}'

# monitor command hz
ros2 topic hz /robot_qdot_cmd
```
If the software stop occurs
- reset
- Then repeat the PRE_ENABLE and driver-enable checks before requesting ACTIVE again.
```bash
ros2 service call \
  /ur_driver/reset_software_stop \
  std_srvs/srv/Trigger \
  '{}'
```

Terminal 5: Stop the experiment
```bash
# Deactivate hitting control
ros2 service call \
  /ibvs_hit/set_active \
  std_srvs/srv/SetBool \
  '{data: false}'

# Disable UR driver
ros2 service call \
  /ur_driver/set_enabled \
  std_srvs/srv/SetBool \
  '{data: false}'

# Disable adaptive targets
ros2 service call \
  /ibvs/adaptive_target_enabled \
  std_srvs/srv/SetBool \
  '{data: false}'

# confirm stopping
ros2 topic echo /ur_driver/motion_mode --once
# expected : data: false
```

## Result inspection

```bash
ls -lah /workspace/outputs/ibvs_runtime
head -n 5 /workspace/outputs/ibvs_runtime/tracking.csv
ros2 topic echo /ibvs/adaptive_prediction --once
```

Trajectory overlay/CSV integration was not completed in the Step 4 prototype. Do not interpret an existing dashboard video as proof that trajectory overlays are present.


## plot result
```bash
# Positional CSV path
python3 src/mpc_pkg/scripts/plot_ibvs_target_reach.py outputs/ibvs_runtime/target_reach_diagnostics.csv
```