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

## MANUAL TARGET REACHING AND CALIBRATION
#### QUick run
```bash
# launch multi-panel docker image
cd ~/imitation_ws && ./start_imitation_tmux.sh

# source
cd /workspace && source /opt/ros/humble/setup.bash && source install/setup.bash
# build 
colcon build \
  --packages-select ur_pkg mpc_pkg cam_pkg \
  --symlink-install
# source
source install/setup.bash
```

## 1. Terminal 1: UR driver
- update `ur_pkg/config/ur_driver.yaml` and `mpc_pkg/config/ibvs.yaml`
```yaml
ur_driver_node:
  ros__parameters:
	# Remove dependency on the learning controller
    synchronize_with_filter: false
	
	move_to_initial_on_start: false # true for learning-based control.

    # for ibvs_control_node. manual target reaching.
    warmup_allowed: true
```
```bash
ros2 run ur_pkg ur_driver_node --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml
```

## 2. Terminal 2: cameras, tracking, IBVS, display

```bash
# overwrite existing calibration results
ros2 launch mpc_pkg manual_target_reach.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  config_path:=/workspace/src/mpc_pkg/config/ibvs.yaml \
  overwrite_calibration:=true \
  tracking_loss_grace_sec:=1.0

# adopt existing calibration results
ros2 launch mpc_pkg manual_target_reach.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  config_path:=/workspace/src/mpc_pkg/config/ibvs.yaml \
  overwrite_calibration:=false \
  tracking_loss_grace_sec:=1.0
```

Ensure the launch file does not start a second UR driver.

## 3. Terminal 3: preflight and telemetry

```bash
ros2 node list
ros2 topic info /robot_qdot_cmd -v
ros2 topic echo /ur_driver/motion_mode --once
ros2 topic echo /ur_driver/enabled --once
ros2 topic echo /q_robot --once
ros2 topic hz /camera/synchronized_images
ros2 topic echo /ibvs/tracking_json --once
ros2 service list | grep -E '/ibvs/|/ur_driver/'
```

Expect `DISABLED`, `false`, valid joint state and both cameras tracking. Verify actual UR teach pendant is in the correct remote-control state and no competing program is active.

## 4. Terminal 3: supervised warm-up

```bash
ros2 service call /ur_driver/start_ibvs_warmup std_srvs/srv/Trigger '{}'
ros2 topic echo /ur_driver/status
ros2 topic echo /ur_driver/motion_mode
```

Wait for `IBVS_WARMUP_COMPLETE_DISABLED` and `DISABLED`. Warm-up initial/return moves are outside the 20-second exploration interval. Do not enable IBVS while warm-up is active.

Abort if needed:

```bash
ros2 service call /ur_driver/abort_ibvs_warmup std_srvs/srv/Trigger '{}'
```

After a latched stop, first resolve the cause and confirm physical stop; only then:

```bash
ros2 service call /ur_driver/reset_software_stop std_srvs/srv/Trigger '{}'
```

## 5. Save calibration
- If update the calibration result, remove the existing file, `/workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml`

```bash
ros2 topic echo /ibvs/control_status --once
ros2 service call /ibvs/save_jacobian std_srvs/srv/Trigger '{}'
cat /workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml
```

A successful save requires sufficient samples and excitation. Check residuals too. If the warm-up did not produce an adequate Jacobian, do not proceed.

## 6. Select targets in GUI

Press `s`, select target ROI in camera 1, Enter, select corresponding ROI in camera 2, Enter. Verify:

```bash
ros2 topic echo /ibvs/manual_target --once
```

## 7. Standalone IBVS activation

```bash
ros2 service call /ibvs/set_pre_enable std_srvs/srv/SetBool '{data: true}'
ros2 topic echo /robot_qdot_cmd --once
ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool '{data: true}'
ros2 topic echo /ur_driver/enabled --once
ros2 topic echo /ur_driver/motion_mode --once
ros2 service call /ibvs/set_active std_srvs/srv/SetBool '{data: true}'
ros2 topic echo /ibvs/control_status --once

# reset the software stop
ros2 service call \
  /ur_driver/reset_software_stop \
  std_srvs/srv/Trigger \
  '{}'
```

Verify six zeros before driver enable; expect `true` and `VELOCITY` before activating IBVS. Never use `/ibvs/set_active` as a driver-arm command.

## 8. Stop and shutdown

```bash
ros2 service call /ibvs/set_active std_srvs/srv/SetBool '{data: false}'
ros2 topic echo /ur_driver/motion_mode --once
ros2 topic echo /q_robot --once
```

Expect `DISABLED` and near-zero joint velocities. The IBVS node's zero-command tail is not a substitute for disabling the driver. On loss of fresh commands the driver latches a software stop and exits velocity mode.

## 9. plot result
```bash
# Positional CSV path
python3 src/mpc_pkg/scripts/plot_ibvs_target_reach.py outputs/ibvs_runtime/target_reach_diagnostics.csv

# Named flag CSV path
python3 plot_ibvs_log.py --csv /path/to/ibvs_log.csv --out-dir ./plots

# Optional flags: trim initial NaN rows, filter to active==True, or show interactively
python3 plot_ibvs_log.py --csv /path/to/ibvs_log.csv --trim-leading-nan --format pdf
python3 plot_ibvs_log.py /path/to/ibvs_log.csv --active-only --show
```



## Holistic launch: motion-disabled preflight : BALL HITTING

Terminal 1:
- Make sure that this is `true` in `ur_pkg/config/ur_driver.yaml` and `mpc_pkg/config/ibvs.yaml`
	- `move_to_initial_on_start: false # true for learning-based control.`
	- set initial configuration properly
```yaml
ur_driver_node:
  ros__parameters:
    robot_ip: "192.168.58.1"
    rtde_frequency_hz: 500.0

    # Decouple from learning controller
    synchronize_with_filter: false
    require_fresh_command_before_enable: true
    start_enabled: false
    warmup_allowed: false

    # Startup positioning (ur_driver_node owns moveJ exclusively)
    move_to_initial_on_start: true
    # Hitting pose (adjust if using a different calibrated pose)
    init_joints: [-0.523, -0.1571, -0.99, 4.381, -4.19, -1.815]
    initial_move_speed: 0.5
    initial_move_acceleration: 0.5
    initial_move_tolerance: 0.02

    command_timeout_sec: 0.25
    speedj_acceleration: 4.71
    maximum_joint_velocity: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
```

```bash
ros2 run ur_pkg ur_driver_node \
  --ros-args \
  --params-file /workspace/src/ur_pkg/config/ur_driver.yaml
```

Terminal 2 : Tracking, Adaptive Prediction & Hitting Controller
- Do not run manual_target_reach.launch.py simultaneously. 
- Launch with adaptive_target_enabled:=false so automatic targets stay off until preflight passes::
```bash
ros2 launch mpc_pkg hit_ibvs.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  config_path:=/workspace/src/mpc_pkg/config/ibvs.yaml \
  adaptive_target_enabled:=false
```

Terminal 3: Non-Motion Preflight Verification
```bash
# 1. Verify expected nodes and services are up
ros2 node list
ros2 service list | grep -E '/ibvs_hit/|/ibvs/adaptive|/ur_driver/'

# 2. Confirm UR driver finished initial moveJ and is safely disabled
ros2 topic echo /ur_driver/motion_mode --once      # Expected: data: 'DISABLED'
ros2 topic echo /ur_driver/enabled --once          # Expected: data: false
ros2 topic echo /q_robot --once                    # Expected: 6 finite joint positions

# 3. Confirm tracking and prediction pipelines are alive
ros2 topic echo /ibvs/tracking_json --once         # Expected: racket found=true on required camera(s)
ros2 topic echo /ibvs/adaptive_prediction --once   # Expected: enabled: false

# 4. Confirm calibration loaded and hit controller is ready for pre-enable
ros2 topic echo /ibvs_hit/control_status --once
# Expected: phase="IDLE", loaded_calibration=true, jacobian_ready=true, pre_enable_failure=null

# 5. Confirm exactly one publisher on /robot_qdot_cmd (ibvs_hit_control_node)
ros2 topic info /robot_qdot_cmd -v
```

Terminal 4 : Arm & Run Hitting Control 
```bash
# 1. Enable adaptive target publication
ros2 service call /ibvs/adaptive_target_enabled std_srvs/srv/SetBool '{data: true}'

# 2. Enter PRE_ENABLE (starts zero-velocity heartbeat on /robot_qdot_cmd)
ros2 service call /ibvs_hit/set_pre_enable std_srvs/srv/SetBool '{data: true}'

# 3. Enable UR driver speedJ mode
ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool '{data: true}'

# 4. Arm hitting IBVS (waits in ARMED for confirmed ball flight, up to hit_arm_timeout_sec)
ros2 service call /ibvs_hit/set_active std_srvs/srv/SetBool '{data: true}'

# Optional: monitor live velocity command rate
ros2 topic hz /robot_qdot_cmd

```

- Between Throws / Recovery After a Software Stop
- If a throw finishes (TARGET_REACHED / TARGET_HOLD_EXPIRED) or a software stop latches:
```bash
# 1. Only if UR driver latched a software stop (driver must be DISABLED and stationary):
ros2 service call /ur_driver/reset_software_stop std_srvs/srv/Trigger '{}'

# 2. Optional: return arm to init_joints before the next throw (driver must be DISABLED):
ros2 service call /ur_driver/move_to_initial std_srvs/srv/Trigger '{}'
# Wait for /ur_driver/motion_mode to return to 'DISABLED', then repeat Steps 2-4 above.
```

Terminal 5: Safe Experiment Shutdown
```bash
# 1. Deactivate hitting controller
ros2 service call /ibvs_hit/set_active std_srvs/srv/SetBool '{data: false}'

# 2. Disable UR driver velocity streaming
ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool '{data: false}'

# 3. Disable adaptive target publication
ros2 service call /ibvs/adaptive_target_enabled std_srvs/srv/SetBool '{data: false}'

# 4. Confirm everything returned to safe disabled/idle state
ros2 topic echo /ur_driver/motion_mode --once      # Expected: data: 'DISABLED'
ros2 topic echo /ur_driver/enabled --once          # Expected: data: false
ros2 topic echo /ibvs_hit/control_status --once    # Expected: phase="IDLE"
```

## Result inspection

```bash
ls -lah /workspace/outputs/ibvs_runtime
head -n 5 /workspace/outputs/ibvs_runtime/tracking.csv
head -n 5 /workspace/outputs/ibvs_runtime/adaptive_prediction.csv
```

Trajectory overlay/CSV integration was not completed in the Step 4 prototype. Do not interpret an existing dashboard video as proof that trajectory overlays are present.


## plot result
```bash
# Default: reads /workspace/outputs/ibvs_runtime and writes to /workspace/outputs/ibvs_runtime/evaluation_plots
python3 src/mpc_pkg/scripts/evaluate_ibvs_hit.py

# Custom time window or full recording, PDF vector export
python3 evaluate_ibvs_hit.py /workspace/outputs/ibvs_runtime --t-start 46.8 --t-end 48.2 --format pdf
python3 evaluate_ibvs_hit.py /workspace/outputs/ibvs_runtime --full-range
```