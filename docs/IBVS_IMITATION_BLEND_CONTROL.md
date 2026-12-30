# Summarize of the framework for combined IBVS (ibvs_qdot_raw: ibvs_blend_aontrol_node.py) and Imitation Learning (learned_qdot_raw) from `act_pkg`, `touch_pkg`, `diffusion_pkg` or `flow_pkg`

- Blending is based on **motion similarity of End-Effector** and **Arrival-Time** weighting
    - Overall, **IBVS** should be prioritized when valid target is available.
    - **If valid target exists**, prioritizing **ibvs** is important, but **hit_target_margin should be reduced (2.0→0.25 sec)**
    - **If valid target does not exist**, IBVS does not output **/ibvs_qdot_raw** (may not necesary if ibvs_blend_control_node.py subscribes `/learned_qdot_raw`), but **joint velocity** (driven by imitation learning) and **pixel racket motion** pairs should be used to **update jacobian matrix**.
		- In this case, `ibvs_blend_control_node.py` serves as filter node to suppress dangerous motion and low-pass filter (refer to `act_pkg/act_pkg/filter_node.py`).
    - **If valid target is not available and /learned_qdot_raw is available**, `ibvs_blend_control_node.py` serves as filter node to suppress dangerous motion and low-pass filter (refer to `act_pkg/act_pkg/filter_node.py`).
	- **If no motion is subscribed**, publishing zero velocity unless emergency or deactivation is turned on.

## Overall Diagram
```text
/camera/synchronized_images (single cam_publish_node)
                      /                    |                         \
                     v                     v                          v
         [ibvs_tracking_node]    [IL Inference Node]         [display_blend_node]
         /ibvs/tracking_json    (ACT/Touch/DP/CFM)           - blend_diagnostics.csv
                 |               /learned_qdot_raw           - joint/ee/wrench/qdot CSVs
                 v                       |                   - blend_dashboard.mp4
        [adaptive_target_node]           |
      /ibvs/adaptive_prediction          |
                 |                       |
                 v                       v
      +---------------------------------------------------+
      |            ibvs_blend_control_node (100 Hz)       |
      |                                                   |
      |  1. Valid IBVS Target Exists (ACTIVE):            |
      |     - Compute qdot_ibvs (publish /ibvs_qdot_raw)  |
      |     - Weight by Arrival-Time + EE Motion Sim.     |
      |     - Priority on IBVS; hold margin = 0.25 s      |
      |                                                   |
      |  2. No Valid Target + Fresh IL (ARMED / IL_ONLY): |
      |     - Do NOT publish /ibvs_qdot_raw               |
      |     - Update OnlineJacobianEstimator from         |
      |       (IL-driven dq, stereo racket pixel ds)      |
      |     - Route /learned_qdot_raw directly to filter  |
      |                                                   |
      |  3. No Valid Target + No Fresh IL (HOLD_ZERO):    |
      |     - Command zero velocity (no stop latch unless |
      |       emergency fault or explicit deactivation)   |
      |                                                   |
      |  4. Unified Safety Filter (from filter_node.py):  |
      |     - Finite check -> 1st-order LPF -> v/a clamp  |
      +---------------------------------------------------+
                                 |
                                 v  /robot_qdot_cmd (100 Hz)
                          [ ur_driver_node ]
```

## to implement
- **ibvs_blend_control_node.py**
- **ibvs_blend.yaml**
    - succeed to basic settings of ibvs.yaml.
- **display_blend_node.py**: data logging and display savings
    - distinguish from cam_pkg one, `camera_pipeline.launch.py`
    - succeed to **dislay_hit_node.py**

## Runtime command
- Launch Docker Images
```bash
cd ~/imitation_ws && ./start_imitation_tmux.sh
```
- Inside Docker Image.
```bash
# Terminal 1: UR5e Driver (set move_to_initial_on_start: true and synchronize_with_filter: false)
ros2 run ur_pkg ur_driver_node \
  --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml

# Terminal 2: Camera + Tracking + Adaptive Prediction + IBVS/IL Blend Controller + Blend Logger/Dashboard
# (Do NOT launch cam_pkg/camera_pipeline.launch.py or act_runner filter separately.)
ros2 launch mpc_pkg blend_ibvs.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  config_path:=/workspace/src/mpc_pkg/config/ibvs_blend.yaml \
  adaptive_target_enabled:=false

# Terminal 3: Imitation Learning Inference Node (choose any one policy family)
# ACT-Baseline
act_runner infer --ros-args --params-file /workspace/src/act_pkg/config/deploy_act.yaml
# ACT-Wrench-Conditioned
touch_runner infer --ros-args --params-file /workspace/src/touch_pkg/config/deploy_force_act.yaml
# ACT-Wrench-Dream
touch_runner infer --ros-args --params-file /workspace/src/touch_pkg/config/deploy_force_dreaming.yaml
# Baseline DP
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_baseline.yaml
# Wrench-conditioned DP
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_force.yaml
# Wrench-Dream DP
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_force_dreaming.yaml
# Baseline Flow Matching (CFM)
ros2 run flow_pkg flow_infer --ros-args --params-file /workspace/src/flow_pkg/config/deploy_baseline.yaml
# Force-conditioned CFM
ros2 run flow_pkg flow_infer --ros-args --params-file /workspace/src/flow_pkg/config/deploy_force.yaml
# Force Dreaming CFM
ros2 run flow_pkg flow_infer --ros-args --params-file /workspace/src/flow_pkg/config/deploy_force_dreaming.yaml

# Terminal 4: Arm & Run Hybrid IBVS + IL Control
# ros2 service call /ur_driver/reset_software_stop std_srvs/srv/Trigger "{}"
# 1. Enable adaptive target publication (keep false to run IL-only + online Jacobian refinement)
ros2 service call /ibvs/adaptive_target_enabled std_srvs/srv/SetBool '{data: true}'
# 2. Enter PRE_ENABLE (publishes 100 Hz zero-velocity heartbeat on /robot_qdot_cmd)
ros2 service call /ibvs_blend/set_pre_enable std_srvs/srv/SetBool '{data: true}'
# 3. Enable UR5e speedJ streaming
ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool '{data: true}'
# 4. Arm hybrid controller (IL filtered + Jacobian online updates in ARMED; IBVS-prioritized blend in ACTIVE)
ros2 service call /ibvs_blend/set_active std_srvs/srv/SetBool '{data: true}'

# Optional: Save the online-refined Jacobian after an IL run
ros2 service call /ibvs_blend/save_jacobian std_srvs/srv/Trigger '{}'

# Safe Shutdown
ros2 service call /ibvs_blend/set_active std_srvs/srv/SetBool '{data: false}'
ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool '{data: false}'
ros2 service call /ibvs/adaptive_target_enabled std_srvs/srv/SetBool '{data: false}'

# Terminal 5: Live Monitoring
ros2 topic echo /ibvs_blend/control_status
ros2 topic echo /learning_controller/filter_status
ros2 topic hz /robot_qdot_cmd
```

### Result inspection

```bash
ls -lah /workspace/outputs/ibvs_runtime
head -n 5 /workspace/outputs/ibvs_runtime/tracking.csv
head -n 5 /workspace/outputs/ibvs_runtime/adaptive_prediction.csv
```

Trajectory overlay/CSV integration was not completed in the Step 4 prototype. Do not interpret an existing dashboard video as proof that trajectory overlays are present.


### plot result
```bash
# Default: reads /workspace/outputs/ibvs_runtime and writes to /workspace/outputs/ibvs_runtime/evaluation_plots
python3 src/mpc_pkg/scripts/evaluate_ibvs_hit.py

# Custom time window or full recording, PDF vector export
python3 evaluate_ibvs_hit.py /workspace/outputs/ibvs_runtime --t-start 46.8 --t-end 48.2 --format pdf
python3 evaluate_ibvs_hit.py /workspace/outputs/ibvs_runtime --full-range
```

## Build & Source ROS workspace
```bash
set +u && source /opt/ros/humble/setup.bash && set -u
cd /workspace && colcon build \
  --symlink-install \
  --packages-select \
    ur_pkg \
    cam_pkg \
    act_pkg \
	touch_pkg \
	diffusion_pkg \
	flow_pkg \
	mpc_pkg \
  --event-handlers console_direct+

# Source workspace
cd /workspace && set +u && source /opt/ros/humble/setup.bash && source /workspace/install/setup.bash && set -u
```