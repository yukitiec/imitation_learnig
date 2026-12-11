# Diffusion Policy real-robot deployment

Build once in runtime:
```bash
colcon build --symlink-install --packages-select ur_pkg cam_pkg act_pkg touch_pkg diffusion_pkg --event-handlers console_direct+
source /workspace/install/setup.bash
```

Preflight:
```bash
ros2 topic hz /q_robot
ros2 topic hz /camera/synchronized_images
ros2 topic hz /ur_ft   # force variants only
```

Physically-disabled inference, select exactly one:
```bash
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_baseline.yaml
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_force.yaml
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_force_dreaming.yaml
```

Monitor:
```bash
ros2 topic hz /learned_qdot_raw
ros2 topic echo /learning_controller/status
ros2 topic echo /learning_uncertainty
ros2 topic info /robot_qdot_cmd --verbose
```

Robot-enabled: set `physically_disabled: false`, then start:
```bash
# Terminal 1
ros2 run ur_pkg ur_driver_node --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml
# Terminal 2: one diffusion configuration
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_force_dreaming.yaml
# Terminal 3: unchanged model-independent filter
act_runner filter --ros-args --params-file /workspace/src/act_pkg/config/deploy_act.yaml
# Terminal 4
ros2 launch cam_pkg data_collection.launch.py config:=/workspace/src/cam_pkg/config/data_collection.yaml
```

Reset policy queues, and force calibration for force modes:
```bash
ros2 service call /diffusion_policy/reset std_srvs/srv/Trigger "{}"
```

Arm only after status is healthy and raw actions are finite:
```bash
ros2 service call /learning_controller/reset_stop std_srvs/srv/Trigger "{}"
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: true}"
```
Disarm:
```bash
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: false}"
```

Start physically disabled. DP may regenerate a chunk only every n_action_steps,
but regeneration latency can be hundreds of milliseconds. Measure status
`latency_ms`; use DDIM 4 or 8 inference steps if 16 steps exceeds the watchdog.
Never run two inference producers simultaneously.
