# Build

```bash
cd /workspace
set +u
source /opt/ros/humble/setup.bash
set -u
colcon build --symlink-install --packages-select cam_pkg act_pkg touch_pkg diffusion_pkg --event-handlers console_direct+
source /workspace/install/setup.bash
```

# Test camera alone

```bash
ros2 run cam_pkg cam_publish_node --ros-args --params-file /workspace/src/cam_pkg/config/cam_publish_runtime.yaml
ros2 topic info /camera/synchronized_images --verbose
ros2 topic hz /camera/synchronized_images --window 600
```

Expect the node's five-second diagnostic to report independent left, right, and
paired rates. If left/right are low, inspect `ximea.cpp` and USB/camera settings.
If left/right are near 60 Hz but pairs are low, inspect sync drops and timestamps.

# Acceptance before inference

- average paired rate >= 55 Hz for a requested 60 Hz mode
- no repeated 0.8 s stalls
- P99 interval preferably below 30-40 ms
- observation subscriber uses best-effort sensor QoS
