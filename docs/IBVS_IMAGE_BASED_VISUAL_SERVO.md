# Image-based Visual Servo (IBVS)
- Image-based visual servo as local high-speed robot controller to enable the robot to hit the ball.
- Implementations are based on [this paper](https://ieeexplore.ieee.org/document/4650615)
- The holisitc schedule can be decomposed into five steps.
- Next, in Step 3, I will implement real-time tracking method.
	- ball : template matching
	- racket : aruco marker based detection
		- no 3d position is required for image-based tracking, so I intentionally use two markers for preventing loosing detection.
	- please fully implement the necessary files in python and yaml.
- Please keep in mind that I will use this image pixel-based tracking results for downstream online jacobian estimation, so precisely tracking racket CoM and ball is important.

## Quick Run
### Step 1 : Create template images
- For each source image in `~/imitation_ws/src/mpc_pkg/mpc_pkg/ibvs/template`:
1. The original image appears in an OpenCV window.
2. Drag a rectangle around the ball or racket.
3. Press Enter or Space to accept.
4. Press C to cancel and skip the image.
5. The script proceeds to the next image.
```bash
# Launch Docker image with X11 authority
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep \
  --gui

# Create template images.
python3 -m mpc_pkg.ibvs.create_ibvs_templates \
  --root /workspace/src/mpc_pkg/mpc_pkg/ibvs/template
```

### Step 2.1 : Offline video-based tracking
- Detection
- Detected⟺$max​_{i} mathrm{ZNCC}(I,T_{i}​) \geq \theta_{\mathrm{ZNCC}}$

- RUN
```bash
python3 -m mpc_pkg.test.test_tracking \
  --config /workspace/src/mpc_pkg/config/ibvs.yaml \
  --video-dir /workspace/src/mpc_pkg/video \
  --output /workspace/outputs/ibvs_tracking
```
- Generated Results
```text
outputs/ibvs_tracking/
├── 083_cam1/
│   ├── tracking_overlay.mp4
│   ├── tracking.csv
│   ├── x_vs_time.png
│   ├── y_vs_time.png
│   ├── width_vs_time.png
│   └── height_vs_time.png
├── 083_cam2/
├── 103_cam1/
├── 103_cam2/
└── summary.json
```

### Step2.1.2 : Determination of tracking method
- Template matching should be first-prioritized, which means adopting the first match whose score is greter than threshold instead of computing score against all the template images.
	- need to revise `mpc_pkg/mpc_pkg/ibvs/template_matching.py`
	- `ROI_BASED` suffers from local minimum, and detect the wrong object continuously.
- Template matching with several images is not stable especially for racket, whose shape and lighting conditions are dynamically changed.
	- **Ball** may be okay with template matching.
	- **Racket** is tracked by using [ARuCO marker](https://chev.me/arucogen/) which is attached to the backside and top of the racket.
		- For camera 1, it is better with top-side aruco marker, and for camera 2, better with backside aruco marker.
		- top-side aruco marker's size is 2cm-by-2cm, and backside aruco marker's size is 10cm-by-10cm, so to maintain the consistency, size-based selection would be better.

### Step 3 : Real-time tracking
- I need to improve tracking performance of Aruco markers, and top and side aruco markers are too small to detect, so I removed them. Thus, I have two aruco markers on back and front side, whose width and height are 11 cm.
- My software measures includes three things according to my survey.
	- 1. reduce the target aruco markers to two, ID=0 (back), and ID=1 (front).
	- 2. add optional cv2.createCLAHE() to enhance image constrast by setting `high_contrast : true` in `config/ibvs.yaml`
	- 3. increase adaptiveThreshWinSizeMax from 23 to 53, and reduce minMarkerPerimeterRate from 0.03 to 0.01.
```text
need to improve detection performance of aruco marker
→ side and top are too small to detect
→ do not track and just focus on front and back sides.

to improve detection performance
→ fast shutter speed and largest gain
→ exposure time = 6000 mus + img gain = 20
→ need to find the outer block
→ background should be white than green
→ add white margin

detection parameters
= adaptiveThreshWinSizeMax from 23 to 53
minMarkerPerimeterRate. If markers appear very small in the frame (far away), decrease minMarkerPerimeterRate(default 0.03) to 0.01 so the detector does not discard small contours.

Apply CLAHE for uneven lighting. If markers sit in harsh shadows or low-contrast environments, convert the frame to grayscale and apply Contrast Limited Adaptive Histogram Equalization (cv2.createCLAHE()) before calling detectMarkers().

todo
1. aruco marker
→ white background (todo tonight)

2. reduce exposure time to 8000 mus or 6000 mus, and set gain to

3. large markers close to the camera or images with uneven shadows, 
- increase adaptiveThreshWinSizeMax (e.g., from the default 23 up to 53 or higher) and adaptiveThreshWinSizeStep.: adaptiveThreshWinSizeMax from 23 to 53
- minMarkerPerimeterRate(default 0.03) to 0.01 

4. increase contrast : Apply CLAHE for uneven lighting. If markers sit in harsh shadows or low-contrast environments, convert the frame to grayscale and apply Contrast Limited Adaptive Histogram Equalization (cv2.createCLAHE()) before calling detectMarkers().
```
- configuration file : `mpc_pkg/config/ibvs.yaml` : need to update while keeping original settings and comments.
- runtime_core module : `mpc_pkg/mpc_pkg/ibvs/runtime_core.py` : maybe need to update
- for ball tracking : `mpc_pkg/mpc_pkg/ibvs/template_matching.py`
- for racket tracking : `mpc_pkg/mpc_pkg/ibvs/aruco_detection.py` : need to update
		- track the designated markers, if the id is vacant, the system skip detecting the aruco markers.
		- Therefore, you just need to add skip mechanism if aruco marker ID is not designated in yaml file. 
		- please leave original and meaningful comments, and maintain human-readable format
		- apply image equalization if `high_contrast : true`.
		- set aruco detection parameters properly.
- `mpc_pkg/tracking_node.py` : maybe need to update
	- track ball and racket simultaneously.
		- ball detection by template matching is about 100 Hz.
		- aruco marker-based racket detection.
		- two threads are necessary for cam 1 and cam 2.
- `mpc_pkg/display_node.py` : already implemented
	- dashboard is displayed if `show_img : true` in `/mpc_pkg/config/ibvs.yaml`.
	- real-time data is saved.
		- tracked ball and racket pose transition in pixel.
		- for cam 1 and cam 2.
	- dashboard is saved with overlaid tracked bounding box and center position as .mp4 file.
- `cam_pkg/src/cam_publish_node.cpp` : already implemented.
	- synchronized images are published.
- `mpc_pkg/launch/tracking.launch.py` : not need to update because all yaml file and launching nodes are already mature.
	- ros2 run three nodes.

- Build
```bash
cd /workspace && colcon build \
  --packages-select ur_pkg cam_pkg act_pkg touch_pkg flow_pkg diffusion_pkg mpc_pkg \
  --symlink-install

cd /workspace && colcon build \
  --packages-select  mpc_pkg ur_pkg cam_pkg \
  --symlink-install

source install/setup.bash
```
- Launch tracking module
```bash
ros2 launch mpc_pkg tracking.launch.py camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml
```
- Plot results
```bash
cd /workspace && python3 src/mpc_pkg/scripts/plot_ibvs_tracking.py \
  --csv outputs/ibvs_runtime/tracking.csv \
  --output outputs/ibvs_runtime/plots
```


#### Figures
Figure	Contents
- Horizontal position	Ball and racket X coordinates
- Vertical position	Ball and racket Y coordinates
- Detection status	Ball/racket detection success
- Ball detection score	ZNCC score over time
- Processing time	Per-camera processing latency
- Synchronization error	Camera synchronization error in milliseconds

#### Dashboard

- Ball	Green	Bounding box and center
- ArUco boundary	Light blue	Detected marker outline
- ArUco center	Cyan	Center dot and pixel coordinates
- Marker local X-axis	Red	Directional arrow
- Marker local Y-axis	Green	Directional arrow
- Estimated hitting center	Magenta	Cross marker and pixel coordinates

--- 

### Step 3 : Image-Based Visual Servo (IBVS)-based Control
- Please fully implement required files to achieve real-world target reaching task using image-based visual servo.
- Additionally, please check two attached papers and summarize the mathematical theory in markdown file for publication-ready style specific for my projects.:
	- A Goal Oriented Just-In-Time Visual Servoing for Ball Catching Robot Arm
	- Versatile Visual Servoing without Knowledge of True Jacobian
- Intuitively, I need `mpc_pkg/mpc_pkg/ibvs/ibvs_controller.py` for main controller to reduce pixel error, `mpc_pkg/mpc_pkg/ibvs/online_jacobian_estimator.py` for jacobian estimatin, `mpc_pkg/mpc_pkg/ibvs_control_node.py`, `mpc_pkg/mpc_pkg/display_target_reach_node.py` for interactive manual target reaching test, updated `mpc_pkg/config/ibvs.yaml`, and `mpc_pkg/launch/manual_target_reach.launch.py` for joint launcher.
- Please leave original and meaningful comments.
- Please maintain human-readable format. 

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
c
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

## Important limitations

- A single ROS executor serializes RTDE control operations within this process, but cannot stop independent PolyScope/URCap/other RTDE clients from controlling the same robot.
- The code does not implement an independent collision/safe-set filter. Range validation alone is insufficient for random transitions.

## `ibvs_control_node.py` state definition
- **IDLE**
	- Default startup state
	- No continuous velocity commands
	- Robot control inactive
- **PRE_ENABLE**
	- Publishes six zero joint velocities
	- Allows the UR driver to receive a fresh command
	- Does not intentionally move the robot
- **ACTIVE**
	- Computes IBVS joint velocities
	- Applies configured velocity and acceleration limits
	- Monitors tracking and driver freshness
	- Stops on target arrival or invalid observations

#### 3.1 Estimate the jacobian $\hat{J}_{\mathrm{ibvs}}$ in real-time by comparing pairs of pixel robot motion and robot joint angular velocity.
- Corresponds to Eq. (8) and (9).
- Attached Paper of "Versatile Visual Servoing without Knowledge of True Jacobian" also describes this topic in more detail. 
$$
\left[u_{\mathrm{1}};v_{\mathrm{1}};u_{\mathrm{2}};v_{\mathrm{2}}\right] = \hat{J}_{\mathrm{ibvs}} \dot{\bm{\theta}}
$$
- Robot motion in the image frame is defined by the motion of aruco markers.
- `mpc_pkg/mpc_pkg/ibvs/runtime_core.py`
```python
'racket': {
                'found': racket.found,
                'x': racket.x if racket.found else None,
                'y': racket.y if racket.found else None,
			###
}
```
- Targt position : at this stage, I will use targt position which is manually selected using selectROI() in both images. So, the test implementation starts by selecting the target position using interactive session.
- Pixel robot motion $[\dot{u}_{\mathrm{1}};\dot{v}_{\mathrm{1}};\dot{u}_{\mathrm{2}};\dot{u}_{\mathrm{2}}]$ : compute detected aruco marker results and timestamp.
- Robot joint velocity $\dot{q}_{\mathrm{robot}}$ : By obtaining timestamp in ns or microsecods and joint position of robot, `/q_robot`, from `ur_pkg/ur_driver_node.cpp`, compute the joint velocity with lowpass filter of 10 Hz, which is designated in `mpc_pkg/config/ibvs.yaml`.

#### 3.2 P control to reduce the difference between target and robot EE positions
- Corresponds to Eq. (6).
- compute the pixel difference from the target, and compute the target joint velocity based on estimated jacobian matrix.

#### 3.3 Target Position selection.
- To start the experiment, I need the interactive GUI to select target ROI of the object in two images.
- `display_node_interaction.py` will be better.

#### 3.4 Robot motion
- Robot actuation is already implemented in `ur_pkg/src/ur_driver_node.cpp` by obtaining a topic of `/robot_qdot_cmd`.
- Additionally, to activate robot motion, enabling robot with service call is necessary.
```bash
#terminal 5 : start gello-based ur controller if alignment is precise enough
# Reset if required
ros2 service call \
  /learning_controller/reset_stop \
  std_srvs/srv/Trigger \
  "{}"

# Arm (Start teleoperation)
ros2 service call \
  /learning_controller/arm \
  std_srvs/srv/SetBool \
  "{data: true}"
 
# Disarm (stop)
ros2 service call \
  /learning_controller/arm \
  std_srvs/srv/SetBool \
  "{data: false}"
```

#### Reference 
##### `ur_pkg/src/ur_driver_node.cpp`
- how to run this node:
```bash
ros2 run ur_pkg ur_driver_node \
  --ros-args \
  --params-file  /workspace/src/ur_pkg/config/ur_driver.yaml
```
- `ur_pkg/config/ur_driver.yaml`
```yaml
ur_driver_node:
  ros__parameters:
    robot_ip: "192.168.58.1"
    rtde_frequency_hz: 500.0

    command_timeout_sec: 0.25
    speedj_acceleration: 4.71

    maximum_joint_velocity:
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14

    start_enabled: false # false : start moving after obtaining valid flag.
    synchronize_with_filter: true
    require_fresh_command_before_enable: true
    filter_arm_timeout_sec: 0.50

    enable_singularity_protection: false
    singularity_slow_threshold: 0.020
    singularity_stop_threshold: 0.018

    move_to_initial_on_start: true
    initial_move_speed: 0.5
    initial_move_acceleration: 0.5
    initial_move_tolerance: 0.02

    init_joints:
      - 0.0
      - 0.0
      - 0.0
      - 4.712
      - -4.722
      - -1.571
```
```cpp
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <ur_rtde/rtde_control_interface.h>
#include <ur_rtde/rtde_receive_interface.h>

#include "ur_pkg/robot/ur_custom.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ur_pkg
{
namespace
{
constexpr std::size_t kDof = 6;
constexpr double kPi = 3.14159265358979323846;
using JointArray = std::array<double, kDof>;

JointArray toArray(const std::vector<double> & values, const std::string & name)
{
  if (values.size() != kDof) {
    throw std::invalid_argument(name + " must contain exactly six values.");
  }
  JointArray output{};
  std::copy(values.cbegin(), values.cend(), output.begin());
  return output;
}

bool allFinite(const JointArray & values)
{
  return std::all_of(values.cbegin(), values.cend(), [](const double value) {
    return std::isfinite(value);
  });
}

Eigen::VectorXd pose6ToPose7(const Eigen::VectorXd & pose6)
{
  if (pose6.size() != 6) {
    throw std::runtime_error("pose6ToPose7 requires six values.");
  }

  const Eigen::Vector3d position = pose6.head<3>();
  const Eigen::Vector3d rotation_vector = pose6.tail<3>();
  Eigen::Quaterniond quaternion = Eigen::Quaterniond::Identity();
  const double angle = rotation_vector.norm();
  if (angle > 1.0e-12) {
    quaternion = Eigen::Quaterniond(Eigen::AngleAxisd(angle, rotation_vector / angle));
    quaternion.normalize();
  }

  Eigen::VectorXd pose7(7);
  pose7 << position.x(), position.y(), position.z(),
    quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z();
  return pose7;
}

Eigen::VectorXd computeRobotPose(URCustom & robot, const Eigen::VectorXd & joints)
{
  robot.cal_poseAll(joints);
  if (robot.pose6.size() != 6) {
    throw std::runtime_error("URCustom::pose6 must contain six values.");
  }
  return pose6ToPose7(robot.pose6);
}
}  // namespace

class ButterworthLowPass
{
public:
  ButterworthLowPass(const double cutoff_hz, const double sample_rate_hz)
  {
    if (!std::isfinite(cutoff_hz) || !std::isfinite(sample_rate_hz) ||
      cutoff_hz <= 0.0 || sample_rate_hz <= 0.0 || cutoff_hz >= 0.5 * sample_rate_hz)
    {
      throw std::invalid_argument("Invalid Butterworth filter frequency.");
    }

    const double normalized = 2.0 * kPi * cutoff_hz / sample_rate_hz;
    const double warped = 2.0 * sample_rate_hz * std::tan(normalized / 2.0);
    constexpr std::array<double, 2> q_values{0.54119610, 1.30656296};

    for (std::size_t index = 0; index < sections_.size(); ++index) {
      const double k = warped / (2.0 * sample_rate_hz);
      const double k2 = k * k;
      const double kq = k / q_values[index];
      const double denominator = 1.0 + kq + k2;
      sections_[index].b0 = k2 / denominator;
      sections_[index].b1 = 2.0 * k2 / denominator;
      sections_[index].b2 = k2 / denominator;
      sections_[index].a1 = 2.0 * (k2 - 1.0) / denominator;
      sections_[index].a2 = (1.0 - kq + k2) / denominator;
    }
  }

  double process(double input)
  {
    for (auto & section : sections_) {
      const double output = section.b0 * input + section.z1;
      section.z1 = section.b1 * input - section.a1 * output + section.z2;
      section.z2 = section.b2 * input - section.a2 * output;
      input = output;
    }
    return input;
  }

private:
  struct Biquad
  {
    double b0{0.0};
    double b1{0.0};
    double b2{0.0};
    double a1{0.0};
    double a2{0.0};
    double z1{0.0};
    double z2{0.0};
  };
  std::array<Biquad, 2> sections_{};
};

class URDriverNode final : public rclcpp::Node
{
public:
  URDriverNode()
  : Node("ur_driver_node"),
    force_filters_{
      ButterworthLowPass(20.0, 500.0), ButterworthLowPass(20.0, 500.0),
      ButterworthLowPass(20.0, 500.0), ButterworthLowPass(20.0, 500.0),
      ButterworthLowPass(20.0, 500.0), ButterworthLowPass(20.0, 500.0)}
  {
    declareAndReadParameters();
    validateParameters();
    createRosInterfaces();
    connectRtde();

    enabled_.store(false);
    filter_armed_.store(false);
    software_stop_.store(false);
    zeroStoredCommand();
    last_applied_command_.fill(0.0);

    if (move_to_initial_on_start_) {
      moveToInitialConfiguration();
    }

    if (synchronize_with_filter_ && start_enabled_) {
      RCLCPP_WARN(
        get_logger(),
        "start_enabled=true ignored because synchronize_with_filter=true. "
        "A fresh filter heartbeat and command are required.");
    } else if (start_enabled_) {
      enabled_.store(true);
    }

    const auto period = std::chrono::duration<double>(1.0 / rtde_frequency_hz_);
    timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&URDriverNode::timerCallback, this));

    publishStatus(enabled_.load() ? "INITIALIZED_ENABLED" : "INITIALIZED_DISABLED");
    publishDriverState();
    RCLCPP_WARN(
      get_logger(),
      "UR driver connected to %s. Startup move=%s; velocity output=%s; "
      "filter synchronization=%s; singularity protection=%s.",
      robot_ip_.c_str(), move_to_initial_on_start_ ? "completed" : "skipped",
      enabled_.load() ? "enabled" : "disabled",
      synchronize_with_filter_ ? "enabled" : "disabled",
      enable_singularity_protection_ ? "enabled" : "disabled");
  }

  ~URDriverNode() override
  {
    enabled_.store(false);
    zeroStoredCommand();
    try {
      if (rtde_control_) {
        sendImmediateZero();
        rtde_control_->speedStop(speedj_acceleration_);
        rtde_control_->stopScript();
      }
    } catch (const std::exception & exception) {
      if (rclcpp::ok()) {
        RCLCPP_ERROR(get_logger(), "RTDE shutdown error: %s", exception.what());
      }
    }
    try {
      if (rtde_control_) {
        rtde_control_->disconnect();
      }
      if (rtde_receive_) {
        rtde_receive_->disconnect();
      }
    } catch (...) {
    }
  }

private:
  void declareAndReadParameters()
  {
    robot_ip_ = declare_parameter<std::string>("robot_ip", "192.168.58.1");
    rtde_frequency_hz_ = declare_parameter<double>("rtde_frequency_hz", 500.0);
    command_timeout_sec_ = declare_parameter<double>("command_timeout_sec", 0.25);
    maximum_joint_velocity_ = toArray(
      declare_parameter<std::vector<double>>(
        "maximum_joint_velocity", {0.10, 0.10, 0.10, 0.15, 0.15, 0.15}),
      "maximum_joint_velocity");
    speedj_acceleration_ = declare_parameter<double>("speedj_acceleration", 0.50);

    synchronize_with_filter_ = declare_parameter<bool>("synchronize_with_filter", true);
    require_fresh_command_before_enable_ =
      declare_parameter<bool>("require_fresh_command_before_enable", true);
    filter_arm_timeout_sec_ = declare_parameter<double>("filter_arm_timeout_sec", 0.50);

    enable_singularity_protection_ =
      declare_parameter<bool>("enable_singularity_protection", false);
    singularity_slow_threshold_ =
      declare_parameter<double>("singularity_slow_threshold", 0.020);
    singularity_stop_threshold_ =
      declare_parameter<double>("singularity_stop_threshold", 0.018);

    start_enabled_ = declare_parameter<bool>("start_enabled", false);
    move_to_initial_on_start_ = declare_parameter<bool>("move_to_initial_on_start", false);
    initial_move_speed_ = declare_parameter<double>("initial_move_speed", 0.20);
    initial_move_acceleration_ =
      declare_parameter<double>("initial_move_acceleration", 0.30);
    initial_move_tolerance_ = declare_parameter<double>("initial_move_tolerance", 0.01);
    init_joints_ = toArray(
      declare_parameter<std::vector<double>>(
        "init_joints", {3.15, 0.0, 0.0, -1.571, -4.722, 1.573}),
      "init_joints");
  }

  void validateParameters() const
  {
    auto require_positive = [](const double value, const char * name) {
        if (!std::isfinite(value) || value <= 0.0) {
          throw std::invalid_argument(std::string(name) + " must be finite and positive.");
        }
      };
    require_positive(rtde_frequency_hz_, "rtde_frequency_hz");
    require_positive(command_timeout_sec_, "command_timeout_sec");
    require_positive(speedj_acceleration_, "speedj_acceleration");
    require_positive(filter_arm_timeout_sec_, "filter_arm_timeout_sec");
    require_positive(initial_move_speed_, "initial_move_speed");
    require_positive(initial_move_acceleration_, "initial_move_acceleration");
    require_positive(initial_move_tolerance_, "initial_move_tolerance");

    if (!allFinite(maximum_joint_velocity_) ||
      std::any_of(maximum_joint_velocity_.cbegin(), maximum_joint_velocity_.cend(),
      [](const double value) {return value <= 0.0;}))
    {
      throw std::invalid_argument("maximum_joint_velocity must contain positive finite values.");
    }
    if (!allFinite(init_joints_)) {
      throw std::invalid_argument("init_joints contains nonfinite values.");
    }
    if (enable_singularity_protection_ &&
      (!std::isfinite(singularity_stop_threshold_) ||
      !std::isfinite(singularity_slow_threshold_) ||
      singularity_stop_threshold_ < 0.0 ||
      singularity_slow_threshold_ <= singularity_stop_threshold_))
    {
      throw std::invalid_argument("Singularity thresholds are inconsistent.");
    }
  }

  void createRosInterfaces()
  {
    pub_joint_state_ = create_publisher<sensor_msgs::msg::JointState>(
      "/q_robot", rclcpp::SensorDataQoS());
    pub_ee_pose_ = create_publisher<geometry_msgs::msg::PoseStamped>("/robot_ee_pose", 10);
    pub_ee_twist_ = create_publisher<geometry_msgs::msg::TwistStamped>("/robot_ee_twist", 10);
    pub_ft_ = create_publisher<std_msgs::msg::Float64MultiArray>(
      "/ur_ft", rclcpp::SensorDataQoS());
    pub_manipulability_ = create_publisher<std_msgs::msg::Float64>(
      "/ur_manipulability", 10);
    pub_enabled_ = create_publisher<std_msgs::msg::Bool>("/ur_driver/enabled", 10);
    pub_status_ = create_publisher<std_msgs::msg::String>("/ur_driver/status", 10);

    sub_qdot_command_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/robot_qdot_cmd", 10,
      std::bind(&URDriverNode::qdotCommandCallback, this, std::placeholders::_1));
    sub_enable_ = create_subscription<std_msgs::msg::Bool>(
      "/ur_driver/enable", 10,
      std::bind(&URDriverNode::enableCallback, this, std::placeholders::_1));
    sub_filter_armed_ = create_subscription<std_msgs::msg::Bool>(
      "/learning_controller/armed", rclcpp::QoS(10).reliable(),
      std::bind(&URDriverNode::filterArmedCallback, this, std::placeholders::_1));
    sub_software_stop_ = create_subscription<std_msgs::msg::Bool>(
      "/ur_driver/software_stop", 10,
      std::bind(&URDriverNode::softwareStopCallback, this, std::placeholders::_1));

    set_enabled_service_ = create_service<std_srvs::srv::SetBool>(
      "/ur_driver/set_enabled",
      std::bind(
        &URDriverNode::setEnabledService, this,
        std::placeholders::_1, std::placeholders::_2));
    reset_stop_service_ = create_service<std_srvs::srv::Trigger>(
      "/ur_driver/reset_software_stop",
      std::bind(
        &URDriverNode::resetSoftwareStop, this,
        std::placeholders::_1, std::placeholders::_2));
  }

  void connectRtde()
  {
    try {
      rtde_control_ = std::make_unique<ur_rtde::RTDEControlInterface>(
        robot_ip_, rtde_frequency_hz_);
      rtde_receive_ = std::make_unique<ur_rtde::RTDEReceiveInterface>(
        robot_ip_, rtde_frequency_hz_);
      if (!rtde_control_->isConnected() || !rtde_receive_->isConnected()) {
        throw std::runtime_error("One or more RTDE interfaces are not connected.");
      }
    } catch (const std::exception & exception) {
      throw std::runtime_error(std::string("RTDE connection failed: ") + exception.what());
    }
  }

  void moveToInitialConfiguration()
  {
    if (!rtde_control_ || !rtde_receive_) {
      throw std::runtime_error("Cannot perform startup move because RTDE is unavailable.");
    }

    enabled_.store(false);
    software_stop_.store(false);
    zeroStoredCommand();
    const std::vector<double> target(init_joints_.cbegin(), init_joints_.cend());
    const std::vector<double> current = rtde_receive_->getActualQ();
    if (current.size() < kDof) {
      throw std::runtime_error("Could not read current joints before startup moveJ.");
    }

    double initial_error = 0.0;
    for (std::size_t index = 0; index < kDof; ++index) {
      initial_error = std::max(initial_error, std::abs(target[index] - current[index]));
    }
    RCLCPP_WARN(
      get_logger(),
      "STARTUP ROBOT MOTION: max error=%.6f rad, speed=%.3f rad/s, acceleration=%.3f rad/s^2.",
      initial_error, initial_move_speed_, initial_move_acceleration_);
    publishStatus("MOVING_TO_INITIAL_CONFIGURATION");

    if (initial_error > initial_move_tolerance_ &&
      !rtde_control_->moveJ(target, initial_move_speed_, initial_move_acceleration_, false))
    {
      software_stop_.store(true);
      publishStatus("INITIAL_MOVE_FAILED");
      throw std::runtime_error("RTDE moveJ returned false during startup initialization.");
    }

    const std::vector<double> reached = rtde_receive_->getActualQ();
    if (reached.size() < kDof) {
      throw std::runtime_error("Could not read joints after startup moveJ.");
    }
    double final_error = 0.0;
    for (std::size_t index = 0; index < kDof; ++index) {
      final_error = std::max(final_error, std::abs(target[index] - reached[index]));
    }
    if (final_error > initial_move_tolerance_) {
      software_stop_.store(true);
      publishStatus("INITIAL_MOVE_OUTSIDE_TOLERANCE");
      throw std::runtime_error("Startup moveJ final error exceeds tolerance.");
    }

    enabled_.store(false);
    software_stop_.store(false);
    zeroStoredCommand();
    last_applied_command_.fill(0.0);
    previous_pose_.resize(0);
    have_previous_pose_ = false;
    publishStatus("INITIAL_CONFIGURATION_REACHED_DISABLED");
  }

  void qdotCommandCallback(const std_msgs::msg::Float64MultiArray::SharedPtr message)
  {
    if (message->data.size() != kDof) {
      latchDriverStop("Invalid /robot_qdot_cmd length");
      return;
    }

    JointArray command{};
    for (std::size_t index = 0; index < kDof; ++index) {
      const double value = message->data[index];
      if (!std::isfinite(value)) {
        latchDriverStop("Nonfinite /robot_qdot_cmd");
        return;
      }
      command[index] = std::clamp(
        value, -maximum_joint_velocity_[index], maximum_joint_velocity_[index]);
    }

    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      latest_command_ = command;
      last_command_time_ = now();
      have_command_ = true;
    }

    if (synchronize_with_filter_ && filter_armed_.load() &&
      !software_stop_.load() && !enabled_.load())
    {
      enableFromSynchronizedState("FRESH_COMMAND_RECEIVED_DRIVER_ENABLED");
    }
  }

  void filterArmedCallback(const std_msgs::msg::Bool::SharedPtr message)
  {
    if (!synchronize_with_filter_) {
      return;
    }

    last_filter_arm_time_ = now();
    if (!message->data) {
      filter_armed_.store(false);
      disableVelocityOutput("FILTER_DISARMED", true);
      return;
    }

    filter_armed_.store(true);
    if (software_stop_.load()) {
      publishStatus("FILTER_ARMED_ENABLE_REJECTED_SOFTWARE_STOP");
      return;
    }

    if (!require_fresh_command_before_enable_ || commandIsFresh()) {
      enableFromSynchronizedState("FILTER_ARMED_DRIVER_ENABLED");
    } else {
      enabled_.store(false);
      publishStatus("FILTER_ARMED_WAITING_FOR_FRESH_COMMAND");
    }
  }

  bool commandIsFresh() const
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    if (!have_command_) {
      return false;
    }
    const double age = (now() - last_command_time_).seconds();
    return std::isfinite(age) && age >= 0.0 && age <= command_timeout_sec_;
  }

  void enableFromSynchronizedState(const std::string & status)
  {
    if (software_stop_.load() ||
      (synchronize_with_filter_ && !filter_armed_.load()) ||
      (require_fresh_command_before_enable_ && !commandIsFresh()))
    {
      return;
    }
    const bool was_enabled = enabled_.exchange(true);
    if (!was_enabled) {
      publishStatus(status);
      publishDriverState();
      RCLCPP_WARN(get_logger(), "UR velocity output enabled by synchronized filter state.");
    }
  }

  void enableCallback(const std_msgs::msg::Bool::SharedPtr message)
  {
    if (!message->data) {
      disableVelocityOutput("MANUALLY_DISABLED", true);
      return;
    }
    std::string reason;
    if (!canEnable(reason)) {
      publishStatus("MANUAL_ENABLE_REJECTED: " + reason);
      RCLCPP_ERROR(get_logger(), "Manual enable rejected: %s", reason.c_str());
      return;
    }
    enabled_.store(true);
    publishStatus("MANUALLY_ENABLED");
    publishDriverState();
  }

  void setEnabledService(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response)
  {
    if (!request->data) {
      disableVelocityOutput("SERVICE_DISABLED", true);
      response->success = true;
      response->message = "UR driver disabled.";
      return;
    }

    std::string reason;
    if (!canEnable(reason)) {
      response->success = false;
      response->message = "Cannot enable: " + reason;
      publishStatus("SERVICE_ENABLE_REJECTED: " + reason);
      return;
    }
    enabled_.store(true);
    publishStatus("SERVICE_ENABLED");
    publishDriverState();
    response->success = true;
    response->message = "UR driver enabled.";
  }

  bool canEnable(std::string & reason) const
  {
    if (software_stop_.load()) {
      reason = "software stop is latched";
      return false;
    }
    if (!rtde_control_ || !rtde_receive_ ||
      !rtde_control_->isConnected() || !rtde_receive_->isConnected())
    {
      reason = "RTDE is not connected";
      return false;
    }
    if (synchronize_with_filter_ && !filter_armed_.load()) {
      reason = "ACT filter is disarmed";
      return false;
    }
    if (require_fresh_command_before_enable_ && !commandIsFresh()) {
      reason = "no fresh velocity command is available";
      return false;
    }
    return true;
  }

  void softwareStopCallback(const std_msgs::msg::Bool::SharedPtr message)
  {
    if (message->data) {
      latchDriverStop("External software-stop request");
    }
  }

  void resetSoftwareStop(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response)
  {
    software_stop_.store(false);
    filter_armed_.store(false);
    disableVelocityOutput("SOFTWARE_STOP_RESET_DISABLED", true);
    response->success = true;
    response->message = "UR driver software stop reset. Driver remains disabled.";
  }

  void timerCallback()
  {
    if (!rtde_control_ || !rtde_receive_) {
      latchDriverStop("RTDE interfaces are null");
      return;
    }

    const auto cycle_start = rtde_control_->initPeriod();
    try {
      if (!rtde_control_->isConnected() || !rtde_receive_->isConnected()) {
        throw std::runtime_error("RTDE disconnected");
      }

      const rclcpp::Time timestamp = now();
      const std::vector<double> q = rtde_receive_->getActualQ();
      const std::vector<double> qd = rtde_receive_->getActualQd();
      if (q.size() < kDof || qd.size() < kDof) {
        throw std::runtime_error("Invalid RTDE joint-state size");
      }

      Eigen::VectorXd q_eigen(kDof);
      Eigen::VectorXd qd_eigen(kDof);
      for (std::size_t index = 0; index < kDof; ++index) {
        q_eigen(index) = q[index];
        qd_eigen(index) = qd[index];
      }

      const Eigen::VectorXd ee_pose = computeRobotPose(robot_model_, q_eigen);
      const Eigen::VectorXd ee_twist = computeEeTwist(ee_pose, timestamp);
      robot_model_.cal_jacobian(q_eigen);
      const double manipulability = calculateManipulability(robot_model_.J);

      publishRobotState(timestamp, q_eigen, qd_eigen, ee_pose, ee_twist, manipulability);
      publishFilteredForce();
      sendSpeedJ(buildSafeCommand(manipulability));
      publishDriverState();
    } catch (const std::exception & exception) {
      latchDriverStop(std::string("RTDE cycle exception: ") + exception.what());
      try {
        sendImmediateZero();
      } catch (...) {
      }
    }

    try {
      rtde_control_->waitPeriod(cycle_start);
    } catch (const std::exception & exception) {
      latchDriverStop(std::string("waitPeriod exception: ") + exception.what());
    }
  }

  JointArray buildSafeCommand(const double manipulability)
  {
    JointArray command{};
    if (!enabled_.load() || software_stop_.load()) {
      return command;
    }

    if (synchronize_with_filter_) {
      if (!filter_armed_.load()) {
        disableVelocityOutput("FILTER_DISARMED", false);
        return {};
      }
      const double heartbeat_age = (now() - last_filter_arm_time_).seconds();
      if (!std::isfinite(heartbeat_age) || heartbeat_age < 0.0 ||
        heartbeat_age > filter_arm_timeout_sec_)
      {
        disableVelocityOutput("FILTER_ARM_HEARTBEAT_TIMEOUT", false);
        return {};
      }
    }

    rclcpp::Time command_time;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      if (!have_command_) {
        return {};
      }
      command = latest_command_;
      command_time = last_command_time_;
    }

    const double command_age = (now() - command_time).seconds();
    if (!std::isfinite(command_age) || command_age < 0.0 || command_age > command_timeout_sec_) {
      latchDriverStop("Velocity command watchdog timeout");
      return {};
    }

    double singularity_scale = 1.0;
    if (enable_singularity_protection_) {
      if (!std::isfinite(manipulability)) {
        latchDriverStop("Nonfinite manipulability");
        return {};
      }
      if (manipulability <= singularity_stop_threshold_) {
        latchDriverStop("Critical kinematic singularity proximity");
        return {};
      }
      if (manipulability < singularity_slow_threshold_) {
        singularity_scale = std::clamp(
          (manipulability - singularity_stop_threshold_) /
          (singularity_slow_threshold_ - singularity_stop_threshold_), 0.0, 1.0);
      }
    }

    for (std::size_t index = 0; index < kDof; ++index) {
      command[index] = std::clamp(
        command[index] * singularity_scale,
        -maximum_joint_velocity_[index], maximum_joint_velocity_[index]);
    }

    RCLCPP_INFO_THROTTLE(
      get_logger(), *get_clock(), 1000,
      "Driver: enabled=%s filter=%s stop=%s age=%.4f manip=%.8f scale=%.3f "
      "qdot=[%.4f %.4f %.4f %.4f %.4f %.4f]",
      enabled_.load() ? "true" : "false", filter_armed_.load() ? "armed" : "disarmed",
      software_stop_.load() ? "true" : "false", command_age, manipulability,
      singularity_scale, command[0], command[1], command[2], command[3], command[4], command[5]);
    return command;
  }

  void disableVelocityOutput(const std::string & status, const bool send_stop)
  {
    const bool was_enabled = enabled_.exchange(false);
    zeroStoredCommand();
    last_applied_command_.fill(0.0);
    if (send_stop && was_enabled) {
      try {
        if (rtde_control_ && rtde_control_->isConnected()) {
          sendImmediateZero();
          rtde_control_->speedStop(speedj_acceleration_);
        }
      } catch (const std::exception & exception) {
        RCLCPP_ERROR(get_logger(), "Failed to stop velocity output: %s", exception.what());
      }
    }
    publishStatus(status);
    publishDriverState();
  }

  void sendSpeedJ(const JointArray & command)
  {
    const std::vector<double> command_vector(command.cbegin(), command.cend());
    if (!rtde_control_->speedJ(command_vector, speedj_acceleration_, 1.0 / rtde_frequency_hz_)) {
      throw std::runtime_error("RTDE speedJ returned false.");
    }
    last_applied_command_ = command;
  }

  void sendImmediateZero()
  {
    const std::vector<double> zero(kDof, 0.0);
    rtde_control_->speedJ(zero, speedj_acceleration_, 1.0 / rtde_frequency_hz_);
    last_applied_command_.fill(0.0);
  }

  void latchDriverStop(const std::string & reason)
  {
    const bool was_stopped = software_stop_.exchange(true);
    enabled_.store(false);
    zeroStoredCommand();
    if (!was_stopped) {
      RCLCPP_ERROR(get_logger(), "UR DRIVER SOFTWARE STOP LATCHED: %s", reason.c_str());
      publishStatus("SOFTWARE_STOP_LATCHED: " + reason);
      publishDriverState();
    }
  }

  void zeroStoredCommand()
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    latest_command_.fill(0.0);
    have_command_ = false;
  }

  double calculateManipulability(const Eigen::MatrixXd & jacobian) const
  {
    if (jacobian.rows() != 6 || jacobian.cols() != 6 || !jacobian.allFinite()) {
      return 0.0;
    }
    double determinant = (jacobian.transpose() * jacobian).determinant();
    if (determinant < 0.0 && determinant > -1.0e-12) {
      determinant = 0.0;
    }
    return determinant >= 0.0 && std::isfinite(determinant) ? std::sqrt(determinant) : 0.0;
  }

  Eigen::VectorXd computeEeTwist(const Eigen::VectorXd & pose, const rclcpp::Time & timestamp)
  {
    Eigen::VectorXd twist = Eigen::VectorXd::Zero(6);
    if (!have_previous_pose_) {
      previous_pose_ = pose;
      previous_pose_time_ = timestamp;
      have_previous_pose_ = true;
      return twist;
    }

    const double dt = (timestamp - previous_pose_time_).seconds();
    if (!std::isfinite(dt) || dt <= 1.0e-5 || dt > 0.1) {
      previous_pose_ = pose;
      previous_pose_time_ = timestamp;
      return twist;
    }

    twist.head<3>() = (pose.head<3>() - previous_pose_.head<3>()) / dt;
    Eigen::Quaterniond previous(previous_pose_(3), previous_pose_(4), previous_pose_(5), previous_pose_(6));
    Eigen::Quaterniond current(pose(3), pose(4), pose(5), pose(6));
    previous.normalize();
    current.normalize();
    Eigen::Quaterniond delta = current * previous.conjugate();
    if (delta.w() < 0.0) {
      delta.coeffs() *= -1.0;
    }
    delta.normalize();
    const Eigen::AngleAxisd angle_axis(delta);
    if (std::abs(angle_axis.angle()) > 1.0e-10) {
      twist.tail<3>() = angle_axis.axis() * angle_axis.angle() / dt;
    }

    previous_pose_ = pose;
    previous_pose_time_ = timestamp;
    return twist;
  }

  void publishFilteredForce()
  {
    const std::vector<double> force = rtde_receive_->getActualTCPForce();
    if (force.size() < kDof) {
      return;
    }
    std_msgs::msg::Float64MultiArray message;
    message.data.resize(kDof);
    for (std::size_t index = 0; index < kDof; ++index) {
      message.data[index] = force_filters_[index].process(force[index]);
    }
    pub_ft_->publish(message);
  }

  void publishRobotState(
    const rclcpp::Time & timestamp, const Eigen::VectorXd & q, const Eigen::VectorXd & qd,
    const Eigen::VectorXd & ee_pose, const Eigen::VectorXd & ee_twist,
    const double manipulability)
  {
    sensor_msgs::msg::JointState joint_message;
    joint_message.header.stamp = timestamp;
    joint_message.header.frame_id = "base";
    joint_message.name = {
      "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
      "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"};
    joint_message.position.resize(kDof);
    joint_message.velocity.resize(kDof);
    for (std::size_t index = 0; index < kDof; ++index) {
      joint_message.position[index] = q(index);
      joint_message.velocity[index] = qd(index);
    }
    pub_joint_state_->publish(joint_message);

    geometry_msgs::msg::PoseStamped pose_message;
    pose_message.header = joint_message.header;
    pose_message.pose.position.x = ee_pose(0);
    pose_message.pose.position.y = ee_pose(1);
    pose_message.pose.position.z = ee_pose(2);
    pose_message.pose.orientation.w = ee_pose(3);
    pose_message.pose.orientation.x = ee_pose(4);
    pose_message.pose.orientation.y = ee_pose(5);
    pose_message.pose.orientation.z = ee_pose(6);
    pub_ee_pose_->publish(pose_message);

    geometry_msgs::msg::TwistStamped twist_message;
    twist_message.header = pose_message.header;
    twist_message.twist.linear.x = ee_twist(0);
    twist_message.twist.linear.y = ee_twist(1);
    twist_message.twist.linear.z = ee_twist(2);
    twist_message.twist.angular.x = ee_twist(3);
    twist_message.twist.angular.y = ee_twist(4);
    twist_message.twist.angular.z = ee_twist(5);
    pub_ee_twist_->publish(twist_message);

    std_msgs::msg::Float64 manipulability_message;
    manipulability_message.data = manipulability;
    pub_manipulability_->publish(manipulability_message);
  }

  void publishDriverState()
  {
    std_msgs::msg::Bool message;
    message.data = enabled_.load() && !software_stop_.load();
    pub_enabled_->publish(message);
  }

  void publishStatus(const std::string & status)
  {
    std_msgs::msg::String message;
    message.data = status;
    pub_status_->publish(message);
  }

  std::string robot_ip_;
  double rtde_frequency_hz_{500.0};
  double command_timeout_sec_{0.25};
  double speedj_acceleration_{0.50};
  bool synchronize_with_filter_{true};
  bool require_fresh_command_before_enable_{true};
  double filter_arm_timeout_sec_{0.50};
  bool start_enabled_{false};
  bool enable_singularity_protection_{false};
  double singularity_slow_threshold_{0.020};
  double singularity_stop_threshold_{0.018};
  JointArray maximum_joint_velocity_{};

  bool move_to_initial_on_start_{false};
  double initial_move_speed_{0.20};
  double initial_move_acceleration_{0.30};
  double initial_move_tolerance_{0.01};
  JointArray init_joints_{3.15, 0.0, 0.0, -1.571, -4.722, 1.573};

  std::unique_ptr<ur_rtde::RTDEControlInterface> rtde_control_;
  std::unique_ptr<ur_rtde::RTDEReceiveInterface> rtde_receive_;
  URCustom robot_model_;
  std::array<ButterworthLowPass, kDof> force_filters_;

  mutable std::mutex command_mutex_;
  JointArray latest_command_{};
  JointArray last_applied_command_{};
  rclcpp::Time last_command_time_{0, 0, RCL_ROS_TIME};
  bool have_command_{false};
  std::atomic<bool> enabled_{false};
  std::atomic<bool> filter_armed_{false};
  std::atomic<bool> software_stop_{false};
  rclcpp::Time last_filter_arm_time_{0, 0, RCL_ROS_TIME};

  Eigen::VectorXd previous_pose_;
  rclcpp::Time previous_pose_time_{0, 0, RCL_ROS_TIME};
  bool have_previous_pose_{false};

  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_qdot_command_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_enable_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_filter_armed_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_software_stop_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_joint_state_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_ee_pose_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr pub_ee_twist_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub_ft_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr pub_manipulability_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr pub_enabled_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_status_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr set_enabled_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_stop_service_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace ur_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int result = 0;
  try {
    rclcpp::spin(std::make_shared<ur_pkg::URDriverNode>());
  } catch (const std::exception & exception) {
    RCLCPP_FATAL(rclcpp::get_logger("ur_driver_node"), "Fatal error: %s", exception.what());
    result = 1;
  }
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return result;
}
```
##### `mpc_pkg/mpc_pkg/ibvs/runtime_core.py`
```python
"""Per-camera tracking core; one instance per camera worker thread.

Ball ZNCC template matching and five-sided racket ArUco tracking execute on
both camera images. No 3-D reconstruction or robot motion commands.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
from .template_matching import TemplateMatcher
from .aruco_detection import RacketArucoDetector


class CameraTracker:
    def __init__(self, cfg, camera, config_dir):
        tm = cfg['template_matching']
        root = Path(tm['template_root'])
        if not root.is_absolute():
            root = (Path(config_dir) / root).resolve()
        self.ball = TemplateMatcher(
            root, threshold=float(tm.get('theta_zncc', 0.75)),
            mode_detection=tm.get('mode_detection', 'ROI_BASED'),
            scale_search=float(tm.get('scale_search', 3)),
            use_cropped=bool(tm.get('use_cropped', True)),
            greedy=bool(tm.get('greedy', True)),
            verify_interval=int(tm.get('verify_interval', 15)),
            objects=('ball',),
        )
        # DetectorParameters are applied inside RacketArucoDetector for each camera.
        self.racket = RacketArucoDetector(cfg['aruco'], camera)

    def process(self, image):
        started = perf_counter()
        ball = self.ball.detect(image, 'ball')
        racket = self.racket.detect(image)
        return {
            'ball': {
                'found': bool(ball.found),
                'x': float(ball.x + ball.width / 2) if ball.found else None,
                'y': float(ball.y + ball.height / 2) if ball.found else None,
                'bbox': [ball.x, ball.y, ball.width, ball.height] if ball.found else None,
                'score': float(ball.score) if np.isfinite(ball.score) else None,
                'template': ball.template,
            },
            'racket': {
                'found': racket.found,
                'x': racket.x if racket.found else None,
                'y': racket.y if racket.found else None,
                'marker_id': racket.marker_id,
                'side': racket.side,
                'area_px2': racket.area_px2 if np.isfinite(racket.area_px2) else None,
                'reference_valid': racket.reference_valid,
                'corners': racket.corners.tolist() if racket.corners is not None else None,
                'method': racket.method,
                'used_sides': racket.used_sides,
                'visible_sides': racket.visible_sides,
                'markers': racket.markers,
                'rejected_reason': racket.rejected_reason,
            },
            'processing_ms': (perf_counter() - started) * 1000,
        }
```

##### `mpc_pkg/config/ibvs.yaml`
```yaml
# IBVS Step 3: image-space measurements; no robot motion commands.
show_img: false
runtime:
  input_topic: /camera/synchronized_images
  tracking_topic: /ibvs/tracking_json
  preview_topic: /ibvs/preview_json
  output_root: /workspace/outputs/ibvs_runtime
  dashboard_fps: 15
  max_queue: 2
  max_pair_age_sec: 0.15
  record_video: true
  # XIMEA synchronized pair only; Realsense RGB/depth is not stereo.
  require_ximea: true
template_matching:
  template_root: ../mpc_pkg/ibvs/template
  use_cropped: true
  theta_zncc: 0.8 # threshold for template matching
  mode_detection: HOLISTIC # ROI_BASED or HOLISTIC (always use whole image for searching)
  scale_search: 3.0
  greedy: true
  verify_interval: 15
aruco:
  dictionary: DICT_4X4_50

  marker_ids:
    back: 0
    front: 1
    top: 2
    right: 3
    left: 4

  # Minimum accepted marker side length.
  # Reject very small, unreliable detections
  min_marker_side_px: 5

  # Minimum length for constructing a valid axis.
  # Avoid unstable axis normalization
  min_axis_norm_px: 3

  # Disable temporal rejection during initial debugging.
  max_reference_jump_px: 0

  detector_parameters:

    # Adaptive thresholding
    adaptiveThreshWinSizeMin: 3
    # Handle uneven illumination
    adaptiveThreshWinSizeMax: 33
    # Evaluate more threshold window sizes
    adaptiveThreshWinSizeStep: 5
    adaptiveThreshConstant: 7

    # Marker candidate extraction
    # Allow smaller marker candidates
    minMarkerPerimeterRate: 0.015
    maxMarkerPerimeterRate: 4.0

    polygonalApproxAccuracyRate: 0.03
    minCornerDistanceRate: 0.05
    minDistanceToBorder: 3

    # Corner refinement
    # Improve corner localization
    cornerRefinementMethod: SUBPIX
    cornerRefinementWinSize: 5
    cornerRefinementMaxIterations: 30
    cornerRefinementMinAccuracy: 0.1

    # Marker decoding
    # Increase sampling resolution for decoding
    perspectiveRemovePixelPerCell: 8
    perspectiveRemoveIgnoredMarginPerCell: 0.13

    # Retain the standard error-correction setting
    errorCorrectionRate: 0.6

  # Camera1 sees back more directly; Camera2 sees front more directly.
  # Right+top and left+top use the projection formula in the specification.
  # Right+left uses the midpoint. A single side/top is insufficient.
  camera_priority:
    cam1:
      - [back]
      - [front]
      - [right, top]
      - [left, top]
      - [right, left]
    cam2:
      - [front]
      - [back]
      - [right, top]
      - [left, top]
      - [right, left]
  # Marker center is NOT necessarily the physical racket CoM/contact point.
  # The PDF assumes front/back center equals the projected hitting center.
  # Offsets are optional image-space corrections, keyed by estimation method.
  # With calibration required, missing offsets invalidate the reference.
  require_reference_calibration: false
  reference_offset_px:
    cam1: {}
    cam2: {}

# Debug overlay is drawn on both camera images and included in saved MP4.
# OpenCV BGR colors: marker +X red, +Y green, hitting center magenta.
debug_overlay:
  enabled: true
  marker_centers: true
  marker_axes: true
  hitting_center: true
  axis_length_px: 25

```

##### `mpc_pkg/launch/tracking.py` : reference 
```python
#!/usr/bin/env python3
"""Launch the configured camera publisher and both IBVS tracking consumers.

Camera parameters are loaded from cam_pkg's ROS 2 parameter YAML, not from
ibvs.yaml. The latter is passed as a path to both IBVS Python nodes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

VALID_CAMERA_MODES = ("ximea", "realsense")


def load_yaml_mapping(path: Path, label: str) -> dict[str, Any]:
    """Fail early on missing, malformed, or non-mapping configuration files."""
    if not path.is_file():
        raise RuntimeError(f"{label} YAML does not exist: {path}")
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise RuntimeError(f"Failed to parse {label} YAML {path}: {error}") from error
    if not isinstance(document, dict):
        raise RuntimeError(f"{label} YAML root must be a mapping: {path}")
    return document


def camera_node_parameters(document: dict[str, Any], path: Path) -> dict[str, Any]:
    """Read the cam_publish_node.ros__parameters mapping from camera YAML."""
    node = document.get("cam_publish_node")
    if not isinstance(node, dict):
        raise RuntimeError(f"{path} must define 'cam_publish_node' as a mapping")
    parameters = node.get("ros__parameters")
    if not isinstance(parameters, dict):
        raise RuntimeError(f"{path} must define cam_publish_node.ros__parameters")
    return parameters


def launch_setup(context: LaunchContext):
    camera_config_path = Path(
        LaunchConfiguration("camera_config").perform(context)
    ).expanduser().resolve()
    ibvs_config_path = Path(
        LaunchConfiguration("config_path").perform(context)
    ).expanduser().resolve()

    camera_document = load_yaml_mapping(camera_config_path, "camera")
    ibvs_document = load_yaml_mapping(ibvs_config_path, "IBVS")
    camera_parameters = camera_node_parameters(camera_document, camera_config_path)

    camera_mode = str(camera_parameters.get("camera_mode", "")).strip().lower()
    if camera_mode not in VALID_CAMERA_MODES:
        raise RuntimeError(
            f"camera_mode must be one of {VALID_CAMERA_MODES}; got '{camera_mode}'"
        )
    runtime = ibvs_document.get("runtime")
    if not isinstance(runtime, dict):
        raise RuntimeError(f"{ibvs_config_path} must define 'runtime' as a mapping")
    for key in ("input_topic", "tracking_topic", "output_root"):
        if not isinstance(runtime.get(key), str) or not runtime[key].strip():
            raise RuntimeError(f"{ibvs_config_path} must define runtime.{key}")
    if camera_mode == "realsense" and runtime.get("require_ximea", True):
        raise RuntimeError(
            "IBVS requires XIMEA synchronized pairs, but camera_mode=realsense. "
            "Select ximea or explicitly set runtime.require_ximea=false."
        )

    actions = []
    # Match camera_pipeline.launch.py: start the RealSense driver only when
    # camera_mode=realsense. XIMEA is opened by cam_publish_node itself.
    if camera_mode == "realsense":
        realsense_share = Path(get_package_share_directory("realsense2_camera"))
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(realsense_share / "launch" / "rs_launch.py")),
                launch_arguments={
                    "enable_color": "true",
                    "enable_depth": "true",
                    "rgb_camera.color_profile": "640x480x60",
                    "depth_module.depth_profile": "640x480x60",
                }.items(),
            )
        )

    actions.extend([
        Node(
            package="cam_pkg",
            executable="cam_publish_node",
            name="cam_publish_node",
            output="screen",
            emulate_tty=True,
            # The camera node expects a ROS 2 parameter file, not ibvs.yaml.
            parameters=[str(camera_config_path)],
        ),
        Node(
            package="mpc_pkg",
            executable="ibvs_tracking_node",
            name="ibvs_tracking_node",
            output="screen",
            emulate_tty=True,
            parameters=[{"config_path": str(ibvs_config_path)}],
        ),
        Node(
            package="mpc_pkg",
            executable="ibvs_display_node",
            name="ibvs_display_node",
            output="screen",
            emulate_tty=True,
            parameters=[{"config_path": str(ibvs_config_path)}],
        ),
    ])
    return actions


def generate_launch_description() -> LaunchDescription:
    camera_share = Path(get_package_share_directory("cam_pkg"))
    # Prefer the editable source workspace for the IBVS YAML, as in the
    # existing tracking nodes. Override config_path for other workspaces.
    return LaunchDescription([
        DeclareLaunchArgument(
            "camera_config",
            default_value=str(camera_share / "config" / "cam_publish_runtime.yaml"),
            description="ROS 2 parameters YAML for cam_publish_node.",
        ),
        DeclareLaunchArgument(
            "config_path",
            default_value="/workspace/src/mpc_pkg/config/ibvs.yaml",
            description="IBVS runtime YAML used by tracking and display nodes.",
        ),
        OpaqueFunction(function=launch_setup),
    ])

```

##### `mpc_pkg/mpc_pkg/display_node.py` : for reference
```python
"""IBVS tracking dashboard and timestamped CSV, independent of camera processing."""
import csv
import json
import os
from pathlib import Path
import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from cv_bridge import CvBridge
from cam_pkg.msg import SynchronizedImages

# Preserve original CSV fields; append method and visibility diagnostics.
FIELDS = ['stamp_ns', 'frame_index', 'camera', 'object', 'found', 'x', 'y',
          'score', 'marker_id', 'marker_side', 'reference_valid', 'processing_ms',
          'sync_error_sec', 'method', 'used_sides', 'visible_sides', 'rejected_reason']
class DisplayNode(Node):
    def __init__(self):
        super().__init__('ibvs_display_node')
        path=Path(self.declare_parameter('config_path','/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg=yaml.safe_load(path.read_text())
        self.rt=cfg['runtime'];self.show=bool(cfg.get('show_img',False))
        self.root=Path(self.rt['output_root']);self.root.mkdir(parents=True,exist_ok=True)
        self.file=(self.root/'tracking.csv').open('w',newline='');self.csv=csv.DictWriter(self.file,fieldnames=FIELDS);self.csv.writeheader()
        self.bridge=CvBridge();self.images={};self.writer=None;self.last_index=-1
        self.debug = cfg.get('debug_overlay', {})
        self.axis_length = max(4, int(self.debug.get('axis_length_px', 25)))
        # HighGUI is separate from cv_bridge; an OpenCV headless wheel cannot show windows.
        gui_lines=[line.strip() for line in cv2.getBuildInformation().splitlines() if line.strip().startswith('GUI:')]
        self.highgui_available=bool(gui_lines) and not any('NONE' in line for line in gui_lines)
        self.get_logger().info(f'OpenCV: {cv2.__file__} | {gui_lines} | DISPLAY={os.environ.get("DISPLAY", "unset")}')
        if self.show and (not self.highgui_available or not os.environ.get('DISPLAY')):
            self.get_logger().error('show_img=true but OpenCV HighGUI or DISPLAY is unavailable. '
                                    'Disabling live window; CSV and MP4 recording remain enabled.')
            self.show=False

        self.sub_img=self.create_subscription(SynchronizedImages,self.rt['input_topic'],self.on_images,qos_profile_sensor_data)
        self.sub_track=self.create_subscription(String,self.rt['tracking_topic'],self.on_tracking,qos_profile_sensor_data)
        self.get_logger().info(f'IBVS display output={self.root} show={self.show}')
    def on_images(self,msg):
        if self.rt.get('require_ximea',True) and msg.source!='ximea':return
        idx=int(msg.frame_index)
        try:
            self.images[idx]=[self.bridge.imgmsg_to_cv2(m,desired_encoding='bgr8') for m in (msg.image1,msg.image2)]
            while len(self.images)>8:self.images.pop(next(iter(self.images)))
        except Exception as exc:self.get_logger().warning(f'Image conversion: {exc}')
    def on_tracking(self,msg):
        try:
            data=json.loads(msg.data);idx=int(data['frame_index'])
            for camera in ('cam1','cam2'):
                result=data[camera]
                for name in ('ball','racket'):
                    obj=result[name]
                    self.csv.writerow(dict(stamp_ns=data['stamp_ns'],frame_index=idx,camera=camera,
                        object=name,found=int(obj['found']),x=obj['x'],y=obj['y'],
                        score=obj.get('score'),marker_id=obj.get('marker_id'),marker_side=obj.get('side'),
                        reference_valid=obj.get('reference_valid'),processing_ms=result['processing_ms'],
                        sync_error_sec=data['sync_error_sec'],
                        method=obj.get('method', ''),
                        used_sides='|'.join(obj.get('used_sides', [])),
                        visible_sides='|'.join(obj.get('visible_sides', [])),
                        rejected_reason=obj.get('rejected_reason', '')))
            self.file.flush()
            frames=self.images.pop(idx,None)
            if frames is None:return
            for cam,frame in zip(('cam1','cam2'),frames):
                for label,color in (('ball',(0,255,0)),('racket',(0,170,255))):
                    obj=data[cam][label]
                    if label=='ball' and obj.get('bbox'):
                        x,y,w,h=map(int,obj['bbox']);cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
                    if label == 'racket':
                        self.draw_racket_debug(frame, obj)
                    if label=='racket' and obj.get('corners'):
                        pts=np.asarray(obj['corners'],dtype=np.int32).reshape(-1,1,2)
                        cv2.polylines(frame,[pts],True,color,2)
                    if obj['found']:
                        point=(round(obj['x']),round(obj['y']))
                        cv2.circle(frame,point,4,color,-1)
                        cv2.putText(frame,label,point,cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
                cv2.putText(frame,cam,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            height=min(f.shape[0] for f in frames)
            frames=[cv2.resize(f,(round(f.shape[1]*height/f.shape[0]),height)) for f in frames]
            dashboard=np.hstack(frames)
            if self.rt.get('record_video',True):
                if self.writer is None:
                    self.writer=cv2.VideoWriter(str(self.root/'tracking_dashboard.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),float(self.rt.get('dashboard_fps',30)),(dashboard.shape[1],dashboard.shape[0]))
                    if not self.writer.isOpened():raise RuntimeError('Failed to open dashboard writer')
                self.writer.write(dashboard)
            if self.show:
                try:
                    cv2.imshow('IBVS ball and racket tracking',dashboard)
                    cv2.waitKey(1)
                except cv2.error as error:
                    self.get_logger().error(f'HighGUI failed; continuing CSV/MP4 without window: {error}')
                    self.show=False
        except Exception as exc:self.get_logger().error(f'Display error: {exc}')
    def draw_racket_debug(self, frame, racket):
        """Overlay every detected marker, local XY axes and hitting center."""
        if not self.debug.get('enabled', True):
            return
        for marker in racket.get('markers', []):
            center = marker.get('center')
            corners = marker.get('corners')
            if center is None or corners is None:
                continue
            origin = tuple(int(round(v)) for v in center)
            pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
            cv2.polylines(frame, [np.rint(pts).astype(np.int32)], True, (255, 180, 0), 1)
            if self.debug.get('marker_centers', True):
                cv2.circle(frame, origin, 3, (255, 255, 0), -1)
                label = f"{marker.get('side', '?')}:{marker.get('marker_id', '?')} ({origin[0]},{origin[1]})"
                cv2.putText(frame, label, (origin[0] + 5, origin[1] - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 0), 1)
            if self.debug.get('marker_axes', True):
                # Local +X is red and +Y is green, derived from ArUco corners.
                ex = np.asarray(marker.get('axis_x', []), dtype=float)
                ey = np.asarray(marker.get('axis_y', []), dtype=float)
                if ex.shape != (2,) or ey.shape != (2,):
                    ex = (pts[1] + pts[2] - pts[0] - pts[3]) / 2
                    ey = (pts[0] + pts[1] - pts[2] - pts[3]) / 2
                for axis, color, label in ((ex, (0, 0, 255), 'x'),
                                           (ey, (0, 255, 0), 'y')):
                    norm = np.linalg.norm(axis)
                    if not np.isfinite(norm) or norm < 1e-6:
                        continue
                    tip = tuple(np.rint(np.asarray(origin) + axis / norm * self.axis_length).astype(int))
                    cv2.arrowedLine(frame, origin, tip, color, 2, tipLength=0.25)
                    cv2.putText(frame, label, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        if self.debug.get('hitting_center', True) and racket.get('found'):
            x, y = racket.get('x'), racket.get('y')
            if x is not None and y is not None and np.isfinite([x, y]).all():
                center = (round(x), round(y))
                cv2.drawMarker(frame, center, (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
                method = racket.get('method', 'unknown')
                cv2.putText(frame, f"hitting center ({center[0]},{center[1]}) {method}",
                            (max(0, center[0] - 70), max(14, center[1] - 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1)

    def destroy_node(self):
        if self.writer is not None:self.writer.release()
        self.file.close()
        if self.show and self.highgui_available:
            try:cv2.destroyAllWindows()
            except cv2.error:pass
        return super().destroy_node()
def main():
    rclpy.init();node=DisplayNode()
    try:rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()

```

--- 

## Tracking
- 1. template matching-based tracking (START WITH THIS) 
	- prepare several template images in `mpc_pkg/mpc_pkg/ibvs/template/` 
		- good for multiscale and rotational changes
	- `mpc_pkg/mpc_pkg/ibvs/template/ball/*.png` : ball
	- `mpc_pkg/mpc_pkg/ibvs/template/racket/*.png` : robot racket
- 2. Background subtraction (BGS) and Optical flow-based extraction. (NEXT)
	- segmentation by combining two masks.
		- BGS-based difference segmentation
		- Optical flow-based dynamic object segmentation.


## Online Jacobian estimation
- Need to estimate jacobian matrix from robot joint velocity to image pixel-based velocity
$$
\left[u_{\mathrm{1}};v_{\mathrm{1}};u_{\mathrm{2}};v_{\mathrm{2}}\right] = \hat{J}_{\mathrm{ibvs}} \dot{\bm{\theta}}
$$

where 

- $u_{\mathrm{1}}, v_{\mathrm{1}} \in \mathbb{R}$ : x- and y-velocity in pixel for image 1
- $u_{\mathrm{2}}, v_{\mathrm{2}} \in \mathbb{R}$ : x- and y-velocity in pixel for image 2
- $\dot{\bm{\theta}} \in \mathbb{R}^{6}$	: robot (UR5e) joint velocity.
- $\hat{J}_{\mathrm{ibvs}}\in \mathbb{R}^{4 \times 6}$ : jacobian matrix to estimate. In the [paper](https://ieeexplore.ieee.org/document/4650615), this is estimated based on the iterative expo-
nentially weighted least square method as described in Eq.(8) and (9) in the paper.

## Procedure

Step 1 : Template Image Creation.
	- I have added several images in both `mpc_pkg/mpc_pkg/ibvs/template/ball/` and ``mpc_pkg/mpc_pkg/ibvs/template/racket/`.
	- I want to crop target region for template matching from the original ones, so please make an interactive selectROI() function for all the saved images, so that I can use them as candidate template images for runtime.
Step 2 : Runtime template matching.
	- Step 2.1 : **Offline video-based tracking**
	- Step 2.2 : **Runtime tracking** by linking with `can_pkg`
	- Score computation would be good with ZNCC.
	- $\theta_{\mathrm{ZNCC}}$ should be designated in yaml file, `/home/yuki/imitation_ws/src/mpc_pkg/config/ibvs.yaml`
	- Iteratively match the object with template images within `mpc_pkg/mpc_pkg/ibvs/template/ball/*.png` and ``mpc_pkg/mpc_pkg/ibvs/template/racket/*.png`, respectively. Please exclude child directories in finding template images. Template images should be retained in a list or like that to reduce time to load them.
	- Return the highest score position for the detected object.
	- The target object is assumed one, so after first object is detected, please limit the search region to the $\mathrm{Scale}_{\mathrm{search}} \times (w_{\mathrm{ROI}},h_{\mathrm{ROI}})$ around the preceding detected position. $(w_{\mathrm{ROI}},h_{\mathrm{ROI}})$ is the template image's width and height. If the object is lost, seach should be performed accross holistic image.
		- This mode should be selected in yaml file, `/home/yuki/imitation_ws/src/mpc_pkg/config/ibvs.yaml`.
			- $\mathrm{Scale}_{\mathrm{search}}$
			- `mode_detection : ROI_BASED # or HOLISTIC`
	- Image can be obtained from `cam_pkg/src/cam_publish_node`
	- Dashboard is also necessary to show the tracked state for ball and racket.
		- save as video after episode finishes
		- tracked results, estimated camera motion and actual robot racket motion should be saved too.
Step 3 : Online jacobian estimation.
	- designated reference target in the image, and robot control experiment.
Step 4 : Real-world deployment : 
	- ball and racket tracking.
	- hitting experiment.

## File Structure
```text
mpc_pkg/
└── mpc_pkg/
    └── ibvs/
        ├── create_ibvs_templates.py
        └──template/
			├── ball/
			├── racket/
			└── cropped/
				├── ball/
				│   ├── {001 ~ 010}_template.png
				├── racket/
				│   ├── {001 ~ 010}_template.png
				├── crop_manifest.csv
				└── crop_manifest.json
```