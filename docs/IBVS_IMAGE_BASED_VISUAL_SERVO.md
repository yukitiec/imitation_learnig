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

#### Step 3.2 : Refinement of ball tracking
- template matching is too noisy.
- Alternative tracking implementation would be within the designated region,
- apply hough circle detection and `brightness` thresholding with `minimum size` is greater than 10 for width and height.
- circularity index is also required.
- add `detection_ball: ` `template_matching` (current version) or `circle` (new version)
- Please implement new `circle` detection method. 
	- parameters in `ibvs.yaml` : `brightness_circle=100`, `minimum_size_circle=10`, `circularity_circle=0.25`
	- ball refinement is not necessary for `circle` mode.
- need to implement : 
	- `ibvs/circle_detection.py`
- need to update:
	- `ibvs/runtime_core.py`
	- `config/ibvs.yaml` for `circle`
	- `tracking_node.py` not necessary to update I guess, but just for reference.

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

--- 

### 4. Real-world hitting experiments.
- Please create relevant files according to the specifications and reference files.
- Please leave original comments and functionalities if you do not need to update them.
- Please implemet in human-readable way.

### 4.1 Precise Ball Tracking
- Currently I am using only template matching to track the object.
- But it is too noisy for detection.
- Therefore, I need to elaborate on ball tracking method composing of three steps, some of which are optional according to `mpc_pkg/config/ibvs.yaml` file.
1. (Mandotory) Designate the search region using the selectROI() for the first image if there is no ROI file, `mpc_pkg/config/search_roi.csv` which includes `top,left,width,height`. If there is a relevant data in the file, skip this process.
	- search target object within the designated region.
2. (Mandotory) Template Matching : already implemented in `mpc_pkg/mpc_pkg/ibvs/template_matching.py`
	- get the matched template image and object bounding box.
3. (Optional) One of the demerits of template matching is sensitiveness to size change. Therefore, we will further incorporate background subtraction-based template image update if `refine_bgs` is `true` and `scale_refine_bgs` is greater than 1.0.
	- 3.1 Apply background subtraction (BGS) from the initial image for the search region which meets both designated region (Step 1) and the search region whose center is same as template matching-based center and widht and height are `scale_refine_bgs` times larger than those of template.
	- 3.2 extract the candidate bounding box by extracting contours, and compute the Intersection over Union (IoU) against the detected ROI. If the IoU is greater than `iou_regine_bgs`, update the bounding box to extracted region.
	- 3.3 futher options : If `replace_refine_bgs` is `true`, update the template image with the newly obtained one from 3.2 by segmenting the region from raw image.

- need to update: `mpc_pkg/mpc_pkg/ibvs/template_matching.py`, `mpc_pkg/mpc_pkg/ibvs/runtime_core.py`, `mpc_pkg/mpc_pkg/tracking_node.py`
- add new values to `mpc_pkg/config/ibvs.yaml`
	- `refine_bgs : true`, `scale_refine_bgs : 3.0`, `iou_regine_bgs : 0.25`, `replace_refine_bgs: true`

#### Process
1. Load or select the search ROI.
2. Perform template matching inside the ROI.
3. Apply optional fixed-reference background subtraction.
4. Extract candidate contours.
5. Calculate IoU against the template-matching bounding box.
6. Refine the bounding box when IoU exceeds the threshold.
7. Optionally replace the selected template.


### 4.2 Ball Flight Trajectory Prediction and Adaptive Robot Target Position Estimation.
- This is an **Adaptive Robot Target Pose Estimation** : `mpc_pkg/mpc_pkg/adaptive_target_node.py`
	- includes two functionalities from `mpc_pkg/mpc_pkg/ibvs/trajectory_prediction.py` and `mpc_pkg/mpc_pkg/ibvs/adjust_target.py`
- Ball flight trajectory prediction is mainly performed using least squares error method.
- Robot target pose is determined based on the current robot's racket and predicted trajectory.
	- The target position $(u,v)_{i,target}(k)$ of the robot head is set at the nearest point on the estimated trajectory from the current image position $(u,v)_{i,racket}(k)$. Here, $i$ is left or right, $k$ is the k-th sample image.
- To implement :
	- `mpc_pkg/mpc_pkg/adaptive_target_node.py`
	- `mpc_pkg/mpc_pkg/ibvs/trajectory_prediction.py`
	- `mpc_pkg/mpc_pkg/ibvs/adjust_target.py`
- Update :
	- `mpc_pkg/config/ibvs.yaml`
		- `trajectory_prediction:` `parabolic` or `conic`
		- `num_parabolic : 10`
	- `mpc_pkg/mpc_pkg/display_node.py`
		- overlay estimated flight trajectory and selected target on the images if exists.
		- Additionally, save data for these.

- subscribe the sequential ball's position in pixel.
- subscribe the robot racket's position in pixel for two images.
	- ``racket_pixels': self.latest.tolist() if self.latest is not None else None` published from `mpc_pkg/mpc_pkg/ibvs_control_node.py`
- publish `/ibvs/manual_target` for `ibvs_control_node.py`.

- Test Implementation up to 4.1 and 4.2 : modify `mpc_pkg/launch/tracking.larunch.py`

#### Flight trajectory prediction : `mpc_pkg/mpc_pkg/ibvs/trajectory_prediction.py`
- Ball's flight trajectory prediction in both left and right images.
- subscribe the sequential ball's position in pixel.
- two options are here : `trajectory_prediction: ` = `parabolic` or `conic`
	- `num_parabolic : 10`.
- if `parabolic` is chosen, continuously approximate the trajectory using the latest `num_parabolic` 2D samples. the number of samples should be greater than 3.
	- Based on  **Iterative Weighted Least Square Error** method
		- $a_{i} u(k)^{2} + b_{i} u(k) + c_{i} + v(k) = 0$ where $i$ is Left or Right, $u(k)$ and $v(k)$ are pixel x and y coordinates at time step k. $a_{i},b_{i},c_{i}$ are parameters to estimate.
- if `conic` is chose, approximate the trajectory using `parabolic` until `num_parabolic` samples are obtained.
	- Least Square Errors by the **Singular Value Decomposition**. Also employ weights for the observed data to reduce the contribution of a long past data.
	- $a_{i} u(k)^{2} + b_{i}u(k)v(k) + c_{i}v(k)^{2} + d_{i}u(k)+e_{i}v(k)+f_{i} = 0$ where $a_{i},b_{i},c_{i},d_{i},e_{i},f_{i}$ are paremeters to estimate.
- For the estimated parameters, the y-axes in both images point vertically downward. Therefore, the ball should move downward toward higher y-coordinates.
 - Therefore, $a_{i}$ should be negative in the above equation because $v(k) = - a_{i} u(k)^{2} ...$.

#### Compute the Robot Target Position in Piexl : `mpc_pkg/mpc_pkg/ibvs/adjust_target.py`
- subscribe the robot racket's position in pixel for two images.
	- ``racket_pixels': self.latest.tolist() if self.latest is not None else None` published from `mpc_pkg/mpc_pkg/ibvs_control_node.py`
	- If no racket's pixels is published, this module will sleep.
- By using the current racket position and the parameters of trajectory, compute the minimum distance along the curve.
- select the target position in pixel for both images.
- publish '/ibvs/manual_target' for `ibvs_control_node.py`.

### 4.3 Hit the ball
- Modify the `mpc_pkg/mpc_pkg/ibvs_control_node.py` to `mpc_pkg/mpc_pkg/ibvs_hit_control_node.py`
	- do not do warm-up in this file because I will use calibrated jacobian which is obtained in `ibvs_control_node.py`. Therefore, send the signal to `ur_pkg/src/ur_driver_node.py` to start `speedJ` control mode like 
	`ros2 service call /ibvs/set_pre_enable std_srvs/srv/SetBool '{data: true}'` and  `ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool '{data: true}'`. 
	- I will start from `ros2 service call /ibvs/set_active std_srvs/srv/SetBool '{data: true}'` for hitting the ball.
- subscribe the target position from `mpc_pkg/mpc_pkg/adaptive_target_node.py`.

- Test Implementation holistically : create `mpc_pkg/launch/hit_ibvs.larunch.py`

### Reference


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