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
- for ball tracking : `mpc_pkg/mpc_pkg/ibvs/template_matching.py`
- for racket tracking : `mpc_pkg/mpc_pkg/ibvs/aruco_detection.py` : need to implement
	- To enhance the robustness of hitting plane estimation, which is front side of the racket (horizontal coordinates of backside is same as the front, so I also use back side for hitting position adjustment), I have attached five aruco markers to back, front, top, right and left sides of the racket, and formulate how to compute the center of mass even when neighther front and back side is detected. Moreover, for camera 1 and camera 2, the point of view is different, so which aruco marker is prioritized is different, so I accordingly change the priority for each camera. Please fully refactor  `mpc_pkg/mpc_pkg/ibvs/aruco_detection.py`, `mpc_pkg/mpc_pkg/ibvs/runtime_core.py`, `mpc_pkg/tracking_node.py` and `mpc_pkg/config/ibvs.yaml` by referring to the attached specifications.
	I assume that Aruco marker detected center position corresponds to the center of marker, and xy-axis is always same as in the attached figures.
	- please leave original and meaningful comments, and maintain human-readable format
- `mpc_pkg/tracking_node.py` : need to implement
	- track ball and racket simultaneously.
		- ball detection by template matching is about 100 Hz.
		- aruco marker-based racket detection.
		- two threads are necessary for cam 1 and cam 2.
- `mpc_pkg/display_node.py` : need to implement
	- dashboard is displayed if `show_img : true` in `/mpc_pkg/config/ibvs.yaml`.
	- real-time data is saved.
		- tracked ball and racket pose transition in pixel.
		- for cam 1 and cam 2.
	- dashboard is saved with overlaid tracked bounding box and center position as .mp4 file.
- `cam_pkg/src/cam_publish_node.cpp` : already implemented.
	- synchronized images are published.
- `mpc_pkg/launch/tracking.launch.py` : need to implement
	- ros2 run three nodes.

- Build
```bash
cd /workspace && colcon build \
  --packages-select ur_pkg cam_pkg act_pkg touch_pkg flow_pkg diffusion_pkg mpc_pkg \
  --symlink-install

cd /workspace && colcon build \
  --packages-select  mpc_pkg \
  --symlink-install

source install/setup.bash
```
- Launch tracking module
```bash
ros2 launch mpc_pkg tracking.launch.py
```

#### Debugging
- Ball	Green	Bounding box and center
- ArUco boundary	Light blue	Detected marker outline
- ArUco center	Cyan	Center dot and pixel coordinates
- Marker local X-axis	Red	Directional arrow
- Marker local Y-axis	Green	Directional arrow
- Estimated hitting center	Magenta	Cross marker and pixel coordinates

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
Step 3 : If step 2 is not going well, change to Background subtraction (BGS) and Optical flow-based extraction.
Step 4 : Online jacobian estimation.
	- designated reference target in the image, and robot control experiment.
Step 5 : Real-world deployment : 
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