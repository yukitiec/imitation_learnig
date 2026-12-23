# Image-based Visual Servo (IBVS)
- Image-based visual servo as local high-speed robot controller to enable the robot to hit the ball.
- Implementations are based on [this paper](https://ieeexplore.ieee.org/document/4650615)
- The holisitc schedule can be decomposed into five steps.
- Please next implement offline video-based tracking test
	- `mpc_pkg/mpc_pkg/ibvs/template_matching.py` 	: stand-alone template matching module.
	- `mpc_pkg/mpc_pkg/test/test_tracking.py`		: test file by loading video and apply template matching.
		- save tracked results by overlaying detected object using bounding box, object id, which is equivalent to matched object, and processing speed at FPS.
		- after all the processing finishes, save tracked position, bounding box size in separate figures.
			- x : time, y : x-/y-coordinate, width and height.
	- video is saved in `mpc_pkg/video/*.mp4`
		- Currently, `083_cam1.mp4`, `083_cam2.mp4`, `103_cam1.mp4`, `103_cam2.mp4`
		 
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
        └── template/
            ├── ball/
            │   ├── ball_01.png
            │   ├── ball_02.png
            │   └── ball_03.png
            └── racket/
                ├── racket_01.png
                ├── racket_02.png
                └── racket_03.png
```