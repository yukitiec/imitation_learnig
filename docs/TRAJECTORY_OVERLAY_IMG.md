# Image with predicted trajectory overlaid on the image

# Quick RUN
- Docker images
```bash
# launch docker image
python3 scripts/launch.py training --keep

# when several docker images are already running.
docker exec -it imitation_training_touch bash
```
```bash
# 1. Verify detections + descending parabolic trajectory (a > 0) + full timing CSV
python3 -m act_pkg.scripts.test_trajectory_overlay \
  --root /workspace/datasets/raw/episode_000102/images \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --ibvs-config /workspace/src/mpc_pkg/config/ibvs_blend.yaml \
  --output /workspace/outputs/trajectory_overlay_with_det.mp4 \
  --save-frames-dir /workspace/outputs/overlay_frames_det \
  --timing-csv /workspace/outputs/overlay_timing.csv

# 2. Preview exact training-time look (sampled future points only, no boxes/labels)
python3 -m act_pkg.scripts.test_trajectory_overlay \
  --root /workspace/datasets/raw/episode_000102/images \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --ibvs-config /workspace/src/mpc_pkg/config/ibvs_blend.yaml \
  --output /workspace/outputs/trajectory_overlay_clean.mp4 \
  --no-draw-detections \
  --no-draw-labels \
  --forward-only \
  --point-spacing-px 20
```

- Currently, I am training the models in two ways:
	- `dis` or `none`
		- `dis` : 2-raw images + 2 corresponding optical flow images.
		- `none`: 2-raw images
- `act_pkg/config/dataset.yaml`
```yaml
dataset:
  # --- Image Processing (2-RGB vs. 2-RGB + 2-DIS Optical Flow) ---
  # Standard LeRobot ACT applies a shared RGB backbone across all image keys
  # while keeping camera/flow feature tokens separate.
  image_processing:
    enabled: true       # false -> 2 raw RGB cameras only; true -> +2 flow streams
    method: dis         # none | dis
    dis:
      enabled: true
      baseline_frames: 3         # 0.05 s temporal baseline at 60 Hz
      preset: ULTRAFAST
      max_visual_motion_px: 40.0 # Saturation scale for flow-to-RGB encoding
```

- In addition to the current implementation, I am thinking of new `image_processing`, `ibvs` which overlays predicted trajectory on the image to promote robot proactive motion considering the future trajectory of the target object.
- `ibvs` is inspired by the Image-Based Visual Servo (IBVS), which is composed of multiple object tracking based on template matching and hungarian assignment, and trajectory prediction based on parabolic approximation.
	- Almost everything is implemented in `mpc_pkg/mpc_pkg/{adaptive_target_node.py, tracking_node.py}` and `mpc_pkg/mpc_pkg/ibvs/*.py`.

	- In the runtime tracking and trajectory prediction, I limit the search roi to reduce the noisy detections.
	- In runtime deployment, I also use `adjust_target.py` to estimate the robot target pose adaptively, but in training the model, I do not want to limit the hitting point in trainig the model. THerefore, I will just overlay predicted trajectory as sampled points.
	- First, to check the validity of this overlay for training the model, I want to implement `act_pkg/act_pkg/test_trajectory_overlay.py` to check the processing speed and actualy image with predicted trajectory and detected object bounding box in the same way as `test_img_process.py`.
	- To verify the processing speed too, I want to verify the processing speed from obtaining image to complete image processing including overlaying trajectory and detected object bounding box (optional), and actual created images.
	- whether detected objects are drawn or not determined by arguments.

# What to care about
- First, please implement`act_pkg/act_pkg/test_trajectory_overlay.py` and its required files to verify the validity of the system.
- Overall implementations can be imported from `mpb_pkg/mpc_pkb/ibvs/*`. 
- When implementing files, please make the files modular-style, so that I can use this for future dataset creation, training, evaluation and deployment.
- Please leave original comments

