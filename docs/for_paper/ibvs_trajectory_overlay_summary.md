# Image Processing for Imitation Learning: `none`, `dis`, and `ibvs` Trajectory Overlay

## Overview: Input Modes

Standard LeRobot ACT applies a shared RGB backbone across all image keys while keeping each camera/stream's feature tokens separate. In addition to the two existing training modes (`none` and `dis`), **`ibvs`** overlays the predicted parabolic ball trajectory directly onto each camera image to promote proactive robot motion toward the ball's future path.

| Mode (`image_processing.method`) | Streams Fed to Model | Visual / Temporal Cue | Extra Config / Runtime Notes |
| --- | --- | --- | --- |
| **`none`** | 2 raw RGB cameras (`image1`, `image2`) | Instantaneous appearance only (no explicit motion cue) | Set `image_processing.enabled: false` or `method: none` |
| **`dis`** | 2 raw RGB cameras + 2 DIS optical-flow RGB images | Short-term past velocity (`baseline_frames: 3`, 0.05 s at 60 Hz, `ULTRAFAST`, `max_visual_motion_px: 40.0`) | 4 total image keys through shared RGB backbone |
| **`ibvs`** | 2 RGB cameras with predicted trajectory overlaid in-frame | **Future** projected ball arc anchored at current tracked position | No extra flow stream; reuses `mpc_pkg.ibvs` without ROS2, ArUco, or `adjust_target.py` |
| `bgs` *(legacy)* | Background-subtraction debug mode | Multi-offset diffs (`baseline_frames: 30`, offsets 10/20/30) | Used only by `test_img_process.py` |

*(Currently, `act_pkg/config/dataset.yaml` keeps `method: dis` active until `ibvs` overlay validation is complete.)*

---

## Quick Run

### Docker Container

```bash
# launch docker image
python3 scripts/launch.py training --keep

# when several docker images are already running.
docker exec -it imitation_training_touch bash
```

### Verify `ibvs` Overlay & Latency

`--root` accepts either `<episode>` or `<episode>/images` (auto-resolves `images/` when present).

```bash
# 1. Verify detections + labels + parabolic trajectory (a > 0) + full timing CSV
python3 -m act_pkg.scripts.test_trajectory_overlay \
  --root /workspace/datasets/raw/episode_000102/images \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --ibvs-config /workspace/src/mpc_pkg/config/ibvs_blend.yaml \
  --output /workspace/outputs/trajectory_overlay_with_det.mp4 \
  --draw-detections \
  --draw-labels \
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

Useful optional CLI overrides for quick ablations (without editing YAML):
* `--[no-]require-positive-curvature`, `--[no-]require-descending`, `--min-downward-velocity-px-s`
* `--only-best-track`, `--num-points`, `--max-extrapolation-px`, `--render-style {points,polyline,both}`
* `--allow-full-frame`, `--parallel / --no-parallel`, `--fps`, `--max-frames`, `--show`

Outputs:
* **2×2 dashboard MP4** (`--output`): raw `image1` / `image2` (top) vs. overlaid `image1` / `image2` (bottom).
* **Overlaid PNG frames** (`--save-frames-dir`): saved under `<dir>/image1/*.png` and `<dir>/image2/*.png`.
* **Per-frame timing CSV** (`--timing-csv`): `read_ms`, `process_wall_ms`, `end_to_end_ms`, and per-camera `detect_ms`, `mot_ms`, `predict_ms`, `resize_ms`, `draw_ms`, `total_ms`, `tracks`, `curves`, `points` (plus terminal mean / p50 / p95 / max summary vs. 60 Hz = `16.67 ms/frame` and track rejection counts). Dashboard MP4 encoding and `cv2.imshow` are excluded from the latency measurements.

---

## How `ibvs` Mode Works

Inspired by the Image-Based Visual Servo (IBVS) pipeline in `mpc_pkg/mpc_pkg/{adaptive_target_node.py, tracking_node.py}` and `mpc_pkg/mpc_pkg/ibvs/*.py`, the overlay reuses the existing primitives directly with **no ROS2 (`rclpy` / `cv_bridge`), no ArUco racket tracking, and no `adjust_target.py` hitting-point constraint**:

1. **Detection & Search ROI (`template_matching.py`, `search_roi.py`):**
   * Reuses `TemplateMatcher` (cropped ball templates, ZNCC thresholding, candidate NMS) restricted by `search_roi.csv` to suppress noisy background detections.
   * `search_roi.csv` is used **strictly for detection and is never drawn** (legacy keys `draw_roi` and `roi_color_bgr` are ignored with a deprecation warning if present).
2. **Multi-Object Tracking (`association.py`):**
   * Reuses `BallMOT` (Hungarian assignment) with track confirmation and stale-track pruning.
3. **Trajectory Prediction (`trajectory_prediction.py`):**
   * Reuses `MultiTrackPredictor` (parabolic fit by default; optional `conic` contour fallback).
   * Runs detection, MOT, and fitting at **native camera resolution** (`detect_on_native: true`) so existing cropped templates, `search_roi.csv`, and pixel thresholds stay valid, then projects sampled points (and optional boxes) to `dataset.image_size` (`[512, 512]`).
4. **Trajectory Acceptance Criteria:**
   * Requires at least `min_fit_samples` (default `4`), valid finite parameters, and vertical parabolic RMSE `<= max_fit_rmse_px` (default `50.0` px).
   * **Does NOT require real-time downward motion (`require_descending: false`).** Ascending and near-apex tracks are accepted so the policy gets earlier lookahead.
   * **Requires positive parabolic curvature (`require_positive_curvature: true`)** for parabolic fits ($a > 0$ in $y = ax^2 + bx + c$, image $y$-axis downward), ensuring the fitted arc curves downward and is **projected to descend**.
   * `require_descending: true` and `min_downward_velocity_px_s` remain available as opt-in filters if stricter gating is ever needed.
5. **Unrestricted Point Sampling (No `adjust_target.py` Limit):**
   * Rather than estimating or clipping at a single adaptive hitting point, samples the fitted curve freely up to `max_extrapolation_px` (`400.0` px) within image bounds.
   * With `forward_only: true` and `include_tail_px: 0.0`, `pts[0]` anchors right on the ball's current tracked position and steps forward along the flight direction. For near-vertical trajectories (`|vx| < min_motion_u_px_s`), forward direction is inferred from `sign(dv/du * vy)` so ascending arcs continue smoothly over the apex into the projected descent.
   * Resamples evenly by arc length via `num_overlay_points` (upper cap when `point_spacing_px` is set; `0` disables the cap).

### Training vs. Debug Rendering (`draw_detections` & `draw_labels`)

* **Policy training & deployment (`draw_detections: false`, `draw_labels: false`):** Recommended. Omits noisy bounding boxes, unconfirmed tracks, and text labels so only fits passing tracking, RMSE, and $a > 0$ checks are drawn. High-contrast boxes can obscure motion blur, inject jitter when ZNCC dips, and encourage brittle detector-shortcut policies. When `forward_only: true`, enabling `fade_future_points: true` draws `pts[0]` largest and brightest while tapering future points (`-55%` brightness, `-35%` radius) to convey current position and direction cleanly without box clutter.
* **Offline verification (`draw_detections: true`, `draw_labels: true`):** Enabled via CLI for debugging videos to inspect bounding boxes, track IDs, ZNCC scores, parabolic RMSE, and rejection tags (`few_pts`, `bad_fit`, `rmse>...`, `a<=0`, `not_down`, `pruned`, `empty_curve`, `non_best`).

---

## Configuration (`act_pkg/config/dataset.yaml`)

Config precedence (lowest → highest):
1. `IBVSOverlayConfig` dataclass defaults (`act_pkg/act_pkg/trajectory_overlay.py`)
2. `ibvs_config` YAML (`mpc_pkg/config/ibvs_blend.yaml`)
3. Explicit overrides under `dataset.image_processing.ibvs`
4. CLI flags passed to `test_trajectory_overlay.py` (explicit `--ibvs-config` overrides `dataset.yaml`)

```yaml
dataset:
  # --- Image Processing (2-RGB vs. 2-RGB + 2-DIS Optical Flow / IBVS Overlay) ---
  # Standard LeRobot ACT applies a shared RGB backbone across all image keys
  # while keeping camera/flow feature tokens separate.
  image_processing:
    enabled: true       # false -> 2 raw RGB cameras only; true -> apply method below
    method: dis         # none | dis | bgs | ibvs (switch to 'ibvs' to enable overlay)
    dis:
      enabled: true
      baseline_frames: 3         # 0.05 s temporal baseline at 60 Hz
      preset: ULTRAFAST
      max_visual_motion_px: 40.0 # Saturation scale for flow-to-RGB encoding

    ibvs:
      ibvs_config: /workspace/src/mpc_pkg/config/ibvs_blend.yaml
      allow_full_frame: false

      # Trajectory acceptance: enforce a > 0 (projected to descend); do NOT require vy > 0
      require_positive_curvature: true
      require_descending: false
      min_downward_velocity_px_s: 0.0

      # Unrestricted sampling (no adjust_target.py / hitting-point cap)
      forward_only: true
      include_tail_px: 0.0
      min_motion_u_px_s: 15.0
      num_overlay_points: 24     # upper cap when point_spacing_px is set; 0 = unlimited
      point_spacing_px: null     # e.g., 20.0 for uniform arc-length spacing [px]
      max_extrapolation_px: 400.0
      only_best_track: false

      # Processing & rendering
      detect_on_native: true
      render_style: points       # points | polyline | both
      point_radius_px: 3
      line_thickness_px: 2
      trajectory_color_bgr: [0, 255, 255]
      fade_future_points: false  # recommended true when draw_detections is false
      color_by_track: false
      draw_detections: false     # false for clean policy inputs; true for debug
      draw_labels: false         # false for clean policy inputs; true for debug
```

*(Detector, MOT, predictor, and `curve_samples` defaults remain inherited from `ibvs_blend.yaml` unless explicitly overridden; `max_candidates` and `nms_iou` are overlay-only defaults.)*

---

## Modular Architecture (Dataset, Training, Eval & Deployment)

* **`act_pkg/act_pkg/trajectory_overlay.py`** — reusable, ROS-free core module:
  * `IBVSOverlayConfig`: validated config loader layering dataclass defaults, `ibvs_blend.yaml`, and `dataset.yaml` overrides (with deprecation warnings for removed ROI-drawing keys and `ValueError` on unknown keys).
  * `CameraTrajectoryOverlayProcessor`: stateful single-camera detector, Hungarian MOT, predictor, and renderer (`process_bgr()`, `process_rgb()`, `reset()`, `set_roi()`). `process_rgb()` converts RGB → BGR before matching so `TemplateMatcher` sees the exact same channel weights as live XIMEA deployment (`tracking_node.py` uses `desired_encoding='bgr8'`), then converts back to RGB.
  * `StereoTrajectoryOverlayProcessor`: synchronized `cam1` + `cam2` wrapper with optional 2-worker `ThreadPoolExecutor` (`parallel=True`), context-manager support, and episode-boundary `reset()`.
  * `TrajectoryOverlayResult` & `StageTiming`: per-frame diagnostics, scaled/source coordinates, and stage-by-stage millisecond timings.
* **`act_pkg/scripts/test_trajectory_overlay.py`** — offline verification and profiling dashboard matching `test_img_process.py`:
  * Loads synchronized `image1/` and `image2/` PNG pairs, measures end-to-end latency (image read through complete overlay, excluding MP4 encoding/display), writes optional overlaid frames and CSV timings, and prints throughput vs. 60 Hz budget and track rejection counts.

## Design Requirements Checklist

* Reuse `mpc_pkg/ibvs/*` primitives directly without duplicating tracking/prediction logic.
* Keep implementation modular so the same processors drop into offline dataset creation, online training, offline evaluation, and live ROS deployment (call `reset()` at each episode boundary).
* Control optional detection bounding-box and label rendering strictly via config/CLI flags (`--[no-]draw-detections`, `--[no-]draw-labels`).
* Profile full latency from image acquisition through overlay completion alongside visual inspection of saved frames and comparison video.
* Leave original inline comments intact in refactored configs and scripts.