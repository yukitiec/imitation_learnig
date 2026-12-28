# Camera-Selectable Image-Based Visual Servoing of a UR5e Racket: Online Jacobian Identification, Static Target Reaching, and Prediction-Gated Hitting

> **Manuscript status.** This is a methods-oriented draft derived from the supplied configuration, controller implementations, and development notes. It distinguishes implemented behavior from proposed or unverified capabilities. Replace all bracketed experimental placeholders with measured data before submission. No numerical experimental outcomes or certified safety claims are asserted.

## Abstract (draft)

We describe an image-based visual servoing (IBVS) architecture for a six-degree-of-freedom UR5e equipped with a racket and observed by two synchronized XIMEA cameras. Racket image features are estimated from front/back ArUco markers, while a moving ball is detected using configurable template matching or circle detection. A local image Jacobian mapping joint increments to camera-plane feature increments is identified through per-camera recursive least squares (RLS) using timestamp-aligned joint and image observations. The controller selects calibrated, currently available cameras and computes bounded joint-velocity commands using damped least squares. A supervised static-target-reaching mode supports calibration and validation. A separate hitting mode accepts fresh, prediction-gated image targets derived from tracked ball trajectories, and implements explicit IDLE, PRE_ENABLE, ARMED, ACTIVE, and STOPPING phases. Image loss causes an immediate zero-velocity command and a bounded recovery interval, after which the controller requests driver disable. The architecture avoids reliance on an explicit metric reconstruction of the racket and ball for the image-space feedback law, but does not by itself establish collision avoidance, hitting-plane orientation, or successful interception. Quantitative validation of tracking, calibration, latency, and hitting performance remains necessary.

## 1. Scope, task definition, and contributions

The system contains **two distinct experimental tasks**:

1. **Static, manually specified image-target reaching (implemented and reportedly exercised):** an operator selects target ROIs in one or both camera images; the racket reference is servoed toward the ROI centers.
2. **Moving-ball hitting (implemented as a prediction-gated controller, not established as experimentally successful by the supplied evidence):** image-space ball trajectory estimates generate candidate racket targets, which may activate servo control only after prediction and driver gates pass.

The proposed methodological contributions are: (i) camera-selectable IBVS using a canonical 4-by-6 image Jacobian with 2-by-6 per-camera blocks; (ii) timestamp-aligned, per-camera online identification and saved calibration reuse; (iii) direct image-space target generation for a racket-mounted UR5e; and (iv) a supervised command-ownership and tracking-loss state machine. These are **system-design contributions**, not yet substantiated novelty claims relative to all prior work.

### System architecture

- **Sensing:** two synchronized XIMEA image streams via `/camera/synchronized_images`.
- **Racket reference:** ArUco-based projected hitting-plane reference, with active marker IDs 0 (back) and 1 (front), approximately 11 cm square. Earlier five-marker and small top/side-marker configurations are historical designs, not the current two-marker setup.
- **Ball reference:** template matching with optional background-subtraction refinement, or brightness/circularity-based circle detection.
- **Tracking output:** `/ibvs/tracking_json` containing image timestamps and per-camera pixel measurements.
- **Joint feedback:** `/q_robot` from the UR driver, with UR5e joint-name ordering.
- **Calibration:** `online_jacobian_estimator.py`, saved at `outputs/ibvs_runtime/calibrated_jacobian.yaml`.
- **Static control:** `ibvs_control_node.py` and manually selected `/ibvs/manual_target`.
- **Prediction:** `adaptive_target_node.py` and `/ibvs/adaptive_prediction`.
- **Hitting control:** `ibvs_hit_control_node.py`.
- **Actuation:** `/robot_qdot_cmd` to `ur_driver_node.cpp`, which owns RTDE `speedJ` and startup `moveJ` operations.

## 2. Image-space sensing and feature construction

For camera index $i\in\{1,2\}$, define the observed racket reference $\mathbf s_i(t)=[u_i(t),v_i(t)]^\top\in\mathbb R^2$. The canonical stacked feature is

$$\mathbf s(t)=\begin{bmatrix}\mathbf s_1(t)\\\mathbf s_2(t)\end{bmatrix}\in\mathbb R^4.$$

The image coordinates represent a projected racket reference estimated from a detected front or back marker. **The marker center is not automatically the physical center of mass, true contact point, or racket-plane orientation.** Camera-dependent marker priorities and optional pixel offsets must be documented for reproducibility.

For a selected camera subset $\mathcal C\subseteq\{1,2\}$, the measured feature and target are $\mathbf s_{\mathcal C}=S_{\mathcal C}\mathbf s$ and $\mathbf s^*_{\mathcal C}=S_{\mathcal C}\mathbf s^*$, where $S_{\mathcal C}$ selects the corresponding rows. Thus $m=2|\mathcal C|\in\{2,4\}$. The static target is the center of a manually selected image ROI; the hitting target is derived from a prediction message and is **not** the manual target.

### 2.1 Ball tracking

Template matching tests cached cropped templates within a configured search region and accepts a detection when the zero-mean normalized cross-correlation (ZNCC) passes a threshold:

$$\max_j\operatorname{ZNCC}(I_{\mathrm{ROI}},T_j)\ge\theta_{\mathrm{ZNCC}}.$$

A greedy first-acceptable-template option trades exhaustive scoring for speed. HOLISTIC and ROI_BASED search modes are configurable; ROI-based search can lock onto a wrong object. Optional fixed-reference background subtraction extracts contours within a region expanded around the template match, and adopts a candidate bounding box only if its intersection-over-union exceeds the configured threshold. Template replacement is optional and can induce drift. An alternative circle detector applies brightness, size, and circularity thresholds. Multi-object tracking associates detections over time, but association errors and occlusion remain failure modes.

### 2.2 Racket tracking

ArUco markers provide a more stable reference than appearance-only racket template matching under changing perspective and lighting. The active configuration prioritizes front/back markers and can use CLAHE (`high_contrast`) and tuned OpenCV detector parameters (`adaptiveThreshWinSizeMax`, `minMarkerPerimeterRate`). Detection confidence and marker switching should be evaluated experimentally. The method requires pixel coordinates only for IBVS, but metric camera geometry would be needed for independent 3-D contact and orientation verification.

## 3. Differential image kinematics

Let $\mathbf q\in\mathbb R^6$ be the UR5e joint angles. Locally,

$$\dot{\mathbf s}=J_{\mathrm{ibvs}}(\mathbf q)\dot{\mathbf q},\qquad J_{\mathrm{ibvs}}=\frac{\partial\mathbf s}{\partial\mathbf q}\in\mathbb R^{4\times6}.$$

The estimator uses **finite increments**, not the dimensionally incorrect relation $\mathbf s=J\dot{\mathbf q}$:

$$\Delta\mathbf q_k=\mathbf q(t_k)-\mathbf q(t_{k-1}),\qquad \Delta\mathbf s_{i,k}=\mathbf s_i(t_k)-\mathbf s_i(t_{k-1}),$$
$$\Delta\mathbf s_{i,k}\approx\hat J_{i,k-1}\Delta\mathbf q_k,\qquad \hat J_i\in\mathbb R^{2\times6}.$$

Joint states are interpolated between bracketing timestamped samples at the camera acquisition timestamp; unbounded extrapolation is not used. Frames without valid interpolation, sufficiently close temporal pairs, or adequate joint displacement are excluded. A 10 Hz first-order low-pass joint-velocity estimate is available for diagnostics, but the RLS regressors are **joint increments**.

## 4. Per-camera recursive least-squares identification

For each camera $i$, maintain an independently updated $\hat J_i\in\mathbb R^{2\times6}$ and $P_i\in\mathbb R^{6\times6}$. With forgetting factor $\rho\in(0,1]$, define

$$\mathbf r_{i,k}=\Delta\mathbf s_{i,k}-\hat J_{i,k-1}\Delta\mathbf q_k,$$
$$\mathbf g_{i,k}=\frac{P_{i,k-1}\Delta\mathbf q_k}{\rho+\Delta\mathbf q_k^\top P_{i,k-1}\Delta\mathbf q_k},$$
$$\hat J_{i,k}=\hat J_{i,k-1}+\mathbf r_{i,k}\mathbf g_{i,k}^\top,$$
$$P_{i,k}=\rho^{-1}\left(P_{i,k-1}-\mathbf g_{i,k}\Delta\mathbf q_k^\top P_{i,k-1}\right).$$

Initialize $\hat J_{i,0}=0_{2\times6}$ and $P_{i,0}=\gamma I_6$. The forgetting factor, covariance initialization, and minimum joint increment are read from `ibvs.yaml`; their deployed numerical values must be transcribed from the actual experiment configuration. The information matrix $H_i=\sum_k\Delta\mathbf q_k\Delta\mathbf q_k^\top$ supports an **excitation-rank** diagnostic. This rank is distinct from the image-Jacobian row rank. Readiness checks combine per-camera sample counts, excitation rank, and rank$(\hat J_i)=2$; the threshold `min_excitation_rank` must be reported with each experiment. A minimum sample-count criterion alone does not demonstrate a well-conditioned estimate.

A supervised UR-driver warm-up can generate low-amplitude joint motion while the manual IBVS controller is IDLE; the hitting controller **never** performs online warm-up. Saved calibration includes the 4-by-6 matrix, joint and feature order, units (pixel/radian), camera-specific counts and ranks. Calibration is reused only when its metadata and selected camera blocks satisfy readiness checks. Because the Jacobian is local, large changes in robot pose, camera geometry, marker placement, or racket attachment can invalidate it.

## 5. Camera selection and damped least-squares control

Let $\mathcal C_k$ denote the selected set of cameras with **valid racket tracking, a corresponding target, and a calibrated Jacobian block**. Supported modes are:

- `cam1`: use only camera 1;
- `cam2`: use only camera 2;
- `either`: use whichever eligible camera(s) are available;
- `both`: require both cameras simultaneously.

Define the selected Jacobian $\hat J_{\mathcal C}=S_{\mathcal C}\hat J\in\mathbb R^{m\times6}$, and image error $\mathbf e_{\mathcal C}=\mathbf s_{\mathcal C}-\mathbf s^*_{\mathcal C}$. The controller commands

$$\dot{\mathbf q}_{\mathrm{raw}}=-\lambda\hat J_{\mathcal C}^\top\left(\hat J_{\mathcal C}\hat J_{\mathcal C}^\top+\mu^2I_m\right)^{-1}\mathbf e_{\mathcal C}.$$

The gain $\lambda$, damping $\mu$, maximum joint velocity, and pixel tolerance are configured in `ibvs.yaml`; record the values used in each experiment. `IBVSController.compute` first checks finite dimensions and full row rank, returns zero when $\|\mathbf e_{\mathcal C}\|_2$ is within the configured pixel tolerance, and uniformly rescales the raw command if its peak absolute joint speed exceeds the controller maximum. The node then applies configured per-joint velocity limits and an inter-command acceleration slew limit:

$$\dot q_{j,k}=\operatorname{clip}\!\left(\dot q_{j,k}^{\mathrm{bounded}},\dot q_{j,k-1}-a_{j,\max}\Delta t,\dot q_{j,k-1}+a_{j,\max}\Delta t\right).$$

This is **joint-velocity control**, not direct position control, and does not enforce collision constraints or an independently validated stopping distance. Damping regularizes inversion but does not guarantee convergence under Jacobian bias. The theoretical image-error derivative is only locally decreasing under additional assumptions on $J\hat J^\top$; no global stability claim follows from the implementation.

## 6. Static target-reaching protocol

1. Start the UR driver and confirm exclusive ownership of RTDE motion; if `move_to_initial_on_start: true`, the driver, not the IBVS node, performs the startup `moveJ` to `init_joints`.
2. Synchronize cameras and inspect racket tracking, marker choice, timestamps, and dropped frames.
3. With the IBVS controller IDLE, collect supervised excitation using the UR driver's warm-up path if enabled. Save the Jacobian only after sample, rank, and residual checks.
4. Select manual image ROIs and verify that the desired target is present in the camera(s) required by the configured mode.
5. Request `/ibvs/set_pre_enable` to begin zero-velocity heartbeats; explicitly enable `/ur_driver/set_enabled` only after driver checks; then request `/ibvs/set_active`.
6. Log pixel errors, camera selection, estimated Jacobian, commanded joint velocities, joint states, latency, and stop reason. Stop at tolerance or on any invalid motion gate.

The manual controller has IDLE, PRE_ENABLE, ACTIVE, and STOPPING states. The supplied notes describe a static-reaching implementation and calibration procedure, but do not provide measured success rates or timing distributions.

## 7. Prediction-gated moving-ball hitting

### 7.1 Image-space trajectory prediction

Each camera tracks a sequence of ball centers $\mathbf b_{i,k}=[u_{i,k},v_{i,k}]^\top$. A parabolic image-plane model can be written

$$v_i(u)=-a_i u^2-b_i u-c_i,$$

and fitted over recent observations. A conic alternative is

$$a_i u^2+b_iuv+c_iv^2+d_i u+e_i v+f_i=0.$$

The supplied design calls for weighted least squares for parabolic fitting and SVD-based conic fitting. Image $v$ increases downward, but **the sign of a fitted quadratic coefficient alone is not a reliable test of downward velocity**; use time-ordered observations and estimated $\dot v_i$ to determine direction. The target-selection module proposes a point on the fitted image trajectory near the current racket reference. The exact cost function, admissible trajectory segment, temporal consistency across cameras, and whether both camera targets correspond to the same physical event must be specified and tested in the final implementation.

### 7.2 Prediction acceptance

The hitting controller consumes `/ibvs/adaptive_prediction`, not `/ibvs/manual_target`, and checks that publication is enabled, timestamps are recent and consistent with tracking, selected cameras are calibrated, targets are finite, and `time_to_target_sec` lies in the configured window. The hitting code defaults to a 0.15 s prediction-age threshold, a 0.05 to 2.0 s time-to-target window, and at least two accepted prediction frames; actual deployed values can differ according to `ibvs.yaml`. The controller requires fresh accepted predictions **after** explicit arming and remains zero-command in ARMED. Prediction acceptance is a gating heuristic, **not proof of feasible interception**.

### 7.3 Hitting state machine and loss handling

| Phase | Command policy | Transition or failure behavior |
|---|---|---|
| IDLE | No continuous qdot publication | Wait for supervised pre-enable; do not interfere with UR startup moveJ |
| PRE_ENABLE | Six zero joint velocities | Allows fresh-command handshake; rejects positioning ownership conflicts |
| ARMED | Six zero joint velocities | Wait for sufficient fresh accepted flight predictions and valid tracking |
| ACTIVE | Bounded DLS qdot only while all gates hold | Stop on target tolerance, invalid prediction, driver failure, or camera-set change |
| STOPPING | Zero qdot; asynchronous `/ur_driver/set_enabled` false | Wait for confirmed DISABLED |

In the latest tracking-loss refactor, ACTIVE checks driver freshness first, then image validity. On detected loss or stale image data it publishes six zeros immediately and starts a monotonic grace timer. Recovery requires consecutive fresh observations, valid prediction, and unchanged camera selection. If recovery fails within the configured grace period, the controller enters STOPPING and requests driver disable. The latest supplied hitting code defaults to a 0.05 s tracking-loss grace period, capped by its 0.20 s motion-image-age gate. A longer configured grace is also capped at that limit. **Zero velocity commands do not instantaneously stop a moving robot**, and actual braking behavior depends on the UR driver and hardware.

The current implementation does not explicitly model contact timing, racket-plane normal alignment, collision avoidance, or a reachable-set constraint. Accordingly, it is best described as **prediction-gated image-space target tracking for hitting experiments**, rather than a verified impact planner.

## 8. UR-driver integration and independent safety mechanisms

The UR driver uses RTDE `speedJ` for velocity control and exclusively owns initial-position `moveJ` and supervised warm-up `moveJ`. The driver exposes `/ur_driver/enabled`, `/ur_driver/motion_mode`, `/ur_driver/status`, and `/ur_driver/set_enabled`. Its supplied configuration uses `command_timeout_sec=0.25`, `require_fresh_command_before_enable=true`, `start_enabled=false`, `synchronize_with_filter=false`, and `move_to_initial_on_start=true` for the hitting configuration. Velocity commands are bounded in both the IBVS node and driver. The UR driver rejects enable requests during positioning, without a fresh command, or when stopped/not stationary.

Safety boundaries must be explicit: the supplied IBVS controller does **not** implement self-collision checking, environment collision checking, joint-position safe sets, contact-force regulation, or a certified safety filter. ROS software-stop and velocity watchdog mechanisms complement but do not replace hardware protective stops, emergency stop, risk assessment, and supervised trials.

## 9. Suggested evaluation design for the journal paper

### 9.1 Calibration identification

Report camera-specific sample count, excitation rank, singular values and condition number of each $\hat J_i$, held-out prediction error $\|\Delta\mathbf s_i-\hat J_i\Delta\mathbf q\|_2$, and repeatability across joint configurations. Compare per-camera and dual-camera models.

### 9.2 Static target reaching

For `cam1`, `cam2`, `either`, and `both` where calibration permits, report trial count, convergence rate, time-to-tolerance, terminal per-camera pixel error, maximum/95th-percentile joint speed, number of camera switches, and stop reasons. Use matched initial configurations and target sets where feasible.

### 9.3 Perception and latency

Report per-camera ball/racket detection precision and recall on annotated frames, center localization error in pixels, marker-switching error, outage lengths, camera synchronization error, processing-time median/p95/p99, and command publication gaps. Distinguish acquisition timestamps from callback arrival times.

### 9.4 Hitting experiments

Report prediction acceptance rate, predicted-versus-observed image crossing error, actual ball-racket contact rate, contact location, hit timing error, misses, false activations, and protective/software stops. Ground-truth 3-D impact location or high-speed video is recommended because image coincidence alone does not prove physical contact.

### 9.5 Ablations

Compare: one camera versus both; with/without background-subtraction refinement; HOLISTIC versus ROI_BASED template search; with/without per-camera calibration readiness; and tracking-loss grace versus immediate disable. Do not report simulated or illustrative values as measured results.

## 10. Implementation inventory and reproducibility

| File/module | Role |
|---|---|
| `mpc_pkg/config/ibvs.yaml` | Tracking, RLS, IBVS, prediction, and limits |
| `cam_pkg/src/cam_publish_node.cpp` | Synchronized XIMEA image publishing |
| `mpc_pkg/mpc_pkg/ibvs/create_ibvs_templates.py` | Interactive template crop creation |
| `mpc_pkg/mpc_pkg/ibvs/template_matching.py` | ZNCC ball detection and optional BGS refinement |
| `mpc_pkg/mpc_pkg/ibvs/circle_detection.py` | Alternative circle detector |
| `mpc_pkg/mpc_pkg/ibvs/aruco_detection.py` | Racket marker reference |
| `mpc_pkg/mpc_pkg/tracking_node.py` | Per-camera runtime tracking |
| `mpc_pkg/mpc_pkg/ibvs/online_jacobian_estimator.py` | Per-camera RLS and calibration serialization |
| `mpc_pkg/mpc_pkg/ibvs/ibvs_controller.py` | Variable-dimensional damped least-squares controller |
| `mpc_pkg/mpc_pkg/ibvs_control_node.py` | Static target reaching and calibration |
| `mpc_pkg/mpc_pkg/adaptive_target_node.py` | Image-space ball flight target proposals |
| `mpc_pkg/mpc_pkg/ibvs_hit_control_node.py` | Prediction-gated hitting state machine |
| `ur_pkg/src/ur_driver_node.cpp` | Exclusive UR RTDE motion and driver state machine |
| `ur_pkg/config/ur_driver.yaml` | Hardware command and startup parameters |

Record git commit IDs, ROS 2 Humble and OpenCV versions, camera calibration/synchronization settings, exposure/gain, robot TCP/racket mounting geometry, marker positions, template set, YAML snapshots, and exact run scripts in the reproducibility appendix.

## 11. Limitations and claims to avoid

1. The saved Jacobian is **local** and is not a globally accurate camera-robot model.
2. Image-plane racket reference is not necessarily the physical hitting point or plane orientation.
3. Single-view reaching is underconstrained for full 3-D positioning; dual-view coincidence adds constraints but does not independently certify collision-free motion.
4. Prediction targets from separate camera fits may not correspond to one feasible 3-D interception point without additional consistency checks.
5. Prediction validity, tracking recovery, and damped least squares do not guarantee stable, safe, or successful impacts.
6. The current controller does not implement an independent collision or reachable-set safety filter.
7. The user-supplied material supports successful static reaching in some camera modes, **not** quantitative hitting success or a formal stability theorem.

## References (verify bibliographic details before submission)

[1] *A Goal Oriented Just-In-Time Visual Servoing for Ball Catching Robot Arm*. User-supplied paper; bibliographic authors, venue, year, and DOI to be completed from the original PDF.

[2] K. Hosoda and M. Asada, “Versatile Visual Servoing without Knowledge of True Jacobian,” *Proceedings of IROS*, 1994, pp. 186–193 (bibliographic details should be verified against the published record).

[3] F. Chaumette and S. Hutchinson, “Visual Servo Control, Part I: Basic Approaches,” *IEEE Robotics & Automation Magazine*, 2006. Background reference; verify exact pages/DOI.

[4] F. Chaumette and S. Hutchinson, “Visual Servo Control, Part II: Advanced Approaches,” *IEEE Robotics & Automation Magazine*, 2007. Background reference; verify exact pages/DOI.
