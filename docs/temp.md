# Refactoring of Imitation learning-based controller for evaluation and deployment files.

- **Model architecture**
	- `/act_pkg`, `/touch_pkg`, `/diffusion_pkg`, `/flow_pkg`
- **Model formulation**
	- Baseline : img + proprioception ($\bm{q}_{robot}$)
	- Wrench(a.k.a. Force)-conditioned : img + proprioception ($\bm{q}_{robot}$) + wrench ($\bm{f}_{\mathrm{EE}}{,}\bm{\tau}_{\mathrm{EE}}$)
	- Wrench(a.k.a. Force)-dreaming : img + proprioception ($\bm{q}_{robot}$) + wrench ($\bm{f}_{\mathrm{EE}}{,}\bm{\tau}_{\mathrm{EE}}$)
		- Input is same as the Wrench-conditioned, but in training future wrench and action chunk are predicted and used in compuation of loss function.
- **Image**
	- I am training the model in either way: 2-raw image `none` in `deploy_act.yaml`, 2-raw-2-optficalflow images `dis`. If `dis` is selected, optical flow images are created in real-time and fed into the model. Thus, four images are fed to the model.
```yaml
image_processing_method: dis # Use none for RGB-only checkpoints.
    dis_baseline_frames: 3
    dis_preset: ULTRAFAST
    dis_max_visual_motion_px: 40.0 # Must match dataset conversion.
    image_size: [512, 512]
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
```
- **Deploymen Architecture**
	- I am using asynchronous inference using multi-thread computation to reduce the delay caused by inference latency. : `AsyncDP_Mathematical_Description.md`
	- The latency is computed in real-time and adaptively select `prefetch_remaining` to judge when to start the inference.
	- When action chunks are overlapped, temporal weighting is applide across `blend_steps` using weighted function.
```yaml
prefetch_remaining: 1 # Fixed threshold; P95 latency may trigger earlier.
expected_sampling_latency_sec: 0.02
prefetch_margin_sec: 0.02
blend_steps: 3 # Smoothstep transition, nominally 50 ms at 60 Hz.
max_transition_jump: 0.5 # 6D joint velocity L2 difference [rad/s].
maximum_sampling_latency_sec: 0.15
```
	- keep this functionality.
- **What to care about**
	- In feeding input and outputing the results, preprocessing and postprocessing is essential, so please carefully check them.
	- I have modified `ur_pkg/src/ur_driver.cpp`, so if necessary, please refactor the corresponding parts in each imitation-learning package.
	- Please leave original functionalities unless modifications are necessary.
	- Please fully refactor the files instead of revising partially or patch-like revisions.
	- Please refactor in human-readable way.
	- Please leave meaninful comments to improve readability.
- **Refactoring Process**
	- I will refactor each package one by one.
		1. (DONE; both evaluation and deployment work well.)`act_pkg` 	: ACT-based model.
		2. (DONE; both evaluation and deployment work well.) `touch_pkg`	: ACT-based model.
		3. (DONE; both evaluation and deployment work well.) `diffusion_pkg`	: Temporal U-net based model with DDIM sampling.
		4. (NOW we are here) `flow_pkg`		: Temporal U-net based model with ODE sampling.
	- I will proceed with 4. `flow_pkg` refactoring. Please follow the revision procedures of `act_pkg`, `touch_pkg` and `diffusion_pkg`.


## Conditional flow matching command list
```markdown
## Evaluate (training container)

```bash
# Baseline
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml

# Force-conditioned
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force.yaml

# Force-dreaming
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml


flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml && flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force.yaml && flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml
```

## Runtime pipeline

```bash
# Terminal 1
ros2 run ur_pkg ur_driver_node --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml

# Terminal 2: one diffusion configuration
# Asynchronous version
# Baseline Flow Matching (CFM)
ros2 run flow_pkg flow_infer \
  --ros-args \
  --params-file \
  /workspace/src/flow_pkg/config/deploy_baseline.yaml

# Force-conditioned CFM
ros2 run flow_pkg flow_infer \
  --ros-args \
  --params-file \
  /workspace/src/flow_pkg/config/deploy_force.yaml

# Force Dreaming CFM
ros2 run flow_pkg flow_infer \
  --ros-args \
  --params-file \
  /workspace/src/flow_pkg/config/deploy_force_dreaming.yaml

# Terminal 4: unchanged model-independent filter
act_runner filter --ros-args --params-file /workspace/src/act_pkg/config/deploy_act.yaml
# Terminal 4: Dashboard, synchronized camera publishing, and logging
ros2 launch cam_pkg \
  camera_pipeline.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  consumer_config:=/workspace/src/cam_pkg/config/display_logger_qos.yaml \
  enable_logger:=true \
  enable_display:=true

#terminal 5 : Safe robot enable sequence (after /learning_controller/status shows ft_calibrated=true
#    and /learned_qdot_raw is steady at ~60 Hz)
ros2 service call /learning_controller/reset_stop std_srvs/srv/Trigger "{}"
ros2 service call /ur_driver/reset_software_stop std_srvs/srv/Trigger "{}"
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: true}"
ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool "{data: true}"
 
# Disarm (immediately stops ur_driver_node speedJ)
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: false}"

```

- Terminal 6 : 
	- Reset policy queues, and force calibration for force modes:
```bash
ros2 service call /diffusion_policy/reset std_srvs/srv/Trigger "{}"
```

```

## I need to elaborate on which metrics to use in evaluation of the model
- I will use 24 episodes for evaluation.
- 24 is composed of three settings:
    - 1~8 (episode idx = 101~108) : same four positions (a,b,c,d) as training but darker conditions (gain = 10 vs. trainining gain = 18-20)
    - 9~16 (episode idx = 109~116) : different four positions (e,f,g,h) from traing but the same brightness conditions (gain = 18)
    - 17~24 (episode idx = 117~124) : different four positions (e,f,g,h) and darker conditions (gain = 10)
- So, I wanna check the performance for 12 sub settings including two samples per setting in addition to holistic score.

## Metrics
- I consistently need 
	- (model-formulation-level evaluation) 
		1. reconstruction plots for each episode in EE pose, joint angle and wrench (optional only for wrench-dreaming).
		2. boxplots for 3 conditions across 1~24.
	- (holistic-level evaluation by using data of each formulation) 
		3. model-formulation-level (baseline, wrench, ) comparison using boxplots.
		- inter-model-level comparison using boxplots
			4. different backbone with the same formulation(baseline, wrench-conditioned, wrench-dreaming)
			5. different backbone with the best formulation within each backbone.


### 1. Overall joint angle reconstruction error
- Q1, median (Q2), Q3 and Q4 values for box plots using joint angle error at all time steps.

### 2. Hitting-time joint angle reconstruction error.
- Q1, median (Q2), Q3 and Q4 values for box plots using joint angle error at 2 seconds before and after hitting.
- hitting image frame is saved in `workspace/datasets/lerobots/image_frame_index.csv`

### 3. Overall end-effector (EE) pose error
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle at all time steps.
- need UR5e forward kinematics.
    - use `act_pkg/act_pkg/ur5e_fk.py` to compute EE pose
    - position & orientation error.

### 4. Hitting-time joint angle reconstruction error.
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle  at 2 seconds before and after hitting.
- hitting image frame is saved in `workspace/datasets/lerobots/image_frame_index.csv`
- need UR5e FK : use `act_pkg/act_pkg/ur5e_fk.py` to compute EE pose
    - position & orientation error.

### 5. (Optional) Wrench (Force/Torque) Prediction and Error
- Force/Torque Prediction error for force-dreaming.
- Q1, median (Q2), Q3 and Q4 values for box plots using wrench error at all time steps.

### 6. (Optional) Wrench (Force/Torque) Prediction and Error at hitting frame
- Force/Torque Prediction error for force-dreaming.
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle at 0.5 seconds before and after hitting.
- Peak value difference from the hitting timing

## Description Asyncronous Deployment
```markdown
# 4. Publication-ready mathematical description of AsyncDP
![Async. DP Inference (after 2nd)](async_dp_inference_2.png)

## Asynchronous Diffusion Policy with Latency-Aware Replanning and Smooth Trajectory Transitions

### 4.1 Overview

To improve the responsiveness of diffusion-based visuomotor control in dynamic robotic manipulation, we employ an asynchronous action-generation framework that decouples observation acquisition, policy inference, and robot command publication.

Unlike conventional chunk-based execution, where newly generated action sequences are applied only after the preceding chunk has been exhausted, the proposed framework supports latency-aware replanning and temporally aligned replacement of ongoing action sequences.

To mitigate command discontinuities caused by replacing previously generated trajectories, a short smoothstep transition is introduced between the currently executing and newly predicted action sequences.

The framework consists of three components:

1. Timestamped observation-history management.
2. Asynchronous diffusion-based action generation.
3. Latency-aware action scheduling with smooth trajectory transitions.

### 4.2 Timestamped observation history

Let the robot observation at discrete timestep $t$ be:

$$
\mathbf{o}_t = \left[\mathbf{q}_t,\mathbf{F}_t,\mathbf{I}_t\right]
$$

where:

- $\mathbf{q}_t\in\mathbb{R}^6$ denotes robot joint positions.
- $\mathbf{F}_t\in\mathbb{R}^6$ denotes force/torque measurements, when available.
- $\mathbf{I}_t$ denotes visual observations, including RGB images and optional optical-flow representations.

For the baseline policy, the force/torque component is omitted.

Given an observation horizon $N_o$, the policy maintains:

$$
\boxed{\mathcal{O}_t=\left\{\mathbf{o}_{t-N_o+1},\ldots,\mathbf{o}_t\right\}} \tag{1}
$$

The observation history is updated independently of the action-execution process.

This separation allows the policy to construct temporally consistent observation windows even when action generation and execution proceed at different rates.

### 4.3 Asynchronous diffusion-based action generation

The diffusion policy generates an action sequence conditioned on the observation history:

$$
\boxed{\hat{\mathbf{A}}_t=\pi_\theta(\mathcal{O}_t)} \tag{2}
$$

where:

$$
\hat{\mathbf{A}}_t=\left[\hat{\mathbf{a}}_{t|t},\hat{\mathbf{a}}_{t+1|t},\ldots,\hat{\mathbf{a}}_{t+N_a-1|t}\right]
$$

and $N_a$ denotes the action-execution horizon.

The notation $\hat{\mathbf{a}}_{t+k|t}$ represents the action intended for timestep $t+k$, predicted using observations available at timestep $t$.

The diffusion model generates the sequence through iterative denoising:

$$
\mathbf{A}^{(k-1)}=\mathcal{D}_\theta\left(\mathbf{A}^{(k)},k,\mathcal{O}_t\right) \tag{3}
$$

where $\mathcal{D}_\theta$ denotes the diffusion reverse-step operator, including the learned denoising network and scheduler.

Because diffusion inference involves multiple sequential denoising steps, its execution time may exceed one robot control interval.

We therefore execute policy inference in a dedicated worker, while the robot command publisher continues operating independently.

### 4.4 Latency-aware action alignment

Let:

- $t_o$ denote the timestamp associated with the observation used for inference.
- $t_c$ denote the current command-execution time.
- $\Delta t$ denote the nominal control interval.

The number of elapsed action intervals is:

$$
\boxed{k_{\mathrm{stale}}=\left\lfloor\frac{t_c-t_o}{\Delta t}\right\rfloor} \tag{4}
$$

The first executable action from the newly generated sequence is:

$$
\boxed{\hat{\mathbf{a}}_{t_o+k_{\mathrm{stale}}|t_o}} \tag{5}
$$

Actions preceding this index are discarded because their intended execution times have already elapsed.

The remaining action horizon is:

$$
\boxed{N_{\mathrm{remaining}}=\max\left(0,N_a-k_{\mathrm{stale}}\right)} \tag{6}
$$

This prevents newly generated trajectories from being executed with an additional delay corresponding to their inference latency.

**Implementation qualification:** Your current runtime uses monotonic observation-receipt time as $t_o$. The mathematical formulation assumes that this timestamp represents the intended action-sequence origin. Actual camera exposure timing must be calibrated before claiming exact sensor-to-action alignment.

### 4.5 Latency-aware prefetch scheduling

To initiate action generation before the currently executing sequence becomes exhausted, we introduce a latency-aware prefetch condition.

Let:

- $N_p$ denote the configured prefetch threshold.
- $T_{\mathrm{inf}}^{95}$ denote the estimated 95th-percentile inference latency.
- $T_m$ denote an additional scheduling margin.
- $f_c$ denote the nominal control frequency.

The effective prefetch threshold is:

$$
\boxed{N_p^{\mathrm{eff}}=\max\left(N_p,\left\lceil f_c\left(T_{\mathrm{inf}}^{95}+T_m\right)\right\rceil\right)} \tag{7}
$$

A new inference request is initiated when:

$$
\boxed{N_{\mathrm{remaining}}\leq N_p^{\mathrm{eff}}} \tag{8}
$$

provided that no inference request is already running and no pending action sequence is awaiting activation.

The latency estimate is updated using recent inference measurements.

This scheduling mechanism accounts for changes in GPU sampling time and reduces dependence on a fixed prefetch threshold.

### 4.6 Timestamp-aligned action replacement

Let $\mathbf{A}^{\mathrm{old}}$ denote the currently executing action sequence and $\mathbf{A}^{\mathrm{new}}$ denote a newly generated sequence.

When the new sequence becomes available, both trajectories are indexed according to the same intended execution time.

The corresponding actions are $\mathbf{a}_{\mathrm{old}}(t)$ and $\mathbf{a}_{\mathrm{new}}(t)$.

Before initiating a transition, the disagreement between the two predictions is evaluated:

$$
\boxed{d_t=\left\|\mathbf{a}_{\mathrm{new}}(t)-\mathbf{a}_{\mathrm{old}}(t)\right\|_2} \tag{9}
$$

A transition is permitted when:

$$
\boxed{d_t\leq d_{\max}} \tag{10}
$$

where $d_{\max}$ denotes the maximum admissible action disagreement.

This condition prevents a newly generated sequence from abruptly replacing the current trajectory when the predicted actions differ substantially.

It should be noted that $d_{\max}$ is a trajectory-transition threshold rather than a physical acceleration constraint.

### 4.7 Smoothstep trajectory transition

To preserve continuity during action replacement, the executed action is computed as:

$$
\boxed{\mathbf{a}_t=(1-\alpha_t)\mathbf{a}_{\mathrm{old}}(t)+\alpha_t\mathbf{a}_{\mathrm{new}}(t)} \tag{11}
$$

The transition coefficient is defined using the cubic smoothstep function:

$$
\boxed{\alpha_t=3s_t^2-2s_t^3} \tag{12}
$$

where:

$$
\boxed{s_t=\operatorname{clip}\left(\frac{t-t_s}{T_b},0,1\right)} \tag{13}
$$

Here:

- $t_s$ denotes the transition initiation time.
- $T_b$ denotes the blending duration.
- $\alpha_t\in[0,1]$ determines the contribution of the new trajectory.

The smoothstep function satisfies:

$$
\alpha(0)=0,\qquad \alpha(1)=1
$$

and:

$$
\alpha'(0)=0,\qquad \alpha'(1)=0
$$

These properties provide a gradual change in the relative contribution of the old and new predictions.

Unlike simple exponential averaging, the transition has a finite, explicitly defined duration.

The zero endpoint derivatives apply to the blending coefficient, not necessarily to the resulting robot velocity or acceleration. Physical motion constraints must still be enforced separately.

### 4.8 Robot command publication

The final action command is obtained from the blended trajectory:

$$
\boxed{\dot{\mathbf{q}}^{\,\mathrm{raw}}_t=\mathbf{a}_t} \tag{14}
$$

The raw predicted joint velocity is subsequently processed by an independent command-filtering module:

$$
\boxed{\dot{\mathbf{q}}^{\,\mathrm{cmd}}_t=\mathcal{F}\left(\dot{\mathbf{q}}^{\,\mathrm{raw}}_t\right)} \tag{15}
$$

where $\mathcal{F}$ represents the existing velocity-filtering and acceleration-limiting pipeline.

This separation allows the asynchronous policy scheduler to focus on prediction freshness and temporal continuity, while the command-filtering module enforces the configured motion limits.

# 5. Summary of the proposed design

## Manuscript-ready paragraph

**Asynchronous Diffusion Policy with Latency-Aware Action Scheduling.** To improve responsiveness in dynamic robotic manipulation, we employ an asynchronous diffusion-based action-generation framework that separates observation acquisition, policy inference, and action execution. A timestamped observation buffer maintains the most recent sensory measurements independently of the action scheduler, enabling the diffusion policy to generate action sequences conditioned on temporally consistent observation histories. To compensate for variable inference latency, newly generated sequences are aligned with the current execution timestep, and actions whose intended execution times have elapsed are discarded. Inference prefetching is initiated according to the remaining action horizon and an estimate of the upper-tail sampling latency. Rather than waiting for the current action sequence to finish, the scheduler permits timestamp-aligned replacement using a short smoothstep transition between overlapping predictions. A transition guard rejects replacements exhibiting excessive action disagreement, while an independent command-filtering module remains responsible for enforcing physical motion constraints. The resulting architecture is designed to balance prediction freshness and trajectory continuity without blocking robot command publication during diffusion inference.
```

## Reference

### `/flow_pkg/config/evaluate_baseline.yaml`
```yaml
# Evaluation uses held-out episodes 101-124, never the training split.
dataset:
  repo_id: local/ur5e_batting_ximea_validation
  root: /workspace/datasets/lerobot/ur5e_batting_ximea_validation
  raw_root: /workspace/datasets/raw
  fps: 60
  episode_ranges: [[101, 124]]
  # Match converted image features and the saved FlowPolicy config.
  # 2 raw imgs.
  #image_processing: {enabled: false, method: none}
  # 2 raw imgs + 2 optflow imgs
  image_processing: {enabled: true, method: dis}

evaluation:
  checkpoints:
    - /workspace/outputs/flow/baseline/seed_0/checkpoints/best
  device: cuda
  batch_size: 1
  # Same GELLO supervision and robot reconstruction conventions as ACT/DP.
  execution_steps: 8

  # Evaluation	Default reference	Alternative
  # Action velocity prediction	q_gello	q_robot
  # Joint-angle reconstruction	q_robot	q_gello
  # EE position and orientation	FK of q_robot	FK of q_gello
  # Joint acceleration	q_gello	q_robot
  references:
    action_prediction: q_gello
    joint_angle_reconstruction: q_robot
    acceleration: q_gello
  target_velocity_lowpass_hz: 5.0
  noise_seeds: [0, 1, 2, 3, 4]
  # Provide actual episode-to-position assignments, two per position.
  positions_csv: /workspace/src/act_pkg/config/evaluation_episode_positions.csv
  hit_csv: /workspace/datasets/raw/image_frame_index.csv
  output: /workspace/outputs/flow/baseline/evaluation/evaluation.json
  overwrite: true
  torch_num_threads: 2

```

### `/flow_pkg/config/evaluate_force.yaml`
```yaml
# Evaluation uses held-out episodes 101-124, never the training split.
dataset:
  repo_id: local/ur5e_batting_force_validation
  root: /workspace/datasets/lerobot/ur5e_batting_force_validation
  raw_root: /workspace/datasets/raw
  fps: 60
  episode_ranges: [[101, 124]]
  # Match converted image features and the saved FlowPolicy config.
  # 2 raw imgs.
  #image_processing: {enabled: false, method: none}
  # 2 raw imgs + 2 optflow imgs
  image_processing: {enabled: true, method: dis}

evaluation:
  checkpoints:
    - /workspace/outputs/flow/force/seed_0/checkpoints/best
  device: cuda
  batch_size: 1
  # Same GELLO supervision and robot reconstruction conventions as ACT/DP.
  execution_steps: 8

  # Evaluation	Default reference	Alternative
  # Action velocity prediction	q_gello	q_robot
  # Joint-angle reconstruction	q_robot	q_gello
  # EE position and orientation	FK of q_robot	FK of q_gello
  # Joint acceleration	q_gello	q_robot
  references:
    action_prediction: q_gello
    joint_angle_reconstruction: q_robot
    acceleration: q_gello
  target_velocity_lowpass_hz: 5.0
  noise_seeds: [0, 1, 2, 3, 4]
  # Provide actual episode-to-position assignments, two per position.
  positions_csv: /workspace/src/act_pkg/config/evaluation_episode_positions.csv
  hit_csv: /workspace/datasets/raw/image_frame_index.csv
  output: /workspace/outputs/flow/force/evaluation/evaluation.json
  overwrite: true
  torch_num_threads: 2

```

### `/flow_pkg/config/evaluate_force_dreaming.yaml`
```yaml
# Evaluation uses held-out episodes 101-124, never the training split.
dataset:
  repo_id: local/ur5e_batting_force_validation
  root: /workspace/datasets/lerobot/ur5e_batting_force_validation
  raw_root: /workspace/datasets/raw
  fps: 60
  episode_ranges: [[101, 124]]
  # Match converted image features and the saved FlowPolicy config.
  # 2 raw imgs.
  #image_processing: {enabled: false, method: none}
  # 2 raw imgs + 2 optflow imgs
  image_processing: {enabled: true, method: dis}

evaluation:
  checkpoints:
    - /workspace/outputs/flow/force_dreaming/lambda_0.5/seed_0/checkpoints/best
  device: cuda
  batch_size: 1
  # Same GELLO supervision and robot reconstruction conventions as ACT/DP.
  execution_steps: 8

  # Evaluation	Default reference	Alternative
  # Action velocity prediction	q_gello	q_robot
  # Joint-angle reconstruction	q_robot	q_gello
  # EE position and orientation	FK of q_robot	FK of q_gello
  # Joint acceleration	q_gello	q_robot
  references:
    action_prediction: q_gello
    joint_angle_reconstruction: q_robot
    acceleration: q_gello
  target_velocity_lowpass_hz: 5.0
  noise_seeds: [0, 1, 2, 3, 4]
  # Provide actual episode-to-position assignments, two per position.
  positions_csv: /workspace/src/act_pkg/config/evaluation_episode_positions.csv
  hit_csv: /workspace/datasets/raw/image_frame_index.csv
  output: /workspace/outputs/flow/force_dreaming/lambda_0.5/evaluation/evaluation.json
  overwrite: true
  torch_num_threads: 2

```