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
		2. (Now we are here) `touch_pkg`	: ACT-based model.
		3. `diffusion_pkg`	: Temporal U-net based model with DDIM sampling.
		4. `flow_pkg`		: Temporal U-net based model with ODE sampling.
	- I will proceed with 2. `touch_pkg` refactoring. Please follow the revision procedures of `act_pkg`


## TOUCH command list
```markdown
# Start Force Dreaming ACT

## Force-conditioned ACT
- Baseline ACT:
  - raw CSV
  → act_runner convert
  → observation.state=[q_robot]
  → /datasets/lerobot/ur5e_batting_ximea_train

- Force ACT:
  - raw CSV
  → touch_runner prepare
  → calibrated q_robot+F/T NPZ
  → touch_runner convert
  → observation.state=[q_robot, calibrated F/T]
  → /datasets/lerobot/ur5e_batting_force_train
### Start docker image

```bash
# runtime
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep

#training
cd ~/imitation_ws && python3 scripts/launch.py \
  training \
  --name imitation_training_touch \
  --keep
```

### One-time Python package setup in the training image

The updated launcher automatically runs editable installs for `act_pkg` and
`touch_pkg`. It does not use ROS or colcon.

```bash
cd ~/imitation_ws
python3 scripts/launch.py training -- \
  touch_runner --help
```

To open an interactive training shell:

```bash
cd ~/imitation_ws
python3 scripts/launch.py training \
  --name imitation_training_touch \
  --keep
```

### Build and source
- No building process is necessary in training Docker image
	- no ros
```bash
cd /workspace
set +u
source /opt/ros/humble/setup.bash
set -u
rm -rf build/touch_pkg install/touch_pkg
colcon build --symlink-install --packages-select touch_pkg --event-handlers console_direct+
set +u
source /workspace/install/setup.bash
set -u
```

### Prepare and validate

```bash
rm -rf /workspace/datasets/touch_step7

touch_runner prepare \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --raw-root /workspace/datasets/raw \
  --output-root /workspace/datasets/touch_step7 \
  --overwrite

touch_runner validate \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --raw-root /workspace/datasets/raw \
  --report /workspace/outputs/touch/step7_validation.json
```

### Convert the dedicated force splits

```bash
rm -rf \
  /workspace/datasets/lerobot/ur5e_batting_force_train \
  /workspace/datasets/lerobot/ur5e_batting_force_validation

touch_runner convert \
  --config /workspace/src/touch_pkg/config/dataset_force_act.yaml \
  --split all \
  --overwrite
```

### Full ensemble from the host

```bash
touch_runner train \
    --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
    --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
    --seed 0 \
    --overwrite

# Select the best model
touch_runner train \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
  --seed 0 \
  --select-best-only
  
# for seed in 0 1 2; do
for seed in 0 1 2; do
    touch_runner train \
    --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
    --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
    --seed "${seed}" \
    --overwrite
done
```

### Evaluate

```bash
# outside docker image
python3 scripts/launch.py training -- \
  touch_runner evaluate \
  --config /workspace/src/touch_pkg/config/evaluate_force_act.yaml \
  --step7-config \
  /workspace/src/touch_pkg/config/step7_force_act.yaml

# inside docker image
touch_runner evaluate \
  --config /workspace/src/touch_pkg/config/evaluate_force_act.yaml \
  --step7-config \
  /workspace/src/touch_pkg/config/step7_force_act.yaml
```

### Start Force-conditioned ACT

```bash
cd ~/imitation_ws && ./start_imitation_tmux.sh

# terminal 1 : run UR controller
ros2 run ur_pkg ur_driver_node \
  --ros-args \
  --params-file  /workspace/src/ur_pkg/config/ur_driver.yaml

#terminal 2 : ACT inference
act_runner infer \
  --ros-args \
  --params-file  /workspace/src/act_pkg/config/deploy_act.yaml

#terminal 3 : Filter ACT commands
act_runner filter \
  --ros-args \
  --params-file  /workspace/src/act_pkg/config/deploy_act.yaml

#terminal 4 : Dashboard, image capturing, logging
ros2 launch cam_pkg \
  data_collection.launch.py \
  config:=/workspace/src/cam_pkg/config/data_collection.yaml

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

#terminal 6: Monitor
ros2 topic hz /q_robot
ros2 topic hz /camera/synchronized_images
ros2 topic hz /learned_qdot_raw
ros2 topic hz /robot_qdot_cmd
```


### Build the ROS workspace
- Build the workspace
```bash
# Launch Docker image
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep

# Inside the docker
set +u && source /opt/ros/humble/setup.bash && set -u
cd /workspace && colcon build \
  --symlink-install \
  --packages-select touch_pkg \
  --event-handlers console_direct+

# Source
set +u && source /workspace/install/setup.bash && set -u

# Verification
touch_runner --help
# Expected : {validate,prepare,train}
```

### Build Docker Image
```bash
## build both training and inference
cd ~/imitation_ws && ./scripts/build_images.sh

# Training
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.training \
  --tag imitation-training:latest \
  .

## Runtime
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.runtime \
  --tag imitation-runtime:latest \
  .
```

## Force-dreaming ACT command list

### Data preparation and conversion

Step 8 reuses the Step 7 prepared and converted datasets. No new conversion is
required if these already exist and `observation.state` is `[12]`.

```bash
python3 scripts/launch.py training -- \
  touch_runner prepare \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --raw-root /workspace/datasets/raw \
  --output-root /workspace/datasets/touch_step7 \
  --overwrite

python3 scripts/launch.py training -- \
  touch_runner validate \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --raw-root /workspace/datasets/raw \
  --report /workspace/outputs/touch/step7_validation.json

python3 scripts/launch.py training -- \
  touch_runner convert \
  --config /workspace/src/touch_pkg/config/dataset_force_act.yaml \
  --split all \
  --overwrite
```

### Single training
- if the norm remains above 10 for nearly every batch after 500 to 1,000 steps, consider:
- `touch_pkg/config/step8_force_dreaming.yaml`
	- learning_rate: 5.0e-6 instead of:	learning_rate: 1.0e-5
```bash
python3 scripts/launch.py training -- \
  touch_runner dream-train \
  --config /workspace/src/touch_pkg/config/step8_force_dreaming.yaml \
  --seed 0 \
  --overwrite
```

### Lambda sweep without duplicate YAML files

Prefer one YAML plus a CLI override. Add `--lambda-force` to
`train_force_dreaming.py`; the CLI value should override `model.lambda_force`.
Then run:

```bash
cd ~/imitation_ws
for lambda_force in 0.01 0.05 0.1; do
  for seed in 0 1 2; do
    python3 scripts/launch.py training -- \
      touch_runner dream-train \
      --config /workspace/src/touch_pkg/config/step8_force_dreaming.yaml \
      --lambda-force "${lambda_force}" \
      --seed "${seed}" \
      --overwrite
  done
done

for lambda_force in 0.01 0.05 0.1; do
	touch_runner dream-train \
      --config /workspace/src/touch_pkg/config/step8_force_dreaming.yaml \
      --lambda-force "${lambda_force}" \
      --seed 0 \
      --overwrite
done
```

If the trainer does not yet accept `--lambda-force`, create three YAML files as
a temporary alternative. A CLI override is less error-prone.

## Action-policy evaluation
- Use the same `touch_runner evaluate` command and the same force validation dataset. 
- Point the evaluation YAML at the Step 8 `pretrained_model` checkpoints.
The auxiliary force head is not needed for action-policy metrics.

```bash
python3 scripts/launch.py training -- \
touch_runner dream-evaluate \
  --config /workspace/src/touch_pkg/config/evaluate_force_dreaming.yaml\
  --dataset-config /workspace/src/touch_pkg/config/dataset_force_act.yaml \
  --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml
```

Create `evaluate_force_dreaming.yaml` by copying `evaluate_force_act.yaml` and
changing only checkpoint paths, plot directory, and output JSON path.

## Real-time force ACT deployment

### Build once in the runtime image

```bash
cd ~/imitation_ws && python3 scripts/launch.py runtime --name imitation_runtime_touch --keep
```

```bash
set +u && source /opt/ros/humble/setup.bash && set -u

cd /workspace && colcon build --symlink-install \
  --packages-select ur_pkg cam_pkg act_pkg touch_pkg diffusion_pkg \
  --event-handlers console_direct+

set +u && source /workspace/install/setup.bash && set -u
```

- Launch Dockere Image
```bash
# on building
cd ~/imitation_ws && ./run_imitation.sh

# on deployment
cd ~/imitation_ws && ./start_imitation_tmux.sh
```

## Robot-enabled deployment

1. Set `physically_disabled: false` in the selected touch YAML.
2. Start the unchanged `act_pkg` filter with its validated safety parameters.

```bash
# Terminal 1
ros2 run ur_pkg ur_driver_node --ros-args \
  --params-file /workspace/src/ur_pkg/config/ur_driver.yaml

# Terminal 2, select one configuration
# Force Conditioned ACT
touch_runner infer --ros-args \
  --params-file /workspace/src/touch_pkg/config/deploy_force_act.yaml

# Force-Dreaming
touch_runner infer \
  --ros-args \
  --params-file /workspace/src/touch_pkg/config/deploy_force_dreaming.yaml

# Terminal 3, unchanged safety owner
act_runner filter \
  --ros-args \
  --params-file  /workspace/src/act_pkg/config/deploy_act.yaml

# Terminal 4
ros2 launch cam_pkg \
  camera_pipeline.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  consumer_config:=/workspace/src/cam_pkg/config/display_logger_qos.yaml \
  enable_logger:=true \
  enable_display:=true
```

Arm only after `/q_robot`, `/ur_ft`, images, raw predictions, status, and
uncertainty are finite and fresh:

```bash
ros2 service call /learning_controller/reset_stop std_srvs/srv/Trigger "{}"
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: true}"
```

Disarm:

```bash
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: false}"
```

Monitor:

```bash
ros2 topic hz /q_robot
ros2 topic hz /ur_ft
ros2 topic hz /camera/synchronized_images
ros2 topic hz /learned_qdot_raw
ros2 topic hz /robot_qdot_cmd
ros2 topic echo /learning_controller/status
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

### `touch_pkg/config/deploy_force_act.yaml`
```yaml
force_act_inference_node:
  ros__parameters:
    policy_mode: force_conditioned
    checkpoints: [/workspace/outputs/touch/step7_force_act/seed_0/checkpoints/best/]
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0
    prefetch_remaining: 1 # Fixed threshold; P95 latency may trigger earlier.
    expected_sampling_latency_sec: 0.02
    prefetch_margin_sec: 0.02
    blend_steps: 3 # Smoothstep transition, nominally 50 ms at 60 Hz.
    max_transition_jump: 0.5 # 6D joint velocity L2 difference [rad/s].
    maximum_sampling_latency_sec: 0.15
    maximum_plan_age_sec: 0.25
    image_processing_method: dis # Use none for RGB-only checkpoints.
    dis_baseline_frames: 3
    dis_preset: ULTRAFAST
    dis_max_visual_motion_px: 40.0 # Must match dataset conversion.
    image_size: [512, 512]
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    physically_disabled: true
    wrench_topic: /ur_ft
    ft_calibration_samples: 60
    calibration_max_force_std: 0.5
    calibration_max_torque_std: 0.05
    clip_force_newton: 200.0
    clip_torque_newton_meter: 20.0

```

### `/touch_pkg/config/deploy_force_dreaming.yaml`
```yaml
force_act_inference_node:
  ros__parameters:
    policy_mode: force_dreaming
    checkpoints: [/workspace/outputs/touch/step8_force_dreaming/lambda_0.1/seed_0/checkpoints/best]
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0
    prefetch_remaining: 1 # Fixed threshold; P95 latency may trigger earlier.
    expected_sampling_latency_sec: 0.02
    prefetch_margin_sec: 0.02
    blend_steps: 3 # Smoothstep transition, nominally 50 ms at 60 Hz.
    max_transition_jump: 0.5 # 6D joint velocity L2 difference [rad/s].
    maximum_sampling_latency_sec: 0.15
    maximum_plan_age_sec: 0.25
    image_processing_method: dis # Use none for RGB-only checkpoints.
    dis_baseline_frames: 3
    dis_preset: ULTRAFAST
    dis_max_visual_motion_px: 40.0 # Must match dataset conversion.
    image_size: [512, 512]
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    physically_disabled: true
    wrench_topic: /ur_ft
    ft_calibration_samples: 60
    calibration_max_force_std: 0.5
    calibration_max_torque_std: 0.05
    clip_force_newton: 200.0
    clip_torque_newton_meter: 20.0
```

### `/touch_pkg/config/evaluate_force_act.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_validation
  root: /workspace/datasets/lerobot/ur5e_batting_force_validation
  raw_root: /workspace/datasets/raw
  fps: 60
evaluation:
  checkpoints:
    - /workspace/outputs/touch/step7_force_act/seed_0/checkpoints/best
  training_stats_root: /workspace/datasets/lerobot/ur5e_batting_force_train
  device: cuda
  execution_steps: 8
  torch_num_threads: 2
  plot_samples_per_group: 10000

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
  action_abs_limits: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
  hit_csv: /workspace/datasets/raw/image_frame_index.csv
  positions_csv: /workspace/src/act_pkg/config/evaluation_episode_positions.csv
  output_directory: /workspace/outputs/touch/step7_force_act/evaluation_two_protocols
  overwrite: false
```

### `/touch_pkg/config/evaluate_force_dreaming.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_validation
  root: /workspace/datasets/lerobot/ur5e_batting_force_validation
  raw_root: /workspace/datasets/raw
  fps: 60
evaluation:
  checkpoints:
    - /workspace/outputs/touch/step8_force_dreaming/lambda_0.05/seed_0/checkpoints/best
  training_stats_root: /workspace/datasets/lerobot/ur5e_batting_force_train
  device: cuda
  execution_steps: 8
  torch_num_threads: 2
  plot_samples_per_group: 10000
  
  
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
  action_abs_limits: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
  hit_csv: /workspace/datasets/raw/image_frame_index.csv
  positions_csv: /workspace/src/act_pkg/config/evaluation_episode_positions.csv
  output_directory: /workspace/outputs/touch/step8_force_dreaming/lambda_0.05/evaluation_two_protocols
  overwrite: true
  # Wrench diagnostic uses recorded future actions in ACT VAE, not deployment inference.

```