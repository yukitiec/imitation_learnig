# Refactoring of Imitation learning training files.

- **Model architecture**
	- `/act_pkg`, `/touch_pkg`, `/diffusion_pkg`, `/flow_pkg`
- **Model formulation**
	- Baseline : img + proprioception ($\bm{q}_{robot}$)
	- Wrench(a.k.a. Force)-conditioned : img + proprioception ($\bm{q}_{robot}$) + wrench ($\bm{f}_{\mathrm{EE}}{,}\bm{\tau}_{\mathrm{EE}}$)
	- Wrench(a.k.a. Force)-dreaming : img + proprioception ($\bm{q}_{robot}$) + wrench ($\bm{f}_{\mathrm{EE}}{,}\bm{\tau}_{\mathrm{EE}}$)
		- Input is same as the Wrench-conditioned, but in training future wrench and action chunk are predicted and used in compuation of loss function.
- **Image**
	- I am training the model in either way: 2-raw image `false` in `dataset.yaml`, 2-raw-2-optficalflow images `true` and `method: dis`. If `dis` is selected, optical flow images are created in real-time and fed into the model. Thus, four images are fed to the model.
```yaml
image_processing:
    enabled: true       # false means original two RGB cameras only
    method: dis         # none | dis
    dis:
      enabled: true
      baseline_frames: 3  # 0.05 s at 60 Hz
      preset: ULTRAFAST
      max_visual_motion_px: 40.0 # 10.0 < 20.0=30.0 = 40.0
```
- **What to care about**
	- In feeding input and outputing the results, preprocessing and postprocessing is essential, so please carefully check them.
	- Please leave original functionalities unless modifications are necessary.
	- Please fully refactor the files instead of revising partially or patch-like revisions.
	- Please refactor in human-readable way.
	- Please leave meaninful comments to improve readability.
- **Refactoring Process**
	- I will refactor each package one by one.
		1. (DONE) `act_pkg` 	: ACT-based model.
		2. (Now we are here) `touch_pkg`	: ACT-based model (Wrench-conditioned & Wrench-dreaming). 
		3. `diffusion_pkg`	: Temporal U-net based model with DDIM sampling.
		4. `flow_pkg`		: Temporal U-net based model with ODE sampling.
	- I will proceed with 2. `touch_pkg` refactoring.


## Reference 

### `/touch_pkg/config/dataset_force_act.yaml`
```yaml
dataset:
  raw_root: /workspace/datasets/raw
  prepared_root: /workspace/datasets/touch_step7
  fps: 60
  image_size: [512, 512]
  summary: /workspace/datasets/lerobot/force_conversion_summary.json
  include_augmented_training: true
  # Shared ACT DIS processor. none = two RGB; dis = two RGB plus two flow RGB.
  # ACT uses a shared visual backbone, not four independently trained CNNs.
  image_processing:
    enabled: true # false : if not use optflow. true : if use optflow.
    method: dis   # none : if not use optflow. dis : if use optflow.
    dis:
      enabled: true
      baseline_frames: 3  # 50 ms at 60 Hz
      preset: ULTRAFAST
      max_visual_motion_px: 40.0
      
  splits:
    train:
      repo_id: local/ur5e_batting_force_train
      output_root: /workspace/datasets/lerobot/ur5e_batting_force_train
      ranges: [[1, 100]]
    validation:
      repo_id: local/ur5e_batting_force_validation
      output_root: /workspace/datasets/lerobot/ur5e_batting_force_validation
      ranges: [[101, 124]]
```

### `/touch_pkg/config/step7_force_act.yaml`

```yaml
phase: 4
step: 7
method: force_conditioned_act

force_torque:
  dimension: 6
  frame: tool
  
  # Average the first 30 unloaded, stationary sensor samples.
  calibration_samples: 30

  # Use 1.0 initially unless the deployment buffer implements the identical
  # stateful filter used during offline preprocessing.
  # Current observation_buffer does not use EMA, so set low_pass_alpha = 1.0 unless any modification.
  # $F_t^{filtered}=\alpha F_t^{raw}+(1-\alpha)F_{t-1}^{filtered}$
  low_pass_alpha: 1.0 # EMA for force measurement
  # $f_{c}​ = \frac{f_{s}​​}{2 \pi} \cdot \cos^{−1}\left( 1−\frac{\alpha^{2}}{2(1−\alpha)} \right)$
  # $f_{c}$ : −3 dB cutoff frequency, $f_{s}$ sampling frequency, $\alpha$ : low_pass_alpha
  # low_pass_alpha at $f_{s}=$60 Hz. 
  # alpha=0.9     >> 25 Hz (Very responsive)
  # alpha=0.7     >> 13 Hz (Moderate filtering)
  # alpha = 0.5   >> 7 Hz (Stronger smoothing)
  # alpha = 0.3   >> 3.4 Hz  (Strong smoothing)

  clip_force_newton: 200.0 # force maximum value : 200 N
  clip_torque_newton_meter: 20.0 #torque maximum value : 20 N*m
  standardization_epsilon: 1.0e-6

dataset:
  raw_root: /workspace/datasets/raw
  prepared_root: /workspace/datasets/touch_step7
  state_features:
    - observation.q_robot
    - observation.ft
  output_state_feature: observation.state

  # F/T remains in calibrated physical units in the prepared dataset.
  # LeRobot ACT applies per-dimension MEAN_STD normalization once.
  normalization_owner: lerobot_act
  prestandardize_force_torque: false
  
  action_feature: action
  minimum_episodes: 2

  # should match `act_pkg/config/dataset.yaml`
  # q_robot remains the 6D proprioceptive state.
  action_source: q_gello_velocity  # or q_robot_velocity
  # Same ACT common.py 4th-order zero-phase filter.
  action_lowpass_hz: 5.0
  # Joint velocity clipping in rad/s.
  action_abs_limits: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]

policy:
  type: act
  implementation: act_pkg
  # chunksize, horizon describes how far the policy predicts into the future.
  # n_action_steps describes how many predicted actions are actually executed before switching to another prediction.
  # This is conceptually similar to receding-horizon model predictive control.
  chunk_size: 32 # 0.5 s for dynamic task.
  execution_horizon: 8 # execute 0.133-sec action
  output_dir: /workspace/outputs/touch/step7_force_act

# Step 8 placeholders. They remain disabled for Step 7.
touch_dreaming:
  enabled: false
  force_prediction_weight: 0.001
  tactile_latent_prediction_weight: 0.0
```

### `/touch_pkg/config/step8_force_dreaming.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train

  raw_root: /workspace/datasets/raw
  prepared_root: /workspace/datasets/touch_step7
  split_config: /workspace/src/touch_pkg/config/dataset_force_act.yaml

  # include augmented data.
  include_augmented_training: true

  fps: 60
  episode_ranges: [[1, 100]]

  # Must match dataset_force_act.yaml and the converted LeRobot features.
  # ACT uses a shared visual backbone for RGB and DIS optical flow.
  image_processing:
    enabled: true
    method: dis
    dis:
      enabled: true
      baseline_frames: 3 # 50 ms at 60 Hz
      preset: ULTRAFAST
      max_visual_motion_px: 40.0

model:
  # Start from the successfully trained Step 7 force-conditioned ACT policy.
  initial_policy: /workspace/outputs/touch/step7_force_act/seed_0/checkpoints/best
  horizon: 32 # actin chunk horizon
  execution_horizon: 8 # actually executed horizon : 0.133 seconds
  force_dim: 6 

  # For wrench-dreaming
  lambda_force: 0.002 
  # select from (0.0005,0.001,0.002,0.003,0.004,0.005,0.006,0.007,0.008,0.009,0.01, 0.05, 0.1)
  # 0.0005 : 	Very conservative auxiliary learning
  # 0.001 : Recommended starting point
  # 0.002 : Moderate alternative
  # 0.005 : Higher-priority force learning
  # 0.01  : 	Previously problematic
  # Weight of auxiliary future F/T prediction loss.
  # Force targets are standardized using training-set F/T statistics.
  # Smaller values prioritize action imitation.
  # Compare 0.0005, 0.001, 0.002 and 0.005.
  
  # Force-loss contribution ratio:
  #
  # R_F = lambda_force * L_force / (abs(L_ACT) + epsilon)
  #
  # This measures relative scalar loss contributions,
  # not the ratio of gradient magnitudes.
  #
  # Suggested initial diagnostic:
  # R_F < 0.01       Very small auxiliary contribution
  # R_F = 0.01-0.05  Conservative contribution
  # R_F = 0.05-0.10  Moderate contribution
  # R_F = 0.10-0.30  Increasing influence; monitor ACT loss
  # R_F > 0.30       Investigate possible interference
  
  tactile_enabled: false # tactile sensor is not used, so remove from the original HTD.
  lambda_tactile: 0.0 # no tactile information is used.

training:
  output_root: /workspace/outputs/touch/step8_force_dreaming
  device: cuda
  batch_size: 8
  num_workers: 4
  steps: 100000
  learning_rate: 0.00001 # if grad norm is over 10-> 0.00001 to 0.000005
  weight_decay: 0.0001
  max_grad_norm: 5.0 # range : 1–10
  precision: bf16 # BF16 avoids the narrow FP16 exponent range.
  log_every_steps: 1000
  checkpoint_every_steps: 25000

  wandb: true # register log to wandb
  wandb_project: ur5e-force-dreaming-act

  best_checkpoint:
    enabled: true
    metric: train_loss
    selection_mode: min

  best_window_steps: 100
```

### `/touch_pkg/config/train_force_act.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train

  # Must match dataset_force_act.yaml and the converted LeRobot features.
  # ACT uses a shared visual backbone for RGB and DIS optical flow.
  image_processing:
    enabled: true # if not use optical flow : false, and otherwise true
    method: dis   # if not use optical flow : none, and otherwise dis
    dis:
      enabled: true
      baseline_frames: 3 # 50 ms at 60 Hz
      preset: ULTRAFAST
      max_visual_motion_px: 40.0


policy:
  type: act
  chunk_size: 32 # effective horizon in CVAE training
  execution_horizon: 8 # actually executed horizon : 0.133 seconds at 60 Hz


training:
  batch_size: 8
  steps: 100000
  log_every_steps: 1000
  checkpoint_every_steps: 25000
  max_grad_norm: 1.0 # range : 1–5
  device: cuda
  precision: fp16
  wandb: true # register log to wandb

  # for saving of best checkpoints
  best_checkpoint:
    enabled: true
    metric: train_loss
    selection_mode: min


output:
  directory: /workspace/outputs/touch/step7_force_act
  job_name: ur5e_batting_force_act
  push_to_hub: false
```