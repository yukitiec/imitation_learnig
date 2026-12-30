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
		2. (DONE) `touch_pkg`	: ACT-based model (Wrench-conditioned & Wrench-dreaming). 
		3. (DONE) `diffusion_pkg`	: Temporal U-net based model with DDIM sampling.
		4. (Now we are here)`flow_pkg`		: Temporal U-net based model with ODE sampling.
	- I will proceed with 4. `flow_pkg` refactoring.


## Reference 

### `/flow_pkg/config/train_baseline.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_ximea_train
  root: /workspace/datasets/lerobot/ur5e_batting_ximea_train
  fps: 60
  # {false, none} : two raw images
  # {true, dis}   : two raw images + two optical flow images.
  image_processing:
    enabled: true
    method: dis

policy:
  state_dim: 6
  action_dim: 6
  horizon: 32 # effective horizon. ~ action chunk. should be multiple of 2^3
  n_obs_steps: 2
  n_action_steps: 8 # 0.133 sec. actually executed action sequences
  hidden_dim: 256
  image_dim: 128
  layers: 4
  ode_steps: 8 # ODE steps : {4 (fast, low-quality), 8, 16 (slow, high-quality)}
  force_dreaming: false 
  separate_rgb_encoders: false  # separate encoder for different cameras.
  shared_image_encoder: true # same encoder for (raw, img)

  normalization_mode: MIN_MAX # How to normalize action: MIN_MAX (recommended) or MEAN_STD

training:
  device: cuda
  batch_size: 8
  num_workers: 2 
  steps: 100000 # training steps
  lr: 0.0001
  grad_clip_norm: 1.0 # 1-5
  checkpoint_every_steps: 25000 # periodicity for the trained model to save.

  # how to determine the best model.
  best_metric: flow_loss
  best_window_steps: 100

  # W&B configuration
  wandb: true
  wandb_project: ur5e_flow_baseline_batting
  wandb_entity: null
  wandb_run_name: null
  wandb_mode: online
  log_every_steps: 1000

output:
  directory: /workspace/outputs/flow/baseline
```

### `/flow_pkg/config/train_force.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train
  fps: 60
  # {false, none} : two raw images
  # {true, dis}   : two raw images + two optical flow images.
  image_processing:
    enabled: true
    method: dis

policy:
  state_dim: 12
  action_dim: 6
  horizon: 32 # effective horizon. ~ action chunk. should be multiple of 2^3
  n_obs_steps: 2
  n_action_steps: 8 # actually executed action sequences
  hidden_dim: 256
  image_dim: 128
  layers: 4
  ode_steps: 8 # ODE steps : {4 (fast, low-quality), 8, 16 (slow, high-quality)}
  force_dreaming: false
  separate_rgb_encoders: false # separate encoder for different cameras.
  shared_image_encoder: true # same encoder for (raw, img)

  normalization_mode: MIN_MAX # How to normalize action: MIN_MAX (recommended) or MEAN_STD

training:
  device: cuda
  batch_size: 8
  num_workers: 2
  steps: 100000
  lr: 0.0001
  grad_clip_norm: 1.0 # 1-5
  checkpoint_every_steps: 25000

  # how to determine the best model.
  best_metric: flow_loss
  best_window_steps: 100
  
  # W&B configuration
  wandb: true
  wandb_project: ur5e_flow_force_batting
  wandb_entity: null
  wandb_run_name: null
  wandb_mode: online
  log_every_steps: 1000
  
output:
  directory: /workspace/outputs/flow/force
```
### `/flow_pkg/config/train_force_dreaming.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train
  fps: 60
  # {false, none} : two raw images
  # {true, dis}   : two raw images + two optical flow images.
  image_processing:
    enabled: true
    method: dis

policy:
  state_dim: 12
  action_dim: 6
  horizon: 32 # effective horizon. ~ action chunk. should be multiple of 2^3
  n_obs_steps: 2
  n_action_steps: 8 # actually executed action sequences
  hidden_dim: 256
  image_dim: 128
  layers: 4
  ode_steps: 8 # ODE steps : {4 (fast, low-quality), 8, 16 (slow, high-quality)}
  force_dreaming: true
  separate_rgb_encoders: false # separate encoder for different cameras.
  shared_image_encoder: true 

  normalization_mode: MIN_MAX # How to normalize action: MIN_MAX (recommended) or MEAN_STD

model:
  # Start from the successfully trained model
  initial_policy: /workspace/outputs/flow/force_conditioned/seed_0/checkpoints/best
  

training:
  device: cuda
  batch_size: 8
  num_workers: 2
  steps: 100000
  lr: 0.0001
  grad_clip_norm: 1.0 # 1–5
  checkpoint_every_steps: 25000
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

  # Recommended for force dreaming.
  # flow_loss 
  # because primary objective is reproducing the demonstrated robot trajectory. 
  # The auxiliary force loss should not determine which action policy is selected.
  best_metric: flow_loss
  best_window_steps: 100

  # W&B configuration
  wandb: true
  wandb_project: ur5e_flow_force_dreaming_batting
  wandb_entity: null
  wandb_run_name: null
  wandb_mode: online
  log_every_steps: 1000

output:
  directory: /workspace/outputs/flow/force_dreaming

```