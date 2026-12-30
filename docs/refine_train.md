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
		3. (Now we are here) `diffusion_pkg`	: Temporal U-net based model with DDIM sampling.
		4. `flow_pkg`		: Temporal U-net based model with ODE sampling.
	- I will proceed with 3. `diffusion_pkg` refactoring.


## Reference 

### `/diffusion_pkg/config/train_diffusion.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_ximea_train
  root: /workspace/datasets/lerobot/ur5e_batting_ximea_train

  # Converted by act_pkg.dataset_converter: two RGB + two DIS flow images.
  # if two original images      >> {enabled: false, method: none}
  # If use optical flow images  >> {enabled: true, method: dis}
  image_processing: {enabled: true, method: dis}

policy:
  horizon: 32 # effective horizon to predict. should be multiple of 2^3
  n_obs_steps: 2 
  n_action_steps: 8 # 0.133 seconds. actually executed number of action sequence
  num_inference_steps: 8 # number of inference steps for sampling
  noise_scheduler_type: DDIM
  down_dims: [512, 1024, 2048]
  shared_image_encoder: true # validation-only flag; not forwarded to LeRobot CLI
  # It was a choice for simple over complicated, mostly for speed of development. : https://github.com/huggingface/lerobot/issues/483
  # The LeRobot Diffusion implementation has historically used a shared RGB encoder across camera images. 
  # This was explicitly discussed by LeRobot maintainers
  
training:
  device: cuda
  batch_size: 8
  #learning_rate: 0.00001
  #weight_decay: 0.0001
  #max_grad_norm: 15.0
  steps: 100000
  log_every_steps: 1000
  checkpoint_every_steps: 25000
  
  wandb: true
  #wandb_project: ur5e-baseline-diffusion

  # for saving of best checkpoints
  best_checkpoint:
    enabled: true
    metric: train_loss
    selection_mode: min
  
output:
  directory: /workspace/outputs/diffusion/baseline
  job_name: ur5e_batting_diffusion
```

### `/diffusion_pkg/config/train_force_diffusion.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train
  
  # Converted by act_pkg.dataset_converter: two RGB + two DIS flow images.
  # if two original images      >> {enabled: false, method: none}
  # If use optical flow images  >> {enabled: true, method: dis}
  image_processing: {enabled: true, method: dis}

policy:
  horizon: 32 # effective horizon to predict. should be multiple of 2^3
  n_obs_steps: 2
  n_action_steps: 8 # 0.133 seconds. actually executed number of action sequence
  num_inference_steps: 8 # number of inference steps for sampling
  noise_scheduler_type: DDIM
  down_dims: [512, 1024, 2048]
  shared_image_encoder: true # validation-only flag; not forwarded to LeRobot CLI
  # It was a choice for simple over complicated, mostly for speed of development. : https://github.com/huggingface/lerobot/issues/483
  # The LeRobot Diffusion implementation has historically used a shared RGB encoder across camera images. 
  # This was explicitly discussed by LeRobot maintainers

training:
  device: cuda
  batch_size: 8
  #learning_rate: 0.00001
  #weight_decay: 0.0001
  #max_grad_norm: 15.0
  steps: 100000
  log_every_steps: 1000
  checkpoint_every_steps: 25000

  wandb: true
  #wandb_project: ur5e-force-diffusion

  # for saving of best checkpoints
  best_checkpoint:
    enabled: true
    metric: train_loss
    selection_mode: min
  
output:
  directory: /workspace/outputs/diffusion/force_conditioned
  job_name: ur5e_batting_force_diffusion
```

### `/diffusion_pkg/config/train_force_dreaming_diffusion.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train
  raw_root: /workspace/datasets/raw
  prepared_root: /workspace/datasets/touch_step7
  split_config: /workspace/src/touch_pkg/config/dataset_force_act.yaml
  include_augmented_training: true
  fps: 60

  # Converted by act_pkg.dataset_converter: two RGB + two DIS flow images.
  # if two original images      >> {enabled: false, method: none}
  # If use optical flow images  >> {enabled: true, method: dis}
  image_processing: {enabled: true, method: dis}

model:
  initial_policy: /workspace/outputs/diffusion/force_conditioned/seed_0/checkpoints/best
  horizon: 32 # effective horizon to predict.
  n_obs_steps: 2
  n_action_steps: 8 # 0.133 seconds. actually executed number of action sequence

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

  num_inference_steps: 8 # number of inference steps for sampling
  noise_scheduler_type: DDIM
  down_dims: [512, 1024, 2048]
  shared_image_encoder: true # validation-only flag; not forwarded to LeRobot CLI
  # It was a choice for simple over complicated, mostly for speed of development. : https://github.com/huggingface/lerobot/issues/483
  # The LeRobot Diffusion implementation has historically used a shared RGB encoder across camera images. 
  # This was explicitly discussed by LeRobot maintainers
  
training:
  output_root: /workspace/outputs/diffusion/force_dreaming
  device: cuda
  batch_size: 8
  num_workers: 4
  steps: 100000
  learning_rate: 0.00001
  weight_decay: 0.0001
  max_grad_norm: 1.0 # 1–5
  log_every_steps: 1000

  # Average the diffusion loss over the latest 100 steps.
  best_window_steps: 100

  checkpoint_every_steps: 25000

  wandb: true
  wandb_project: ur5e-force-dreaming-diffusion
  # Logs loss/R_F = lambda_force * loss_force / max(abs(loss_diffusion), 1e-8)
  # Logged at step 1, every log_every_steps, and final step.
```