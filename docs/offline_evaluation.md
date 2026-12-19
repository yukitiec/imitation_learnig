# Summary
- According to the update of `src/act_pkg`, `src/touch_pkg` and `diffusion_pkg`, please fully refactor the evaluation files in `src/flow_pkg`
- Please leave refactored comments even when you update files.

## I need to elaborate on which metrics to use in evaluation of the model
- I will use 24 episodes for evaluation.
- 24 is composed of three settings:
    - 1~8 (episode idx = 101~108) : same four positions (a,b,c,d) as training but darker conditions (gain = 10 vs. trainining gain = 18-20)
    - 9~16 (episode idx = 109~116) : different four positions (e,f,g,h) from traing but the same brightness conditions (gain = 18)
    - 17~24 (episode idx = 117~124) : different four positions (e,f,g,h) and darker conditions (gain = 10)
- So, I wanna check the performance for 12 sub settings including two samples per setting in addition to holistic score.

## Metrics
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

## Update on `/src/act_pkg`
2. Configure evaluation references

- In evaluate_act_two_protocols.yaml:
```yaml
evaluation:
  execution_steps: 8
 
  references:
    action_prediction: q_gello
    joint_angle_reconstruction: q_robot
    acceleration: q_gello
 
  target_velocity_lowpass_hz: 5.0
```
- These are the defaults I recommend for your GELLO-supervised UR5e experiments.
```text
Evaluation	Default reference	Alternative
Action velocity prediction	q_gello	q_robot
Joint-angle reconstruction	q_robot	q_gello
EE position and orientation	FK of q_robot	FK of q_gello
Joint acceleration	q_gello	q_robot
```

The reference settings affect evaluation targets, not the observations supplied to the policy.

### 3. What changed?
Action prediction

The evaluator now calculates the reference velocity from the selected joint trajectory:
$$
\dot{\mathbf q}_{ref}(t)
=
\frac{d\mathbf q_{ref}(t)}{dt}
$$
By default:
$$
\boxed{
E_{\mathrm{action}}=
\left\|
\hat{\dot{\mathbf q}}-\dot{\mathbf q}_{gello}
\right\|
}
$$
- This corrects the previous implementation, which used robot-derived velocity despite your GELLO-based training supervision.

- Joint-angle reconstruction

Predicted velocities are integrated from the initial configuration of the selected reference.

By default:
$$
\boxed{
E_{\mathrm{reconstruction}}=
\left\|
\hat{\mathbf q}-\mathbf q_{robot}
\right\|
}
$$
- The reconstructed trajectory also feeds the UR5e forward-kinematics calculations.

- Acceleration
	- Acceleration uses an independently selected reference:
$$
\ddot{\mathbf q}_{ref}(t)
=
\frac{d\dot{\mathbf q}_{ref}(t)}{dt}
$$
- The evaluator compares this with acceleration derived from predicted velocities.

- An optional low-pass filter is applied to reference velocities before calculating acceleration.

### 4. Modular structure

The updated implementation separates responsibilities:
```text
Module	Responsibility
evaluate_act.py	Teacher-forced and chunked-replay evaluation
evaluation_references.py	Reference selection and trajectory derivatives
evaluation_metrics.py	Reconstruction and FK errors
evaluation_conditions.py	Episode and position grouping
evaluation_plots.py	Statistical figures
```
- Both protocols continue to use the same reference configuration.

- The evaluator also reports GELLO-to-robot joint tracking discrepancy, helping distinguish imitation error from physical tracking differences.

### 5. Run

- Install the updated files in your ACT package and configure the actual episode-to-position mapping.
Then execute:
```bash
act_runner evaluate \
  --config /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml
```
The evaluator produces separate teacher-forced and chunked-replay results for:
```text
All 24 episodes
Three generalization conditions
Twelve position-condition subsettings
Overall and ±2-second impact windows
6. Validation status
Python syntax compilation: Passed
Reference configuration: Implemented
GELLO-based velocity target: Implemented
Independent acceleration reference: Implemented
Robot-based reconstruction: Preserved
Full LeRobot/CUDA evaluation: Not tested
```
- Important: This refactor covers the ACT two-protocol evaluator. It does not yet provide complete model-specific inference integration for Diffusion Policy, CFM, or force-dreaming wrench heads.

### Summary

The key correction is that action prediction accuracy now defaults to GELLO-derived velocity, consistent with training, while joint-angle and EE reconstruction remain referenced to the measured UR5e trajectory.

This makes the evaluation targets independently configurable and avoids conflating GELLO imitation accuracy with physical robot tracking accuracy.

## Referential Implementations or Files required to revise

### `/src/flow_pkg/config/evaluate_baseline.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_ximea_train
  root: /workspace/datasets/lerobot/ur5e_batting_ximea_train
  fps: 60
evaluation:
  checkpoints:
  - /workspace/outputs/flow/baseline/seed_0/checkpoints/last/pretrained_model
  device: cuda
  batch_size: 1
  noise_seeds:
  - 0
  - 1
  - 2
  - 3
  - 4
  max_batches: 100
  output: /workspace/outputs/flow/baseline/evaluation.json

```

### `/src/flow_pkg/config/evaluate_force_dreaming.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train
  fps: 60
evaluation:
  checkpoints:
  - /workspace/outputs/flow/force_dreaming/seed_0/checkpoints/last/pretrained_model
  device: cuda
  batch_size: 1
  noise_seeds:
  - 0
  - 1
  - 2
  - 3
  - 4
  max_batches: 100
  output: /workspace/outputs/flow/force_dreaming/evaluation.json

```

### `/src/flow_pkg/config/evaluate_force.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_train
  root: /workspace/datasets/lerobot/ur5e_batting_force_train
  fps: 60
evaluation:
  checkpoints:
  - /workspace/outputs/flow/force/seed_0/checkpoints/last/pretrained_model
  device: cuda
  batch_size: 1
  noise_seeds:
  - 0
  - 1
  - 2
  - 3
  - 4
  max_batches: 100
  output: /workspace/outputs/flow/force/evaluation.json

```

### `/src/flow_pkg/config/train_force_dreaming.yaml`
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

### `/src/flow_pkg/flow_pkg/evaluate_figures.py`
```python
"""Deterministic-noise evaluation with observation-conditioned F/T predictions."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader


def evaluate_with_figures(args):
    from .runner import read_config, resolve_device, dataset_from_config, synchronize_device
    from .model import FlowPolicy
    from .evaluation_plots import action_figures, force_figures, reconstruction_figures, raw_positions

    cfg = read_config(args.config)
    settings = cfg['evaluation']
    device = resolve_device(settings.get('device', 'cuda'))
    models = [FlowPolicy.load(path, device) for path in settings['checkpoints']]
    if not models or any(m.config != models[0].config for m in models):
        raise ValueError('Empty or incompatible ensemble')
    dataset = dataset_from_config(cfg, models[0].config)
    loader = DataLoader(dataset, batch_size=int(settings.get('batch_size', 1)), shuffle=False)
    seeds = [int(s) for s in settings.get('noise_seeds', [0,1,2,3,4])]
    if not seeds:
        raise ValueError('No evaluation seeds')
    output = Path(settings['output'])
    plots = Path(settings.get('plot_directory', output.parent/'evaluation_plots'))
    plots.mkdir(parents=True, exist_ok=True)
    fps = float(cfg['dataset'].get('fps', 60))
    max_batches = int(settings.get('max_batches', 100))
    max_plots = int(settings.get('max_plot_samples', 1000))
    errors, diversity, latency = [], [], []
    targets, means, deviations, episode_ids = [], [], [], []
    force_target, force_pred, force_valid = [], [], []
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break
            state, left, right, action = [batch[k].to(device) for k in ('state','left','right','action')]
            samples = []
            for model in models:
                for seed in seeds:
                    generator = torch.Generator(device=device).manual_seed(seed + index*100003)
                    noise = torch.randn(action.shape, device=device, generator=generator)
                    synchronize_device(device)
                    started = time.perf_counter()
                    predicted = model.sample(state, left, right, noise=noise)
                    synchronize_device(device)
                    latency.append((time.perf_counter()-started)*1000)
                    samples.append(predicted.cpu().numpy())
            samples = np.stack(samples)
            gt = action.cpu().numpy()
            errors.append(np.abs(samples-gt[None]).mean(axis=(1,2,3)))
            diversity.append(float(samples.std(axis=0).mean()))
            if sum(len(x) for x in targets) < max_plots:
                targets.append(gt[:,0])
                means.append(samples.mean(axis=0)[:,0])
                deviations.append(samples.std(axis=0)[:,0])
                episode_ids.extend(torch.as_tensor(batch['episode_index']).reshape(-1).tolist()
                                   if 'episode_index' in batch else [None]*len(gt))
            if models[0].config.force_dreaming:
                if 'future_ft' not in batch:
                    raise ValueError('Force dreaming requires future_ft in evaluation dataset')
                actual = batch['future_ft'].cpu().numpy()
                predicted_heads = []
                for model in models:
                    cond = model.encode(model.normalizer.normalize_state(state), left, right)
                    predicted_heads.append(model.predict_force(cond).cpu().numpy())
                force_target.append(actual)
                force_pred.append(np.stack(predicted_heads).mean(axis=0))
                mask = batch.get('force_valid')
                force_valid.append(np.ones(actual.shape[:2], bool) if mask is None
                                   else torch.as_tensor(mask).cpu().numpy().astype(bool))
    if not errors:
        raise RuntimeError('No evaluation batches')
    values = np.stack(errors)
    target = np.concatenate(targets)[:max_plots]
    predicted = np.concatenate(means)[:max_plots]
    std = np.concatenate(deviations)[:max_plots]
    figures = action_figures(plots, target, predicted, std, fps)
    reconstructions = []
    raw_root = cfg['dataset'].get('raw_root')
    for episode in settings.get('reconstruction_episodes', []):
        if not raw_root:
            raise ValueError('dataset.raw_root is required for reconstruction')
        if None in episode_ids:
            raise ValueError('FlowDataset must provide episode_index for reconstruction')
        name = episode['name']
        index = int(episode['episode_index'])
        selection = np.flatnonzero(np.asarray(episode_ids[:len(predicted)]) == index)
        if len(selection) < 2:
            raise ValueError(f'Insufficient predictions for episode {name}')
        times, positions = raw_positions(raw_root, name)
        files, rmse = reconstruction_figures(plots, name, times, positions, predicted[selection])
        figures.extend(files)
        reconstructions.append({'episode':name, 'joint_angle_rmse':rmse})
    force_report = None
    if force_target:
        actual = np.concatenate(force_target)
        forecast = np.concatenate(force_pred)
        valid = np.concatenate(force_valid)
        if not valid.any():
            raise ValueError('No valid force targets')
        figures.extend(force_figures(plots, actual, forecast, valid, fps))
        err = forecast-actual
        force_report = {
            'per_axis_mae':[float(np.abs(err[...,j])[valid].mean()) for j in range(6)],
            'per_axis_rmse':[float(np.sqrt(np.square(err[...,j])[valid].mean())) for j in range(6)],
        }
    report = {
        'mean_action_mae':float(values.mean()),
        'best_of_k_mae':float(values.min(axis=1).mean()),
        'sample_std_mean':float(np.mean(diversity)),
        'mean_latency_ms':float(np.mean(latency)),
        'p99_latency_ms':float(np.percentile(latency,99)),
        'noise_seeds':seeds, 'batches':len(errors),
        'action_reconstruction':reconstructions, 'force_prediction':force_report,
        'figures':figures,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report

```

### `/src/flow_pkg/flow_pkg/evaluation_plots.py`
```python
"""Publication-scale, six-axis Flow Matching evaluation plots (Agg backend)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3')
FT = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')
FT_UNITS = ('N', 'N', 'N', 'N m', 'N m', 'N m')


def six_panel(x, primary, destination, title, labels, units, *, secondary=None,
              primary_name='Ground truth', secondary_name='Prediction'):
    x = np.asarray(x, dtype=float)
    primary = np.asarray(primary, dtype=float)
    if primary.ndim != 2 or primary.shape != (len(x), 6):
        raise ValueError(f'Expected [N,6] values, got {primary.shape}')
    if secondary is not None:
        secondary = np.asarray(secondary, dtype=float)
        if secondary.shape != primary.shape:
            raise ValueError('Secondary shape mismatch')
    fig, axes = plt.subplots(3, 2, figsize=(20, 15), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(x, primary[:, j], linewidth=2.8, label=primary_name)
        if secondary is not None:
            ax.plot(x, secondary[:, j], '--', linewidth=2.5, label=secondary_name)
        ax.set_title(labels[j], fontsize=20, fontweight='bold')
        ax.set_ylabel(units[j], fontsize=18, fontweight='bold')
        ax.tick_params(labelsize=15, width=1.8, length=6)
        ax.grid(alpha=.30, linewidth=1.2)
        for tick in (*ax.get_xticklabels(), *ax.get_yticklabels()):
            tick.set_fontweight('bold')
        for spine in ax.spines.values():
            spine.set_linewidth(1.7)
        if j == 0:
            legend = ax.legend(fontsize=16)
            for text in legend.get_texts():
                text.set_fontweight('bold')
        if j >= 4:
            ax.set_xlabel('Elapsed time [s]', fontsize=18, fontweight='bold')
    fig.suptitle(title, fontsize=25, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .96))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return str(destination)


def integrate_velocity(initial, velocity, times):
    velocity = np.asarray(velocity, dtype=float)
    times = np.asarray(times, dtype=float)
    result = np.empty_like(velocity)
    result[0] = initial
    result[1:] = initial + np.cumsum(.5 * (velocity[:-1] + velocity[1:]) * np.diff(times)[:, None], axis=0)
    return result


def raw_positions(raw_root, episode):
    path = Path(raw_root) / episode / 'data.csv'
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError(f'Insufficient rows: {path}')
    time_key = 'time' if 'time' in rows[0] else 'elapsed_time'
    columns = [f'q_robot_{i}' for i in range(6)]
    if not all(key in rows[0] for key in columns):
        raise ValueError(f'Missing q_robot columns: {path}')
    times = np.array([float(row[time_key]) for row in rows])
    joints = np.array([[float(row[key]) for key in columns] for row in rows])
    if not np.isfinite(times).all() or not np.isfinite(joints).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f'Invalid trajectory: {path}')
    return times, joints


def action_figures(root, target, prediction, std, fps):
    root = Path(root)
    x = np.arange(len(target)) / fps
    files = []
    files.append(six_panel(x, target, root/'action_prediction.png', 'Flow Matching: action prediction',
                           JOINTS, ('Joint velocity [rad/s]',)*6, secondary=prediction))
    files.append(six_panel(x, prediction-target, root/'action_prediction_error.png',
                           'Flow Matching: action error', JOINTS, ('Error [rad/s]',)*6,
                           primary_name='Prediction - ground truth'))
    files.append(six_panel(x, std, root/'sample_uncertainty.png',
                           'Flow Matching: sampling uncertainty', JOINTS, ('Std. dev. [rad/s]',)*6,
                           primary_name='Sample standard deviation'))
    return files


def reconstruction_figures(root, episode, times, joints, velocities):
    length = min(len(times), len(velocities))
    if length < 2:
        return [], None
    times, joints, velocities = times[:length], joints[:length], velocities[:length]
    reconstructed = integrate_velocity(joints[0], velocities, times)
    root = Path(root)
    files = [six_panel(times, joints, root/f'{episode}_joint_reconstruction.png',
                       f'Joint-angle reconstruction: {episode}', JOINTS,
                       ('Joint angle [rad]',)*6, secondary=reconstructed,
                       secondary_name='Reconstructed'),
             six_panel(times, reconstructed-joints, root/f'{episode}_joint_reconstruction_error.png',
                       f'Joint-angle reconstruction error: {episode}', JOINTS,
                       ('Error [rad]',)*6, primary_name='Reconstructed - ground truth')]
    return files, np.sqrt(np.mean((reconstructed-joints)**2, axis=0)).tolist()


def force_figures(root, targets, predictions, valid, fps):
    """Plots are generated only for genuine model predictions, never placeholders."""
    target = np.asarray(targets)
    predicted = np.asarray(predictions)
    mask = np.asarray(valid, dtype=bool)
    if target.shape != predicted.shape or target.ndim != 3 or target.shape[-1] != 6:
        raise ValueError('Expected matched [N,H,6] future F/T predictions')
    if mask.shape != target.shape[:2]:
        raise ValueError('Invalid future F/T mask')
    horizon = target.shape[1]
    mae = np.full((horizon, 6), np.nan)
    rmse = np.full((horizon, 6), np.nan)
    for step in range(horizon):
        if mask[:, step].any():
            err = predicted[mask[:, step], step] - target[mask[:, step], step]
            mae[step] = np.abs(err).mean(axis=0)
            rmse[step] = np.sqrt(np.square(err).mean(axis=0))
    x = (np.arange(horizon)+1)/fps
    root = Path(root)
    files = [six_panel(x, mae, root/'force_prediction_mae_by_horizon.png',
                       'Future F/T prediction MAE', FT, tuple(f'MAE [{u}]' for u in FT_UNITS), primary_name='MAE'),
             six_panel(x, rmse, root/'force_prediction_rmse_by_horizon.png',
                       'Future F/T prediction RMSE', FT, tuple(f'RMSE [{u}]' for u in FT_UNITS), primary_name='RMSE')]
    first = mask[:, 0]
    if first.any():
        tx = np.arange(first.sum())/fps
        files.append(six_panel(tx, target[first, 0], root/'force_prediction_t_plus_1.png',
                               'Future F/T at t+1', FT, tuple(f'{a} [{u}]' for a,u in zip(FT,FT_UNITS)),
                               secondary=predicted[first, 0]))
        files.append(six_panel(tx, predicted[first, 0]-target[first, 0],
                               root/'force_prediction_error_t_plus_1.png',
                               'Future F/T error at t+1', FT, tuple(f'Error [{u}]' for u in FT_UNITS),
                               primary_name='Prediction - ground truth'))
    return files

```

### `/src/flow_pkg/flow_pkg/lerobot_backbone.py`
```python
"""Reuse LeRobot's temporal U-Net for the CFM velocity field."""
from __future__ import annotations
from torch import nn

class LeRobotConditionalUNet(nn.Module):
    def __init__(self, *, action_dim, global_cond_dim, horizon, n_obs_steps,
                 n_action_steps, down_dims, kernel_size, n_groups, time_embed_dim):
        from lerobot.configs.types import (
            FeatureType,
            PolicyFeature,
        )
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionConditionalUnet1d
        super().__init__()
        config = DiffusionConfig(
            input_features={'observation.state': PolicyFeature(type=FeatureType.STATE,
                                                               shape=(global_cond_dim,))},
            output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
            horizon=horizon, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps,
            down_dims=tuple(down_dims), kernel_size=kernel_size, n_groups=n_groups,
            diffusion_step_embed_dim=time_embed_dim, use_film_scale_modulation=True,
        )
        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=global_cond_dim)

    def forward(self, trajectory, flow_time, condition):
        return self.unet(trajectory, flow_time*100.0, global_cond=condition)

```

### `/src/flow_pkg/flow_pkg/lerobot_vision.py`
```python
"""Independent camera-specific LeRobot DiffusionRgbEncoder instances."""
from __future__ import annotations
from torch import nn

class LeRobotVisionEncoder(nn.Module):
    def __init__(self, image_size=(512, 512), backbone='resnet18',
                 pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1',
                 use_group_norm=False, spatial_softmax_num_keypoints=32):
        super().__init__()
        from lerobot.configs import FeatureType, PolicyFeature
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
        height, width = map(int, image_size)
        config = DiffusionConfig(
            input_features={
                'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(6,)),
                'observation.images.camera': PolicyFeature(type=FeatureType.VISUAL,
                                                           shape=(3, height, width)),
            },
            output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
            vision_backbone=backbone,
            pretrained_backbone_weights=pretrained_backbone_weights,
            use_group_norm=use_group_norm,
            spatial_softmax_num_keypoints=spatial_softmax_num_keypoints,
            use_separate_rgb_encoder_per_camera=True,
        )
        self.encoder = DiffusionRgbEncoder(config)
        self.feature_dim = int(self.encoder.feature_dim)

    def forward(self, images):
        return self.encoder(images)

```

### `/src/flow_pkg/flow_pkg/model.py`
```python
"""Conditional flow matching with separate LeRobot RGB encoders and temporal U-Net."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import torch
from torch import nn
import torch.nn.functional as F
from .normalization import MeanStdNormalizer
from .lerobot_vision import LeRobotVisionEncoder
from .lerobot_backbone import LeRobotConditionalUNet

@dataclass
class FlowConfig:
    state_dim: int = 6
    action_dim: int = 6
    horizon: int = 32
    n_obs_steps: int = 2
    n_action_steps: int = 6
    hidden_dim: int = 256
    image_dim: int = 128  # legacy compatibility
    layers: int = 4  # legacy compatibility
    ode_steps: int = 16
    force_dreaming: bool = False
    architecture: str = 'lerobot_conditional_unet1d'
    unet_down_dims: tuple[int, ...] = (128, 256, 512)
    unet_kernel_size: int = 5
    unet_groups: int = 8
    time_embed_dim: int = 128
    force_hidden_dim: int = 256
    force_action_detach: bool = False  # legacy compatibility; unused
    normalization_mode: str = 'MIN_MAX'
    vision_backbone: str = 'resnet18'
    image_size: tuple[int, int] = (512, 512)
    separate_rgb_encoders: bool = False
    shared_image_encoder: bool = True
    image_processing_method: str = "none"
    pretrained_backbone_weights: str | None = 'ResNet18_Weights.IMAGENET1K_V1'
    use_group_norm: bool = False
    spatial_softmax_num_keypoints: int = 32

    def validate(self):
        if self.state_dim not in (6, 12) or self.action_dim != 6:
            raise ValueError('Expected 6D/12D state and 6D actions')
        if self.architecture != 'lerobot_conditional_unet1d':
            raise ValueError('Only LeRobot temporal U-Net is supported')
        if not (1 <= self.n_action_steps <= self.horizon) or self.n_obs_steps < 1:
            raise ValueError('Invalid action/observation horizons')
        if self.ode_steps < 1 or self.hidden_dim < 1 or self.force_hidden_dim < 1:
            raise ValueError('Invalid model dimensions')
        if self.normalization_mode.upper() != 'MIN_MAX':
            raise ValueError('This parity configuration requires MIN_MAX state/action')
        if self.image_processing_method not in ('none', 'dis'):
            raise ValueError('image_processing_method must be none or dis')
        if self.shared_image_encoder == self.separate_rgb_encoders:
            raise ValueError('Choose shared_image_encoder or separate_rgb_encoders')
        if len(self.unet_down_dims) < 2 or any(d % self.unet_groups for d in self.unet_down_dims):
            raise ValueError('Invalid U-Net channels')

class ObservationForceHead(nn.Module):
    """Future wrench is predicted only from current observation conditioning."""
    def __init__(self, condition_dim, horizon, hidden):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(nn.Linear(condition_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, horizon*6))

    def forward(self, condition):
        return self.net(condition).reshape(-1, self.horizon, 6)

class FlowPolicy(nn.Module):
    def __init__(self, config: FlowConfig):
        super().__init__()
        config.validate()
        self.config = config
        # Diagnostic values are overwritten on every training forward.
        self.last_R_F = torch.tensor(0.0)
        self.last_weighted_force = torch.tensor(0.0)
        self.normalizer = MeanStdNormalizer(config.state_dim, config.action_dim,
                                            mode=config.normalization_mode)
        vision_kwargs = dict(image_size=tuple(config.image_size), backbone=config.vision_backbone,
                             pretrained_backbone_weights=config.pretrained_backbone_weights,
                             use_group_norm=config.use_group_norm,
                             spatial_softmax_num_keypoints=config.spatial_softmax_num_keypoints)
        self.left_image_encoder = LeRobotVisionEncoder(**vision_kwargs)
        self.right_image_encoder = (self.left_image_encoder if config.shared_image_encoder
                                    else LeRobotVisionEncoder(**vision_kwargs))
        self.left_flow_encoder = (self.left_image_encoder if config.shared_image_encoder
                                  else LeRobotVisionEncoder(**vision_kwargs)) if config.image_processing_method == 'dis' else None
        self.right_flow_encoder = (self.left_image_encoder if config.shared_image_encoder
                                   else LeRobotVisionEncoder(**vision_kwargs)) if config.image_processing_method == 'dis' else None
        visual_dim = self.left_image_encoder.feature_dim
        if visual_dim != self.right_image_encoder.feature_dim:
            raise ValueError('Camera feature dimensions differ')
        raw_dim = config.n_obs_steps*(config.state_dim + (4 if config.image_processing_method == "dis" else 2)*visual_dim)
        self.observation_encoder = nn.Sequential(nn.Linear(raw_dim, config.hidden_dim), nn.SiLU())
        self.unet = LeRobotConditionalUNet(
            action_dim=config.action_dim, global_cond_dim=config.hidden_dim,
            horizon=config.horizon, n_obs_steps=config.n_obs_steps,
            n_action_steps=config.n_action_steps, down_dims=tuple(config.unet_down_dims),
            kernel_size=config.unet_kernel_size, n_groups=config.unet_groups,
            time_embed_dim=config.time_embed_dim)
        self.force_head = (ObservationForceHead(config.hidden_dim, config.horizon,
                                               config.force_hidden_dim)
                           if config.force_dreaming else None)

    def encode(self, state, left, right, left_flow=None, right_flow=None):
        if state.ndim != 3 or state.shape[1:] != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(f'Invalid state history {tuple(state.shape)}')
        b, s, _ = state.shape
        features = [state]
        pairs = [(left, self.left_image_encoder), (right, self.right_image_encoder)]
        if self.config.image_processing_method == 'dis':
            if left_flow is None or right_flow is None:
                raise ValueError('DIS requires both optical flow cameras')
            pairs.extend(((left_flow, self.left_flow_encoder), (right_flow, self.right_flow_encoder)))
        for image, encoder in pairs:
            if image.ndim != 5 or image.shape[:3] != (b, s, 3):
                raise ValueError(f'Invalid RGB history {tuple(image.shape)}')
            features.append(encoder(image.reshape(-1, *image.shape[-3:])).reshape(b, s, -1))
        return self.observation_encoder(torch.cat(features, dim=-1).reshape(b, -1))

    def velocity(self, x, t, condition):
        return self.unet(x, t, condition)

    def predict_force(self, condition):
        if self.force_head is None:
            raise RuntimeError('Force head is disabled')
        return self.normalizer.denormalize_force(self.force_head(condition))

    def forward(self, state, left, right, action, *, future_ft=None, force_weight=0., left_flow=None, right_flow=None,
                action_mask=None, force_mask=None):
        self.normalizer.require_fitted()
        target = self.normalizer.normalize_action(action)
        condition = self.encode(self.normalizer.normalize_state(state), left, right, left_flow, right_flow)
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        xt = (1-t[:, None, None])*noise+t[:, None, None]*target
        loss_elements = (self.velocity(xt, t, condition)-(target-noise)).square()
        if action_mask is None:
            flow_loss = loss_elements.mean()
        else:
            mask = action_mask.to(loss_elements.dtype).unsqueeze(-1)
            flow_loss = (loss_elements*mask).sum()/(mask.sum()*target.shape[-1]).clamp_min(1)
        force_loss = flow_loss.new_zeros(())
        if self.force_head is None and force_weight != 0:
            raise ValueError('force_weight must be zero when force dreaming is disabled')
        if self.force_head is not None:
            if future_ft is None:
                raise ValueError('future_ft is required for force dreaming')
            forecast = self.force_head(condition)
            target_ft = self.normalizer.normalize_force(future_ft)
            element = F.smooth_l1_loss(forecast, target_ft, reduction='none')
            if force_mask is None:
                force_loss = element.mean()
            else:
                mask = force_mask.to(element.dtype).unsqueeze(-1)
                force_loss = (element*mask).sum()/(mask.sum()*6).clamp_min(1)
        weighted_force = float(force_weight) * force_loss
        self.last_R_F = (weighted_force.detach() / flow_loss.detach().abs().clamp_min(1e-8))
        self.last_weighted_force = weighted_force.detach()
        return flow_loss + weighted_force, flow_loss.detach(), force_loss.detach()

    def loss(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def sample(self, state, left, right, *, steps=None, noise=None, return_force=False, left_flow=None, right_flow=None):
        self.normalizer.require_fitted()
        condition = self.encode(self.normalizer.normalize_state(state), left, right, left_flow, right_flow)
        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        x = torch.randn(shape, dtype=state.dtype, device=state.device) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f'Invalid noise shape {tuple(x.shape)}')
        count = self.config.ode_steps if steps is None else int(steps)
        if count < 1:
            raise ValueError('ODE steps must be positive')
        for i in range(count):
            t = torch.full((shape[0],), i/count, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, condition)/count
        actions = self.normalizer.denormalize_action(x)
        if return_force:
            return actions, self.predict_force(condition)
        return actions

    def save(self, directory):
        self.normalizer.require_fitted()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory/'model.pt')
        (directory/'config.json').write_text(json.dumps(asdict(self.config), indent=2))

    @classmethod
    def load(cls, directory, device='cpu'):
        directory = Path(directory)
        config = FlowConfig(**json.loads((directory/'config.json').read_text()))
        model = cls(config)
        model.load_state_dict(torch.load(directory/'model.pt', map_location='cpu', weights_only=True), strict=True)
        model.normalizer.require_fitted()
        return model.to(device).eval()

```

### `/src/flow_pkg/flow_pkg/runner.py`

```python
"""Flow Matching training, checkpoint management, and offline evaluation.

The custom PyTorch loop owns its output directory. Best checkpoint selection
uses rolling training loss at saved steps; it is NOT validation selection.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from .data import FlowDataset
from .model import FlowConfig, FlowPolicy
from .statistics import fit_training_stats, write_stats


def read_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError('YAML root must be a mapping')
    return value


def policy_from_config(cfg: dict[str, Any]) -> FlowConfig:
    policy = dict(cfg['policy'])
    processing = cfg['dataset'].get('image_processing', {})
    mode = processing.get('method', 'none') if processing.get('enabled', False) else 'none'
    if mode not in ('none', 'dis'):
        raise ValueError('Only none and dis are supported')
    policy['image_processing_method'] = mode
    shared = bool(policy.get('shared_image_encoder', not policy.get('separate_rgb_encoders', False)))
    policy['shared_image_encoder'] = shared
    policy['separate_rgb_encoders'] = not shared
    config = FlowConfig(**policy)
    config.validate()
    return config


def dataset_from_config(cfg, model_config):
    data = cfg['dataset']
    return FlowDataset(data['repo_id'], data['root'], model_config, fps=int(data.get('fps', 60)))


def initialize_wandb(cfg, seed, root):
    training = cfg['training']
    enabled = training.get('wandb', False)
    if not isinstance(enabled, bool):
        raise ValueError('training.wandb must be boolean')
    if not enabled:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError('Install wandb or set training.wandb=false') from exc
    mode = training.get('wandb_mode', 'online')
    if mode not in ('online', 'offline', 'disabled'):
        raise ValueError('wandb_mode must be online/offline/disabled')
    return wandb.init(project=training.get('wandb_project', 'ur5e_flow'),
                      entity=training.get('wandb_entity'),
                      name=training.get('wandb_run_name') or f'{root.parent.name}_seed_{seed}',
                      mode=mode, dir=str(root), config={**cfg, 'seed': seed})


def prepare_training_batch(batch, device, force_dreaming, mode):
    keys = ('state', 'left', 'right', 'action')
    missing = [key for key in keys if key not in batch]
    if missing:
        raise KeyError(f'Missing training keys: {missing}')
    data = {key: batch[key].to(device, non_blocking=True) for key in keys}
    if mode == 'dis':
        for key in ('left_flow', 'right_flow'):
            if key not in batch:
                raise KeyError(f'Missing DIS image key: {key}')
            data[key] = batch[key].to(device, non_blocking=True)
    if force_dreaming:
        if 'future_ft' not in batch:
            raise KeyError('force_dreaming requires future_ft')
        data['future_ft'] = batch['future_ft'].to(device, non_blocking=True)
    for key in ('action_valid', 'force_valid'):
        if key in batch:
            data[key] = batch[key].to(device, non_blocking=True)
    return data


def checkpoint_path(root: Path, step: int) -> Path:
    if step < 1:
        raise ValueError('Checkpoint step must be positive')
    return root / 'checkpoints' / f'{step:06d}'


def save_checkpoint(model, root, step):
    """Save a numbered checkpoint before making it eligible for selection."""
    destination = checkpoint_path(root, step) / 'pretrained_model'
    destination.mkdir(parents=True, exist_ok=False)
    model.save(destination)
    if not any(destination.iterdir()):
        raise RuntimeError(f'Model save produced no files: {destination}')
    print(f'[Checkpoint] {destination}', flush=True)


def update_checkpoint_link(root: Path, name: str, step: int) -> None:
    """Atomically repoint a symlink to an existing numbered checkpoint."""
    if name not in ('best', 'last'):
        raise ValueError('Only best and last checkpoint links are supported')
    checkpoints = root / 'checkpoints'
    numbered = checkpoint_path(root, step)
    if not (numbered / 'pretrained_model').is_dir():
        raise FileNotFoundError(f'Incomplete numbered checkpoint: {numbered}')
    link = checkpoints / name
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f'Refusing to replace non-symlink: {link}')
    pending = checkpoints / f'{name}_pending'
    if pending.is_symlink():
        pending.unlink()
    elif pending.exists():
        raise FileExistsError(f'Unexpected pending checkpoint path: {pending}')
    pending.symlink_to(numbered.name, target_is_directory=True)
    os.replace(pending, link)


def save_best_checkpoint(model, root: Path, step: int, score: float, metric: str,
                         window_steps: int = 100) -> None:
    """Select an existing checkpoint without saving duplicate model weights.

    The model parameter is retained for compatibility with existing callers.
    Scores are rolling training losses, not held-out validation metrics.
    """
    if not math.isfinite(score) or window_steps < 1:
        raise ValueError('Invalid best checkpoint score/window')
    update_checkpoint_link(root, 'best', step)
    report = {'step': step, 'metric': metric, 'score': score,
              'window_steps': window_steps,
              'selection_source': 'rolling_training_loss',
              'warning': 'Not a validation-selected checkpoint'}
    checkpoints = root / 'checkpoints'
    pending = checkpoints / 'best_metric.pending.json'
    pending.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    os.replace(pending, checkpoints / 'best_metric.json')
    print(f'[Best] step={step} {metric}={score:.6f}', flush=True)


def prepare_output(root: Path, seed: int, overwrite: bool, dry_run: bool) -> None:
    """Reject unsafe output paths and avoid modifying disk on dry runs."""
    if seed < 0 or root.name != f'seed_{seed}' or root.is_symlink():
        raise ValueError(f'Unsafe output directory: {root}')
    if root.exists():
        if dry_run:
            print(f'[Dry run] Preserving {root}')
            return
        if not overwrite:
            raise FileExistsError(f'{root} exists; use --overwrite')
        if not root.is_dir():
            raise ValueError(f'Output is not a directory: {root}')
        shutil.rmtree(root)
    if not dry_run:
        root.mkdir(parents=True, exist_ok=False)


def train(args):
    if args.seed < 0:
        raise ValueError('Seed must be nonnegative')
    cfg = read_config(args.config)
    policy_config = policy_from_config(cfg)
    training = cfg['training']
    steps = int(args.max_steps if args.max_steps is not None else training['steps'])
    batch_size = int(training.get('batch_size', 16))
    workers = int(training.get('num_workers', 2))
    lr = float(training.get('lr', 1e-4))
    # CLI lambda takes precedence without modifying the original YAML file.
    weight = float(args.lambda_force if args.lambda_force is not None else
                   training.get('lambda_force', 0.001 if policy_config.force_dreaming else 0.0))
    if args.lambda_force is not None and not policy_config.force_dreaming:
        raise ValueError('--lambda-force requires policy.force_dreaming=true')
    cfg['training']['lambda_force'] = weight
    grad_clip = float(training.get('grad_clip_norm', 1.0))
    # Prefer primary action/flow loss over auxiliary force loss for selection.
    best_metric = str(training.get('best_metric', 'flow_loss'))
    if best_metric not in ('flow_loss', 'total_loss'):
        raise ValueError('training.best_metric must be flow_loss or total_loss')
    selection_window = int(training.get('best_window_steps', 100))
    log_every = int(training.get('log_every_steps', 100))
    checkpoint_every = int(training.get('checkpoint_every_steps', 5000))
    if min(steps, batch_size, selection_window, log_every, checkpoint_every) < 1 or workers < 0:
        raise ValueError('Invalid training counts')
    if not all(math.isfinite(v) and v > 0 for v in (lr, grad_clip)):
        raise ValueError('Invalid optimizer parameters')
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('lambda_force must be finite and nonnegative')
    device = torch.device(training.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    output_base = Path(cfg['output']['directory']).expanduser().resolve()
    # Force-dreaming lambda sweeps must never overwrite one another.
    if policy_config.force_dreaming:
        output_base = output_base / f'lambda_{weight:g}'
    root = output_base / f'seed_{args.seed}'
    # A true dry run must not initialize the dataset, train, or remove outputs.
    if getattr(args, 'dry_run', False):
        prepare_output(root, args.seed, args.overwrite, True)
        print(f'[Dry run] Output: {root}; steps={steps}; batch_size={batch_size}')
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dataset = dataset_from_config(cfg, policy_config)
    if len(dataset) < batch_size:
        raise ValueError('Dataset smaller than batch size')
    prepare_output(root, args.seed, args.overwrite, False)
    # Record effective lambda and all training settings for reproducibility.
    with (root / 'training_config.yaml').open('w', encoding='utf-8') as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False)
    model = FlowPolicy(policy_config)
    if policy_config.shared_image_encoder:
        assert model.left_image_encoder is model.right_image_encoder
        if policy_config.image_processing_method == 'dis':
            assert model.left_flow_encoder is model.left_image_encoder
            assert model.right_flow_encoder is model.left_image_encoder
    stats = fit_training_stats(model, dataset)
    write_stats(root / 'training_normalization_stats.json', stats)
    model = model.to(device).train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == 'cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_window = deque(maxlen=selection_window)
    best_score = float('inf')
    run = initialize_wandb(cfg, args.seed, root)
    start = time.perf_counter()
    interval = start
    seen = 0
    iterator = iter(loader)
    try:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            data = prepare_training_batch(batch, device, policy_config.force_dreaming,
                                          policy_config.image_processing_method)
            seen += data['state'].shape[0]
            optimizer.zero_grad(set_to_none=True)
            total, flow, force = model(
                data['state'], data['left'], data['right'], data['action'],
                left_flow=data.get('left_flow'), right_flow=data.get('right_flow'),
                future_ft=data.get('future_ft'), force_weight=weight,
                action_mask=data.get('action_valid'), force_mask=data.get('force_valid'))
            if not all(bool(torch.isfinite(x).all()) for x in (total, flow, force)):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip,
                                                  error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % log_every == 0 or step == steps:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                weighted = float(model.last_weighted_force.item())
                ratio = float(model.last_R_F.item())
                metrics = {'train/loss': float(total.detach().item()),
                    'train/flow_loss': float(flow.detach().item()),
                    'train/force_loss': float(force.detach().item()),
                    'loss/weighted_force': weighted, 'loss/R_F': ratio,
                    'train/lambda_force': weight, 'train/grad_norm': float(norm.item()),
                    'train/learning_rate': lr,
                    'train/samples_per_second': seen / max(now - interval, 1e-9),
                    'train/elapsed_seconds': now - start}
                print(f'step={step}/{steps} flow={metrics["train/flow_loss"]:.6f} '
                      f'force={metrics["train/force_loss"]:.6f} R_F={ratio:.6f} '
                      f'grad={metrics["train/grad_norm"]:.4f}', flush=True)
                if run is not None:
                    run.log(metrics, step=step)
                interval, seen = time.perf_counter(), 0
            # Observe each minibatch but select only fully saved checkpoints.
            score = float(flow.detach().item()) if best_metric == 'flow_loss' else float(total.detach().item())
            if not math.isfinite(score):
                raise FloatingPointError(f'Nonfinite selection loss at step {step}')
            loss_window.append(score)
            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(model, root, step)
                rolling_score = float(np.mean(loss_window))
                if rolling_score < best_score:
                    save_best_checkpoint(model, root, step, rolling_score,
                                         best_metric, selection_window)
                    best_score = rolling_score
                    if run is not None:
                        run.summary['best_step'] = step
                        run.summary['best_score'] = best_score
                        run.summary['best_metric'] = best_metric
                # Update last after each complete save, including interrupted runs.
                update_checkpoint_link(root, 'last', step)
        if run is not None:
            run.summary['completed_steps'] = steps
    finally:
        if run is not None:
            run.finish()


def evaluate(args):
    from .evaluate_figures import evaluate_with_figures
    evaluate_with_figures(args)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='flow_runner')
    subs = parser.add_subparsers(dest='command', required=True)
    training = subs.add_parser('train')
    training.add_argument('--config', required=True)
    training.add_argument('--seed', type=int, default=0)
    training.add_argument('--max-steps', type=int)
    training.add_argument('--lambda-force', type=float, default=None,
                          help='Override training.lambda_force for force dreaming')
    training.add_argument('--overwrite', action='store_true')
    training.add_argument('--dry-run', action='store_true')
    training.set_defaults(func=train)
    evaluation = subs.add_parser('evaluate')
    evaluation.add_argument('--config', required=True)
    evaluation.set_defaults(func=evaluate)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()

```