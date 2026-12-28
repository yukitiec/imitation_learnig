
## I guess I need to refactor the evaluation of touch_pkg/, diffusion_pkg/ and flow_pkg/ too, to prevent OOM error.​‌

## Lastly, please fully refactor the files if I need to revise them in flow_pkg/. two-evaluation protocols and consistent evaluation methods are necessary. All files are in `flow_pkg/flow_pkg/` unless explicitly mentioned.


- Baseline Conditional Flow Matching (CFM)
```bash
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml
```

- Force-conditioned CFM
```bash
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force.yaml
```

- Force-dreaming CFM
```bash
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml
```

## runner.py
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

## evaluate_figures.py
```python
"""Two-protocol Flow Matching evaluation with optional force-dreaming diagnostics.

Teacher-forced: independently resample each frame. Chunked replay: sample
once per execution block and consume the same chunk. Both use recorded
observations, so neither constitutes closed-loop robot evaluation.
"""
from __future__ import annotations
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .evaluation_references import References,raw_trajectories,derivative,filtered_velocity,integrate
from .evaluation_conditions import read_mapping,condition,hit_frames
from .evaluation_metrics import stats,fk_errors
from .evaluation_plots import boxplot, wrench_series_plot, wrench_error_boxplots
from .evaluation_wrench import evaluate_wrench


def write_csv(path,rows):
    if not rows:raise ValueError(f'No results: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def model_path(path):
    p=Path(path).expanduser().resolve()
    for candidate in (p,p/'pretrained_model'):
        if (candidate/'model.pt').is_file() and (candidate/'config.json').is_file():return candidate
    raise FileNotFoundError(f'Flow checkpoint not found: {p}')

def as_observation(sample,device,mode):
    keys=['state','left','right']+(['left_flow','right_flow'] if mode=='dis' else [])
    missing=[k for k in keys if k not in sample]
    if missing:raise KeyError(f'Missing observations: {missing}')
    return {k:sample[k].unsqueeze(0).to(device) for k in keys}

def sample_plan(model,obs,seed):
    generator=torch.Generator(device=obs['state'].device).manual_seed(seed)
    noise=torch.randn((1,model.config.horizon,6),device=obs['state'].device,generator=generator)
    return model.sample(obs['state'],obs['left'],obs['right'],noise=noise,
        left_flow=obs.get('left_flow'),right_flow=obs.get('right_flow'),
        return_force=model.config.force_dreaming)

def evaluate_with_figures(args):
    from .runner import read_config,dataset_from_config
    from .model import FlowPolicy
    cfg=read_config(args.config);ev=cfg['evaluation'];ds=cfg['dataset']
    references=References.from_dict(ev.get('references'))
    paths=ev['checkpoints']
    if len(paths)!=1:raise ValueError('Use one checkpoint per evaluation to avoid mixing policy trajectories')
    device=torch.device(ev.get('device','cuda'))
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    model=FlowPolicy.load(model_path(paths[0]),device).eval()
    if int(model.config.n_action_steps)<int(ev.get('execution_steps',8)):
        raise ValueError('execution_steps exceeds checkpoint n_action_steps')
    execution=int(ev.get('execution_steps',8));fps=float(ds.get('fps',60))
    seeds=[int(s) for s in ev.get('noise_seeds',[0,1,2,3,4])]
    if not seeds:raise ValueError('At least one noise seed required')
    dataset=dataset_from_config(cfg,model.config)
    grouped=defaultdict(list)
    for i in range(len(dataset)):
        item=dataset[i]
        if 'episode_index' not in item or 'frame_index' not in item:
            raise ValueError('FlowDataset must provide episode_index and frame_index')
        grouped[int(torch.as_tensor(item['episode_index']).item())].append(item)
    if len(grouped)!=24:raise ValueError(f'Expected 24 validation episodes, got {len(grouped)}')
    mapping=read_mapping(ev['positions_csv']);hits=hit_frames(ev['hit_csv'])
    output=Path(ev['output']).expanduser().resolve();root=output.parent
    if output.exists() and not ev.get('overwrite',False):raise FileExistsError(output)
    rows=[];episodes=[];distributions=defaultdict(list);episode_means=defaultdict(list)
    force_rows=[];latencies=[];impact_times={};wrench_reports=[]
    with torch.inference_mode():
      for raw_episode,internal in zip(range(101,125),sorted(grouped),strict=True):
        samples=sorted(grouped[internal],key=lambda s:int(torch.as_tensor(s['frame_index']).item()))
        frame_ids=[int(torch.as_tensor(s['frame_index']).item()) for s in samples]
        if frame_ids!=list(range(len(samples))):raise ValueError(f'Nonconsecutive frame indices: {raw_episode}')
        times,sources=raw_trajectories(Path(ds['raw_root']),raw_episode)
        if len(times)!=len(samples):raise ValueError(f'Raw/converted frame count mismatch: {raw_episode}')
        hit=hits[raw_episode]
        if hit not in frame_ids:raise ValueError(f'Impact frame absent: {raw_episode}')
        t_hit=times[hit];impact_times[raw_episode]=float(t_hit);group=condition(raw_episode);sub=f'{group}_{mapping[raw_episode]}'
        target_v=derivative(sources[references.action_prediction],times)
        accel_v=filtered_velocity(sources[references.acceleration],times,
                                  ev.get('target_velocity_lowpass_hz',5.0))
        target_acc=derivative(accel_v,times)
        for protocol in ('teacher_forced','chunked_replay'):
          predictions=[];wrench=[];wrench_predictions=[];wrench_targets=[];wrench_times=[]
          for i,sample in enumerate(samples):
            obs=as_observation(sample,device,model.config.image_processing_method)
            if protocol=='teacher_forced' or i%execution==0:
              plans=[];force_plans=[]
              for seed in seeds:
                if device.type=='cuda':torch.cuda.synchronize(device)
                start=time.perf_counter()
                output_plan=sample_plan(model,obs,seed+raw_episode*100003+i)
                if device.type=='cuda':torch.cuda.synchronize(device)
                latencies.append({'episode':raw_episode,'protocol':protocol,'frame':i,'seed':seed,
                                  'latency_ms':(time.perf_counter()-start)*1000})
                action,ft=output_plan if isinstance(output_plan,tuple) else (output_plan,None)
                plans.append(action[0].detach().cpu().numpy())
                if ft is not None:force_plans.append(ft[0].detach().cpu().numpy())
              action_plan=np.mean(plans,axis=0)
              ft_plan=np.mean(force_plans,axis=0) if force_plans else None
            # LeRobot-style action chunk extraction begins after observation history.
            offset=int(model.config.n_obs_steps)-1
            j=offset if protocol=='teacher_forced' else offset+i%execution
            if j>=len(action_plan):raise ValueError('Action chunk index exceeds horizon')
            predictions.append(action_plan[j])
            if ft_plan is not None:
              # A queued force forecast belongs to its original plan time.
              # Only score forecasts made at the current observation.
              wrench.append(ft_plan[0] if protocol=='teacher_forced' or i%execution==0 else None)
          velocity=np.asarray(predictions)
          if velocity.shape!=(len(times),6):raise ValueError('Invalid predicted velocities')
          reconstructed=integrate(sources[references.joint_angle_reconstruction][0],velocity,times)
          ee_pos,ee_ori=fk_errors(reconstructed,sources[references.joint_angle_reconstruction])
          measures={
            'action_velocity_mae_rad_s':np.mean(np.abs(velocity-target_v),axis=1),
            'joint_angle_mae_rad':np.mean(np.abs(reconstructed-sources[references.joint_angle_reconstruction]),axis=1),
            'ee_position_mm':ee_pos,'ee_orientation_deg':ee_ori,
            'acceleration_mae_rad_s2':np.mean(np.abs(derivative(velocity,times)-target_acc),axis=1),
            'gello_robot_tracking_mae_rad':np.mean(np.abs(sources['q_gello']-sources['q_robot']),axis=1)}
          if model.config.force_dreaming:
            if len(wrench)!=len(times):raise ValueError('Missing force forecasts')
            # Future wrench must be aligned at t+1, never compared with current t.
            for i in range(len(times)-1):
              if 'future_ft' not in samples[i]:raise ValueError('Missing force-dreaming future_ft')
              actual=torch.as_tensor(samples[i]['future_ft']).numpy()[0]
              if wrench[i] is None:continue
              predicted=np.asarray(wrench[i])
              if not np.isfinite(predicted).all():raise ValueError('Nonfinite wrench forecast')
              wrench_predictions.append(predicted)
              wrench_targets.append(actual)
              wrench_times.append(float(times[i+1]))
              force_rows.append({'episode':raw_episode,'protocol':protocol,'condition':group,
                'subsetting':sub,'target_frame':i+1,'time_s':float(times[i+1]),'hit_time_s':float(t_hit),
                **{f'{name}_error':float(predicted[k]-actual[k]) for k,name in enumerate(('fx','fy','fz','tx','ty','tz'))},
                'force_error_N':float(np.linalg.norm(predicted[:3]-actual[:3])),
                'torque_error_Nm':float(np.linalg.norm(predicted[3:]-actual[3:]))})
          if model.config.force_dreaming:
            if not wrench_times:
                raise ValueError(f'No valid force forecasts for {raw_episode} {protocol}')
            wt=np.asarray(wrench_times);wp=np.asarray(wrench_predictions);wy=np.asarray(wrench_targets)
            # Peak timing is only meaningful when the impact window is sampled.
            # Chunked replay produces sparse fresh forecasts (every 8 frames).
            wrench_reports.append({'episode':raw_episode,'protocol':protocol,
                'condition':group,'subsetting':sub,
                'metrics':evaluate_wrench(wt,wp,wy,float(t_hit))})
            wrench_series_plot(wt,wp,wy,float(t_hit),
                root/'figures'/'wrench'/f'episode_{raw_episode:06d}_{protocol}.png',
                f'Episode {raw_episode}: {protocol} future wrench at t+1')
          for window,mask in (('overall',np.ones(len(times),bool)),
                              ('impact_pm2s',np.abs(times-t_hit)<=2)):
            for metric,values in measures.items():
              selected=values[mask];s=stats(selected)
              episodes.append({'episode':raw_episode,'protocol':protocol,'condition':group,
                  'subsetting':sub,'window':window,'metric':metric,**s})
              for index in np.where(mask)[0]:
                rows.append({'episode':raw_episode,'protocol':protocol,'condition':group,
                    'subsetting':sub,'window':window,'metric':metric,'frame':int(index),
                    'time_s':float(times[index]),'value':float(values[index])})
              for key in ('holistic',group,sub):
                distributions[(protocol,window,metric,key)].extend(selected.tolist())
                episode_means[(protocol,window,metric,key)].append(float(selected.mean()))
          print(f'[Flow evaluation] {protocol} episode={raw_episode}',flush=True)
    write_csv(root/'frame_metrics.csv',rows);write_csv(root/'episode_metrics.csv',episodes)
    write_csv(root/'latency.csv',latencies)
    write_csv(root/'frame_distribution_summary.csv',[
        {'protocol':p,'window':w,'metric':m,'group':g,**stats(v)}
        for (p,w,m,g),v in sorted(distributions.items())])
    write_csv(root/'episode_balanced_summary.csv',[
        {'protocol':p,'window':w,'metric':m,'group':g,**stats(v)}
        for (p,w,m,g),v in sorted(episode_means.items())])
    if force_rows:
      write_csv(root/'wrench_frame_metrics.csv',force_rows)
      (root/'wrench_episode_metrics.json').write_text(
          json.dumps(wrench_reports,indent=2)+'\n',encoding='utf-8')
      wrench_error_boxplots(force_rows,root/'figures'/'wrench')
      fgroups=defaultdict(list)
      for r in force_rows:
        for window,inside in [('overall',True),('impact_pm0p5s',abs(r['time_s']-impact_times[r['episode']])<=.5)]:
          if inside:
            for metric in ('force_error_N','torque_error_Nm'):
              for group in ('holistic',r['condition'],r['subsetting']):fgroups[(r['protocol'],window,metric,group)].append(r[metric])
      write_csv(root/'wrench_group_summary.csv',[{'protocol':p,'window':w,'metric':m,'group':g,**stats(v)}
          for (p,w,m,g),v in sorted(fgroups.items())])
    for protocol in ('teacher_forced','chunked_replay'):
      for window in ('overall','impact_pm2s'):
        for metric,unit in [('joint_angle_mae_rad','rad'),('ee_position_mm','mm'),('ee_orientation_deg','deg')]:
          names=('seen_dark','unseen_normal','unseen_dark')
          boxplot({n:distributions[(protocol,window,metric,n)] for n in names},
                  f'{protocol} {window} {metric}',unit,root/'figures'/f'{protocol}_{window}_{metric}.png')
          subs=[f'{c}_{p}' for c,letters in zip(names,('abcd','efgh','efgh')) for p in letters]
          boxplot({n:distributions[(protocol,window,metric,n)] for n in subs},
                  f'{protocol} {window} 12 subsettings',unit,
                  root/'figures'/f'{protocol}_{window}_{metric}_12_subsettings.png')
    report={'episodes':24,'protocols':['teacher_forced','chunked_replay'],
       'references':vars(references),'execution_steps':execution,'noise_seeds':seeds,
       'checkpoint':str(model_path(paths[0])),'force_dreaming':bool(model.config.force_dreaming),
       'warning':'Offline recorded-observation evaluation, not closed-loop dynamics'}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report
```

## evaluation_conditions.py
```python
"""Validate 24 episodes and two observations per each of 12 subsettings."""
import csv
from collections import Counter
from pathlib import Path

def read_mapping(path):
    with Path(path).open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty episode position mapping')
    result={}
    for r in rows:
        i=int(r['episode']);p=r['position'].lower().strip()
        if i in result:raise ValueError(f'Duplicate episode {i}')
        result[i]=p
    if set(result)!=set(range(101,125)):raise ValueError('Mapping must contain exactly episodes 101-124')
    for start,allowed in ((101,'abcd'),(109,'efgh'),(117,'efgh')):
        counts=Counter(result[i] for i in range(start,start+8))
        if set(counts)!=set(allowed) or any(v!=2 for v in counts.values()):
            raise ValueError(f'Condition {start}: expected exactly two episodes per position')
    return result

def condition(episode):
    if 101<=episode<=108:return 'seen_dark'
    if 109<=episode<=116:return 'unseen_normal'
    if 117<=episode<=124:return 'unseen_dark'
    raise ValueError(f'Unexpected episode {episode}')

def hit_frames(path):
    with Path(path).open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty hit-frame CSV')
    fields=rows[0]
    ek=next((k for k in ('episode','episode_index','episode_id') if k in fields),None)
    fk=next((k for k in ('image_frame_index','hitting_frame','hit_frame','frame_index') if k in fields),None)
    if not ek or not fk:raise ValueError(f'Unrecognized hit CSV columns: {list(fields)}')
    result={}
    for row in rows:
        e=int(row[ek]);f=int(row[fk])
        if e in result:raise ValueError(f'Duplicate hit frame {e}')
        result[e]=f
    if not set(range(101,125)).issubset(result):raise ValueError('Missing validation hit frames')
    return result

```

## evaluation_metrics.py

```python
"""Frame-level error distributions; never mix force N and torque Nm."""
import numpy as np

def stats(x):
    a=np.asarray(x,dtype=float).reshape(-1)
    if not len(a) or not np.isfinite(a).all():raise ValueError('Empty/nonfinite distribution')
    return {'count':len(a),'q1':float(np.percentile(a,25)),
            'median':float(np.median(a)),'q3':float(np.percentile(a,75)),
            'q4_max':float(a.max()),'mean':float(a.mean()),
            'rmse':float(np.sqrt(np.mean(a*a)))}

def fk_errors(pred,truth):
    """UR5e FK must use the calibrated implementation in act_pkg.

    A missing or incompatible FK interface is a hard error, not a zero metric.
    """
    from act_pkg import ur5e_fk
    fn=next((getattr(ur5e_fk,n) for n in ('forward_kinematics','fk','ur5e_fk')
             if callable(getattr(ur5e_fk,n,None))),None)
    if fn is None:raise RuntimeError('No recognized callable in act_pkg.ur5e_fk; adapt FK interface')
    pos=[];ori=[]
    for a,b in zip(pred,truth):
        A=np.asarray(fn(a),dtype=float);B=np.asarray(fn(b),dtype=float)
        if A.shape!=(4,4) or B.shape!=(4,4):
            raise ValueError('UR5e FK must return a homogeneous 4x4 matrix')
        pos.append(np.linalg.norm(A[:3,3]-B[:3,3])*1000)
        cosine=np.clip((np.trace(A[:3,:3].T@B[:3,:3])-1)/2,-1,1)
        ori.append(np.degrees(np.arccos(cosine)))
    return np.asarray(pos),np.asarray(ori)
```

## evaluation_plots.py

```python
"""Condition/subsetting boxplots; Q4 is reported as maximum, not a quartile."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def boxplot(distributions,title,unit,path):
    names=list(distributions)
    if any(not distributions[k] for k in names):raise ValueError('Empty plot group')
    fig,ax=plt.subplots(figsize=(max(9,len(names)*1.15),6))
    ax.boxplot([distributions[k] for k in names],tick_labels=names,showfliers=False)
    ax.set_ylabel(unit);ax.set_title(title);ax.grid(axis='y',alpha=.3)
    ax.tick_params(axis='x',rotation=45)
    fig.tight_layout();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=180);plt.close(fig)


def wrench_series_plot(times, predicted, measured, hit_time, destination, title):
    """Six component traces with physical units and an impact-window marker."""
    import numpy as np
    t=np.asarray(times);p=np.asarray(predicted);y=np.asarray(measured)
    if p.shape!=y.shape or p.shape!=(len(t),6):raise ValueError('Invalid wrench plot arrays')
    labels=('Fx','Fy','Fz','Tx','Ty','Tz')
    fig,axes=plt.subplots(3,2,figsize=(16,12),sharex=True)
    for j,ax in enumerate(axes.flat):
        ax.plot(t,y[:,j],label='Measured',linewidth=1.8)
        ax.plot(t,p[:,j],label='Predicted',linewidth=1.5,alpha=.85)
        ax.axvspan(hit_time-.5,hit_time+.5,color='orange',alpha=.12)
        ax.axvline(hit_time,color='black',linestyle=':',linewidth=1)
        ax.set_ylabel(f'{labels[j]} [{"N" if j<3 else "Nm"}]')
        ax.grid(alpha=.2)
        if j==0:ax.legend()
    for ax in axes[-1]:ax.set_xlabel('Time [s]')
    fig.suptitle(title);fig.tight_layout()
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=180);plt.close(fig)


def wrench_error_boxplots(rows,root):
    """Per-axis absolute error distributions, grouped by protocol and window."""
    from collections import defaultdict
    grouped=defaultdict(list)
    for r in rows:
        for window,inside in [('overall',True),('impact_pm0p5s',abs(r['time_s']-r['hit_time_s'])<=.5)]:
            if inside:
                for axis in ('fx','fy','fz','tx','ty','tz'):
                    grouped[(r['protocol'],window,axis)].append(abs(r[f'{axis}_error']))
    for (protocol,window,axis),values in grouped.items():
        boxplot({axis:values},f'{protocol}: {axis} {window}',
                'Absolute error [N]' if axis.startswith('f') else 'Absolute error [Nm]',
                Path(root)/f'{protocol}_{window}_{axis}_boxplot.png')

```

## evaluation_references.py

```python
"""Independent GELLO/robot reference selection and trajectory derivatives."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt

@dataclass(frozen=True)
class References:
    action_prediction: str = 'q_gello'
    joint_angle_reconstruction: str = 'q_robot'
    acceleration: str = 'q_gello'

    @classmethod
    def from_dict(cls, raw):
        value=cls(**(raw or {}))
        if any(getattr(value,k) not in ('q_gello','q_robot') for k in vars(value)):
            raise ValueError('References must be q_gello or q_robot')
        return value

def raw_trajectories(root: Path, episode: int):
    path=Path(root)/f'episode_{episode:06d}'/'data.csv'
    with path.open(newline='',encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
    if len(rows)<3: raise ValueError(f'Insufficient raw rows: {path}')
    names=rows[0]
    tk=next((k for k in ('elapsed_time','time') if k in names),None)
    if tk is None: raise ValueError(f'Missing time column: {path}')
    t=np.array([float(r[tk]) for r in rows])
    sources={}
    for name in ('q_robot','q_gello'):
        cols=[f'{name}_{i}' for i in range(6)]
        if not all(c in names for c in cols): raise ValueError(f'Missing {name} columns: {path}')
        sources[name]=np.array([[float(r[c]) for c in cols] for r in rows])
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid timestamps')
    if any(not np.isfinite(x).all() for x in sources.values()):raise ValueError('Nonfinite joints')
    return t,sources

def derivative(values,t):
    return np.gradient(values,t,axis=0,edge_order=2)

def filtered_velocity(q,t,cutoff):
    v=derivative(q,t)
    if cutoff is None or float(cutoff)<=0:return v
    fs=1/np.median(np.diff(t))
    if float(cutoff)>=fs/2:raise ValueError('Cutoff must be below Nyquist')
    sos=butter(2,float(cutoff),btype='lowpass',fs=fs,output='sos')
    if len(v)<16:raise ValueError('Too few frames for zero-phase filter')
    return sosfiltfilt(sos,v,axis=0)

def integrate(initial,vel,t):
    out=np.empty_like(vel,dtype=float);out[0]=initial
    out[1:]=initial+np.cumsum((vel[1:]+vel[:-1])*.5*np.diff(t)[:,None],axis=0)
    return out

```

## evaluation_wrench.py
```python
"""Physical wrench forecast metrics and impact peak diagnostics.

Only compares forecasts for the same lead time (t+1). Peak timing is
measured from the sampled prediction series, not from unobserved samples.
"""
from __future__ import annotations
import numpy as np

AXES=('fx','fy','fz','tx','ty','tz')

def describe(values):
    a=np.asarray(values,dtype=float).reshape(-1)
    if not a.size or not np.isfinite(a).all():raise ValueError('Empty/nonfinite wrench errors')
    return {'count':int(a.size),'q1':float(np.quantile(a,.25)),
            'median':float(np.median(a)),'q3':float(np.quantile(a,.75)),
            'q4_max':float(a.max()),'mean':float(a.mean()),
            'mae':float(np.abs(a).mean()),'rmse':float(np.sqrt(np.square(a).mean()))}

def evaluate_wrench(times,predicted,measured,hit_time,window=.5):
    t=np.asarray(times,dtype=float);p=np.asarray(predicted,dtype=float);y=np.asarray(measured,dtype=float)
    if t.ndim!=1 or p.shape!=y.shape or p.shape!=(len(t),6):raise ValueError('Expected time [T], wrench [T,6]')
    if not np.isfinite(t).all() or not np.isfinite(p).all() or not np.isfinite(y).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid wrench series/timestamps')
    results={}
    for name,mask in [('overall',np.ones(len(t),bool)),('impact_pm0p5s',np.abs(t-hit_time)<=window)]:
        if not mask.any():raise ValueError(f'No samples in {name}')
        d=p[mask]-y[mask]
        results[name]={'force_norm_error_N':describe(np.linalg.norm(d[:,:3],axis=1)),
                       'torque_norm_error_Nm':describe(np.linalg.norm(d[:,3:],axis=1)),
                       'components':{axis:describe(d[:,j]) for j,axis in enumerate(AXES)}}
    mask=np.abs(t-hit_time)<=window
    peaks={}
    for label,sl,unit in [('force',slice(0,3),'N'),('torque',slice(3,6),'Nm')]:
        a=np.linalg.norm(p[mask,sl],axis=1);b=np.linalg.norm(y[mask,sl],axis=1)
        tt=t[mask];i=int(a.argmax());j=int(b.argmax())
        peaks[label]={'predicted_magnitude':float(a[i]),'measured_magnitude':float(b[j]),
            'signed_magnitude_error':float(a[i]-b[j]),'absolute_magnitude_error':float(abs(a[i]-b[j])),
            'predicted_time_s':float(tt[i]),'measured_time_s':float(tt[j]),
            'signed_timing_error_s':float(tt[i]-tt[j]),
            'absolute_timing_error_s':float(abs(tt[i]-tt[j])),'unit':unit}
    results['impact_peaks']=peaks
    return results

```

## config/evaluate_baseline.yaml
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
  hit_csv: /workspace/datasets/lerobots/image_frame_index.csv
  output: /workspace/outputs/flow/baseline/evaluation/evaluation.json
  overwrite: false

```

## evaluate_force.yaml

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
  hit_csv: /workspace/datasets/lerobots/image_frame_index.csv
  output: /workspace/outputs/flow/force/evaluation/evaluation.json
  overwrite: false

```

## evaluate_force_dreaming.yaml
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
    - /workspace/outputs/flow/force_dreaming/lambda_0.1/seed_0/checkpoints/best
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
  hit_csv: /workspace/datasets/lerobots/image_frame_index.csv
  output: /workspace/outputs/flow/force_dreaming/lambda_0.001/evaluation/evaluation.json
  overwrite: false

```