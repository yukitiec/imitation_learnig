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
