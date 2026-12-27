"""Memory-bounded ACT evaluation of 24 recorded UR5e episodes.

Teacher forced resets each frame; chunked replay resets every execution_steps.
All observations are recorded; no robot motion or closed-loop feedback.
"""
from __future__ import annotations
import argparse
import csv
import gc
import json
import os
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from .common import load_yaml, finite_difference, lowpass_zero_phase
from .evaluation_metrics import condition, hit_events, quantiles, compute_episode_metrics
from .evaluation_conditions import load_positions
from .evaluation_references import ReferenceSettings, read_joint_sources, reference_kinematics
from .evaluation_plots import boxplot

PROTOCOLS = ('teacher_forced', 'chunked_replay')
WINDOWS = ('overall', 'hitting_pm2s')
RAW_IDS = tuple(range(101, 125))


def checkpoint_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    for candidate in (path, path / 'pretrained_model'):
        if candidate.is_dir() and any((candidate / n).is_file() for n in
                ('model.safetensors', 'pytorch_model.bin', 'model.pt', 'model.pth')):
            return candidate
    raise FileNotFoundError(f'No ACT weights in {path}')


class CSVStream:
    """Append rows immediately; never hold frame-level metrics in RAM."""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('w', newline='', encoding='utf-8')
        self.writer = None
        self.count = 0

    def write(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.count += 1

    def close(self):
        self.file.flush()
        self.file.close()


def index_episodes(dataset):
    """Read only metadata columns, never decode all images to group episodes."""
    table = getattr(dataset, 'hf_dataset', None)
    if table is None or 'episode_index' not in table.column_names:
        raise RuntimeError('LeRobotDataset.hf_dataset episode_index metadata unavailable; '
                           'refusing memory-intensive dataset[i] full scan')
    ids = np.asarray(table['episode_index'], dtype=np.int64)
    groups = defaultdict(list)
    for i, ep in enumerate(ids):
        groups[int(ep)].append(i)
    if len(groups) != 24:
        raise ValueError(f'Expected 24 episodes, found {len(groups)}')
    return groups


def infer_one(policy, preprocessor, postprocessor, sample, device):
    observation = {k: v.unsqueeze(0).to(device) for k, v in sample.items()
                   if k.startswith('observation.') and torch.is_tensor(v)}
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        processed = preprocessor(observation)
        processed = {k: v.to(device) if torch.is_tensor(v) else v
                     for k, v in processed.items()}
        action = postprocessor(policy.select_action(processed))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - started) * 1000
    vector = action.detach().cpu().numpy().reshape(-1)
    if vector.shape != (6,) or not np.isfinite(vector).all():
        raise ValueError(f'ACT returned {vector.shape}; expected six finite velocities')
    return vector, ms


def evaluate(config_path: str) -> None:
    cfg = load_yaml(config_path)
    evaluation, data = cfg['evaluation'], cfg['dataset']
    root = Path(data['root']).expanduser().resolve()
    raw_root = Path(data.get('raw_root', '/workspace/datasets/raw')).expanduser().resolve()
    positions_file = Path(evaluation['positions_csv'])
    hit_file = Path(evaluation.get('hit_csv', str(raw_root / 'image_frame_index.csv')))
    positions, hits = load_positions(positions_file), hit_events(hit_file)
    references = ReferenceSettings.from_mapping(evaluation.get('references'))
    execution_steps = int(evaluation.get('execution_steps', 8))
    if execution_steps < 1:
        raise ValueError('execution_steps must be positive')
    device = torch.device(evaluation.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    checkpoints = evaluation['checkpoints']
    if len(checkpoints) != 1:
        raise ValueError('Evaluate one checkpoint at a time')
    output = Path(evaluation.get('output_directory', '/workspace/outputs/act/evaluation_two_protocols'))
    if output.exists() and any(output.iterdir()) and not evaluation.get('overwrite', False):
        raise FileExistsError(f'{output} exists; set evaluation.overwrite=true')
    output.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / 'meta' / 'info.json').read_text(encoding='utf-8'))
    if int(info.get('total_episodes', -1)) != 24:
        raise ValueError('Expected exactly 24 validation episodes')

    # Prevent CPU thread oversubscription and decode-worker proliferation.
    torch.set_num_threads(max(1, int(evaluation.get('torch_num_threads', 2))))
    torch.set_num_interop_threads(1)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    print('Opening LeRobot dataset metadata', flush=True)
    print('[ACT EVAL] Loading LeRobot metadata/dataset', flush=True)
    dataset = LeRobotDataset(data['repo_id'], root=root)
    groups = index_episodes(dataset)
    checkpoint = checkpoint_path(checkpoints[0])
    print(f'Loading ACT checkpoint: {checkpoint}', flush=True)
    # Load directly onto the requested device only after checkpoint reconstruction.
    print(f'[ACT EVAL] Loading checkpoint: {checkpoint}', flush=True)
    policy = ACTPolicy.from_pretrained(checkpoint).to(device).eval()
    print('[ACT EVAL] Checkpoint ready', flush=True)
    preprocessor, postprocessor = make_pre_post_processors(policy.config, checkpoint)
    if getattr(policy.config, 'temporal_ensemble_coeff', None) is not None:
        raise ValueError('Two-protocol evaluator requires temporal_ensemble_coeff=None')
    if not hasattr(policy, 'reset') or not hasattr(policy, 'select_action'):
        raise RuntimeError('ACTPolicy lacks reset/select_action API')

    episode_groups = defaultdict(list)
    # Plot distributions are much smaller than decoded video, but still bounded
    # by optional sampling for long recordings.
    frame_groups = defaultdict(list)
    plot_limit = max(1, int(evaluation.get('plot_samples_per_group', 10000)))
    rng = np.random.default_rng(0)
    def add_plot(key, value):
        group = frame_groups[key]
        if len(group) < plot_limit:
            group.append(value)
        else:
            # Reservoir sampling bounds memory while retaining representative plots.
            seen[key] += 1
            j = int(rng.integers(0, seen[key]))
            if j < plot_limit:
                group[j] = value
    seen = defaultdict(lambda: plot_limit)

    with ExitStack() as stack:
        frame_csv = CSVStream(output / 'frame_metrics.csv')
        episode_csv = CSVStream(output / 'episode_metrics.csv')
        latency_csv = CSVStream(output / 'latency.csv')
        for stream in (frame_csv, episode_csv, latency_csv):
            stack.callback(stream.close)
        for raw_id, internal_id in zip(RAW_IDS, sorted(groups), strict=True):
            raw_path = raw_root / f'episode_{raw_id:06d}'
            times, frames, sources = read_joint_sources(raw_path)
            joints = sources[references.joint_angle_reconstruction]
            ref = reference_kinematics(sources, times, references,
                finite_difference, lowpass_zero_phase, evaluation.get('target_velocity_lowpass_hz'))
            hit_time, hit_frame = hits[raw_id]
            if hit_frame not in frames or abs(times[np.where(frames == hit_frame)[0][0]] - hit_time) > .1:
                raise ValueError(f'Episode {raw_id}: hit time/frame mismatch')
            indices = groups[internal_id]
            if len(indices) != len(times):
                raise ValueError(f'Episode {raw_id}: converted/raw length mismatch')
            for protocol in PROTOCOLS:
                policy.reset()
                velocities = np.empty((len(indices), 6), dtype=np.float64)
                for local_i, dataset_i in enumerate(indices):
                    if protocol == 'teacher_forced' or local_i % execution_steps == 0:
                        policy.reset()
                    sample = dataset[dataset_i]  # Only one decoded observation at a time.
                    if 'frame_index' in sample and int(torch.as_tensor(sample['frame_index']).item()) != int(frames[local_i]):
                        raise ValueError(f'Episode {raw_id}: frame order mismatch at {local_i}')
                    vector, latency_ms = infer_one(policy, preprocessor, postprocessor, sample, device)
                    velocities[local_i] = vector
                    latency_csv.write({'protocol': protocol, 'episode': raw_id, 'frame': local_i,
                        'inference_or_queue_ms': latency_ms,
                        'replan': int(protocol == 'teacher_forced' or local_i % execution_steps == 0)})
                    del sample
                limits = np.asarray(evaluation.get('action_abs_limits', [3.14] * 6), dtype=float)
                velocities = np.clip(velocities, -limits, limits)
                summaries, series = compute_episode_metrics(times, joints, velocities, hit_time,
                                                             ref['action_velocity'])
                acceleration = finite_difference(velocities, times)
                series['joint_acceleration_mae_rad_s2'] = np.mean(
                    np.abs(acceleration - ref['acceleration']), axis=1)
                series['gello_robot_tracking_mae_rad'] = np.mean(
                    np.abs(sources['q_gello'] - sources['q_robot']), axis=1)
                masks = {'overall': np.ones(len(times), dtype=bool),
                         'hitting_pm2s': np.abs(times - hit_time) <= 2}
                for window, mask in masks.items():
                    for metric in ('joint_acceleration_mae_rad_s2', 'gello_robot_tracking_mae_rad'):
                        summaries[window][metric] = quantiles(series[metric][mask])
                c = condition(raw_id)
                sub = f'{c}_{positions[raw_id]}'
                for window, metrics in summaries.items():
                    for metric, summary in metrics.items():
                        episode_csv.write({'protocol': protocol, 'episode': raw_id, 'condition': c,
                            'subsetting': sub, 'window': window, 'metric': metric, **summary})
                        for group in ('holistic', c, sub):
                            episode_groups[(protocol, window, metric, group)].append(summary['mean'])
                for metric, values in series.items():
                    for i, value in enumerate(values):
                        for window in ('overall', 'hitting_pm2s'):
                            if window == 'hitting_pm2s' and not masks[window][i]:
                                continue
                            v = float(value)
                            frame_csv.write({'protocol': protocol, 'episode': raw_id,
                                'condition': c, 'subsetting': sub, 'window': window,
                                'metric': metric, 'time': float(times[i]), 'value': v})
                            for group in ('holistic', c, sub):
                                add_plot((protocol, window, metric, group), v)
                print(f'[{protocol}] episode={raw_id} position={positions[raw_id]}', flush=True)
                del velocities, acceleration, summaries, series
                gc.collect()
            del times, frames, sources, joints, ref
            gc.collect()
        for name, groups_out in (('frame_distribution', frame_groups),
                                 ('episode_balanced', episode_groups)):
            summary_csv = CSVStream(output / f'{name}_summary.csv')
            try:
                for (protocol, window, metric, group), values in sorted(groups_out.items()):
                    summary_csv.write({'protocol': protocol, 'window': window,
                        'metric': metric, 'group': group, **quantiles(np.asarray(values))})
            finally:
                summary_csv.close()
        for protocol in PROTOCOLS:
            for window in WINDOWS:
                for metric, unit in (('joint_angle_mae_rad', 'rad'),
                                     ('ee_position_mm', 'mm'),
                                     ('ee_orientation_deg', 'degrees')):
                    values = {c: frame_groups[(protocol, window, metric, c)] for c in
                        ('C1_seen_positions_dark', 'C2_unseen_positions_normal',
                         'C3_unseen_positions_dark')}
                    boxplot(values, f'{protocol}: {window} {metric}', unit,
                        output / 'figures' / f'{protocol}_{window}_{metric}.png')
                    subsets = {f'{c}_{p}': frame_groups[(protocol, window, metric, f'{c}_{p}')]
                        for c, letters in (('C1_seen_positions_dark', 'abcd'),
                                           ('C2_unseen_positions_normal', 'efgh'),
                                           ('C3_unseen_positions_dark', 'efgh')) for p in letters}
                    boxplot(subsets, f'{protocol}: {window} by position', unit,
                        output / 'figures' / f'{protocol}_{window}_{metric}_12_subsettings.png')
    (output / 'manifest.json').write_text(json.dumps({
        'checkpoint': checkpoints[0], 'protocols': PROTOCOLS,
        'execution_steps': execution_steps, 'episodes': RAW_IDS,
        'references': references.__dict__, 'position_map': str(positions_file),
        'hit_csv': str(hit_file), 'plot_samples_per_group': plot_limit,
        'note': 'Recorded-observation replay; no closed-loop feedback or inference scheduling.'
    }, indent=2) + '\n')
    print(f'Evaluation complete: {output}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='act_runner evaluate')
    parser.add_argument('--config', required=True)
    args = parser.parse_args(argv)
    evaluate(args.config)


if __name__ == '__main__':
    main()
