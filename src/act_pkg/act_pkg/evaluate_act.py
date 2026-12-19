"""Two-protocol ACT offline evaluation on the 24 held-out UR5e episodes.

Teacher-forced: reset ACT queue before each frame.
Chunked replay: keep ACT queue for execution_steps frames, then reset.
Both protocols consume recorded observations; neither is closed-loop robotics.
"""
from __future__ import annotations
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .common import load_yaml, finite_difference, lowpass_zero_phase
from .evaluation_metrics import (condition, hit_events, read_raw, quantiles,
                                 compute_episode_metrics)
from .evaluation_conditions import load_positions
from .evaluation_references import ReferenceSettings, read_joint_sources, reference_kinematics
from .evaluation_plots import boxplot


def checkpoint_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    for candidate in (path, path/'pretrained_model'):
        if candidate.is_dir() and any((candidate/n).is_file() for n in
                ('model.safetensors', 'pytorch_model.bin', 'model.pt', 'model.pth')):
            return candidate
    raise FileNotFoundError(f'No ACT weights in {path}')


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f'No rows for {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(config_path: str) -> None:
    config = load_yaml(config_path)
    evaluation = config['evaluation']
    data = config['dataset']
    root = Path(data['root']).expanduser().resolve()
    raw_root = Path(data.get('raw_root', '/workspace/datasets/raw')).expanduser().resolve()
    hit_file = Path(evaluation.get('hit_csv', str(raw_root/'image_frame_index.csv')))
    positions_file = Path(evaluation['positions_csv'])
    positions = load_positions(positions_file)
    references = ReferenceSettings.from_mapping(evaluation.get('references'))
    hits = hit_events(hit_file)
    execution_steps = int(evaluation.get('execution_steps', 8))
    if execution_steps < 1:
        raise ValueError('execution_steps must be positive')
    device = torch.device(evaluation.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    output = Path(evaluation.get('output_directory', '/workspace/outputs/act/evaluation_two_protocols'))
    if output.exists() and any(output.iterdir()) and not evaluation.get('overwrite', False):
        raise FileExistsError(f'{output} exists; set evaluation.overwrite=true')
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = evaluation['checkpoints']
	
    if len(checkpoints) != 1:
        raise ValueError('Evaluate one checkpoint at a time; do not average unrelated policies')

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    dataset = LeRobotDataset(data['repo_id'], root=root)
    checkpoint = checkpoint_path(checkpoints[0])
    policy = ACTPolicy.from_pretrained(checkpoint).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, checkpoint)
    if getattr(policy.config, 'temporal_ensemble_coeff', None) is not None:
        raise ValueError('This two-protocol evaluator requires temporal_ensemble_coeff=None')
    if not hasattr(policy, 'reset') or not hasattr(policy, 'select_action'):
        raise RuntimeError('Installed ACTPolicy lacks reset/select_action queue API')
    # Converted validation episodes must be in the same order as raw episodes.
    raw_ids = list(range(101, 125))
    info = json.loads((root/'meta'/'info.json').read_text(encoding='utf-8'))
    if int(info.get('total_episodes', -1)) != 24:
        raise ValueError('Expected exactly 24 validation episodes')
    episodes = defaultdict(list)
    for i in range(len(dataset)):
        item = dataset[i]
        ep = int(torch.as_tensor(item['episode_index']).item())
        episodes[ep].append(item)
    if len(episodes) != 24:
        raise ValueError(f'Expected 24 LeRobot episodes, got {len(episodes)}')
    # Explicit order contract: converter writes episodes in ascending raw ID order.
    episode_pairs = list(zip(raw_ids, sorted(episodes), strict=True))
    all_rows = []
    episode_rows = []
    latency_rows = []
    frame_groups = defaultdict(list)
    episode_groups = defaultdict(list)
    for raw_id, internal_id in episode_pairs:
        raw_path = raw_root/f'episode_{raw_id:06d}'
        times, frames, joint_sources = read_joint_sources(raw_path)
        joints = joint_sources[references.joint_angle_reconstruction]
        reference_data = reference_kinematics(joint_sources, times, references,
            finite_difference, lowpass_zero_phase, evaluation.get('target_velocity_lowpass_hz'))
        hit_time, hit_frame = hits[raw_id]
        if hit_frame not in frames:
            raise ValueError(f'Episode {raw_id}: hit_frame_index {hit_frame} missing')
        if abs(times[np.where(frames == hit_frame)[0][0]]-hit_time) > .1:
            raise ValueError(f'Episode {raw_id}: hit_time/frame mismatch >100 ms')
        samples = episodes[internal_id]
        if len(samples) != len(times):
            raise ValueError(f'Episode {raw_id}: {len(samples)} converted vs {len(times)} raw frames')
        # Require ordered frame indices if available; otherwise rely on LeRobot order.
        if all('frame_index' in sample for sample in samples):
            actual = [int(torch.as_tensor(sample['frame_index']).item()) for sample in samples]
            if actual != frames.tolist():
                raise ValueError(f'Episode {raw_id}: LeRobot frame order mismatch')
        for protocol in ('teacher_forced', 'chunked_replay'):
            policy.reset()
            velocities = []
            for index, sample in enumerate(samples):
                if protocol == 'teacher_forced' or index % execution_steps == 0:
                    policy.reset()
                observation = {}
                for key, value in sample.items():
                    if key.startswith('observation.') and torch.is_tensor(value):
                        observation[key] = value.unsqueeze(0).to(device)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                with torch.inference_mode():
                    # Match the official LeRobot inference pipeline. The policy
                    # predicts normalized actions; the postprocessor restores
                    # physical joint-velocity units before computing metrics.
                    processed = preprocessor(observation)
                    processed = {key: value.to(device) if torch.is_tensor(value) else value
                                 for key, value in processed.items()}
                    action = postprocessor(policy.select_action(processed))
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                latency_rows.append({'protocol': protocol, 'episode': raw_id, 'frame': index,
                                     'inference_or_queue_ms': (time.perf_counter()-started)*1000,
                                     'replan': int(protocol == 'teacher_forced' or index % execution_steps == 0)})
                vector = action.detach().cpu().numpy().reshape(-1)
                if vector.shape != (6,) or not np.isfinite(vector).all():
                    raise ValueError(f'ACT returned {vector.shape}; expected six joint velocities')
                velocities.append(vector)
            velocities = np.asarray(velocities)
            limits = np.asarray(evaluation.get('action_abs_limits', [3.14]*6), dtype=float)
            velocities = np.clip(velocities, -limits, limits)
            target = reference_data['action_velocity']
            summaries, series = compute_episode_metrics(times, joints, velocities, hit_time, target)
            # Acceleration reference is independently configurable.
            predicted_acceleration = finite_difference(velocities, times)
            series['joint_acceleration_mae_rad_s2'] = np.mean(
                np.abs(predicted_acceleration-reference_data['acceleration']), axis=1)
            series['gello_robot_tracking_mae_rad'] = np.mean(
                np.abs(joint_sources['q_gello']-joint_sources['q_robot']), axis=1)
            for window, mask in (('overall', np.ones(len(times), dtype=bool)),
                                 ('hitting_pm2s', np.abs(times-hit_time) <= 2)):
                for metric in ('joint_acceleration_mae_rad_s2', 'gello_robot_tracking_mae_rad'):
                    summaries[window][metric] = quantiles(series[metric][mask])
            c = condition(raw_id)
            sub = f'{c}_{positions[raw_id]}'
            for window, metrics in summaries.items():
                for metric, summary in metrics.items():
                    episode_rows.append({'protocol': protocol, 'episode': raw_id, 'condition': c,
                        'subsetting': sub, 'window': window, 'metric': metric, **summary})
            for metric, values in series.items():
                for i, value in enumerate(values):
                    window = 'hitting_pm2s' if abs(times[i]-hit_time) <= 2 else None
                    for w in ('overall', window):
                        if w is None:
                            continue
                        row = {'protocol': protocol, 'episode': raw_id, 'condition': c,
                               'subsetting': sub, 'window': w, 'metric': metric,
                               'time': float(times[i]), 'value': float(value)}
                        all_rows.append(row)
                        frame_groups[(protocol, w, metric, 'holistic')].append(float(value))
                        frame_groups[(protocol, w, metric, c)].append(float(value))
                        frame_groups[(protocol, w, metric, sub)].append(float(value))
            for window, metrics in summaries.items():
                for metric, summary in metrics.items():
                    for group in ('holistic', c, sub):
                        episode_groups[(protocol, window, metric, group)].append(summary['mean'])
            print(f'[{protocol}] episode={raw_id} position={positions[raw_id]}', flush=True)
    write_csv(output/'frame_metrics.csv', all_rows)
    write_csv(output/'episode_metrics.csv', episode_rows)
    write_csv(output/'latency.csv', latency_rows)
    for name, groups in (('frame_distribution', frame_groups), ('episode_balanced', episode_groups)):
        rows = []
        for (protocol, window, metric, group), values in sorted(groups.items()):
            rows.append({'protocol': protocol, 'window': window, 'metric': metric,
                         'group': group, **quantiles(np.asarray(values))})
        write_csv(output/f'{name}_summary.csv', rows)
    for protocol in ('teacher_forced', 'chunked_replay'):
        for window in ('overall', 'hitting_pm2s'):
            for metric, unit in (('joint_angle_mae_rad', 'rad'),
                                 ('ee_position_mm', 'mm'), ('ee_orientation_deg', 'degrees')):
                values = {c: frame_groups[(protocol, window, metric, c)] for c in
                          ('C1_seen_positions_dark','C2_unseen_positions_normal',
                           'C3_unseen_positions_dark')}
                boxplot(values, f'{protocol}: {window} {metric}', unit,
                        output/'figures'/f'{protocol}_{window}_{metric}.png')
                subset_values = {f'{c}_{p}': frame_groups[(protocol, window, metric, f'{c}_{p}')]
                    for c, letters in (('C1_seen_positions_dark', 'abcd'),
                                       ('C2_unseen_positions_normal', 'efgh'),
                                       ('C3_unseen_positions_dark', 'efgh')) for p in letters}
                boxplot(subset_values, f'{protocol}: {window} by position', unit,
                        output/'figures'/f'{protocol}_{window}_{metric}_12_subsettings.png')
    (output/'manifest.json').write_text(json.dumps({'checkpoint': checkpoints[0],
        'protocols': ['teacher_forced', 'chunked_replay'], 'execution_steps': execution_steps,
        'episodes': raw_ids, 'references': references.__dict__, 'position_map': str(positions_file), 'hit_csv': str(hit_file),
        'note': 'Recorded-observation replay; no closed-loop feedback or inference scheduling.'}, indent=2)+'\n')
    print(f'Evaluation complete: {output}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='act_runner evaluate')
    parser.add_argument('--config', required=True)
    args = parser.parse_args(argv)
    evaluate(args.config)


if __name__ == '__main__':
    main()
