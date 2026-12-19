"""Two-protocol Diffusion Policy evaluation over 24 held-out episodes.

Uses shared ACT reference, FK, condition, and plotting modules to ensure
identical metrics. Recorded-observation replay is NOT closed-loop execution.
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
from .common import load_yaml
from .evaluation_policy_adapter import OfflineDiffusionPolicyAdapter
from act_pkg.evaluation_references import ReferenceSettings,read_joint_sources,reference_kinematics
from act_pkg.evaluation_metrics import hit_events,condition,compute_episode_metrics,quantiles
from act_pkg.evaluation_conditions import load_positions
from act_pkg.evaluation_plots import boxplot
from act_pkg.common import finite_difference,lowpass_zero_phase

def write_csv(path,rows):
    if not rows: raise ValueError(f'No rows for {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def verify_dataset(root,state_dim):
    info=json.loads((root/'meta'/'info.json').read_text(encoding='utf-8'))
    features=info['features']
    if features['observation.state']['shape']!=[state_dim] or features['action']['shape']!=[6]:
        raise ValueError('Validation dataset feature dimensions do not match checkpoint')
    if int(info.get('total_episodes',-1))!=24: raise ValueError('Expected 24 validation episodes')
    return info

def evaluate(config_path):
    config=load_yaml(config_path);ds=config['dataset'];ev=config['evaluation']
    references=ReferenceSettings.from_mapping(ev.get('references'))
    execution=int(ev.get('execution_steps',8))
    if execution<1: raise ValueError('execution_steps must be positive')
    adapter=OfflineDiffusionPolicyAdapter(ev['checkpoints'],ev.get('device','cuda'))
    if execution>adapter.n_action_steps:
        raise ValueError(f'execution_steps={execution} exceeds policy n_action_steps={adapter.n_action_steps}')
    root=Path(ds['root']).expanduser().resolve();verify_dataset(root,adapter.expected_state_dim)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    fps=float(ds.get('fps',60))
    # LeRobot Diffusion expects an observation history. Supply the same
    # temporal indices used during training, rather than repeating one frame.
    policy=adapter.policy
    delta={'observation.state':[i/fps for i in policy.config.observation_delta_indices]}
    delta.update({k:[i/fps for i in policy.config.observation_delta_indices]
                  for k in adapter.image_features})
    dataset=LeRobotDataset(ds['repo_id'],root=root,delta_timestamps=delta)
    grouped=defaultdict(list)
    for i in range(len(dataset)):
        sample=dataset[i]
        grouped[int(torch.as_tensor(sample['episode_index']).item())].append(sample)
    if len(grouped)!=24: raise ValueError('Expected 24 converted episodes')
    raw_root=Path(ds['raw_root']);hits=hit_events(Path(ev.get('hit_csv',raw_root/'image_frame_index.csv')))
    positions=load_positions(Path(ev['positions_csv']))
    out=Path(ev['output_directory'])
    if out.exists() and any(out.iterdir()) and not ev.get('overwrite',False):
        raise FileExistsError(f'{out} exists; set evaluation.overwrite=true')
    out.mkdir(parents=True,exist_ok=True)
    frames=[];episodes=[];latency=[];groups=defaultdict(list)
    for raw_id,internal_id in zip(range(101,125),sorted(grouped),strict=True):
        times,indices,sources=read_joint_sources(raw_root/f'episode_{raw_id:06d}')
        samples=grouped[internal_id]
        if len(samples)!=len(times): raise ValueError(f'Frame mismatch for episode {raw_id}')
        if all('frame_index' in s for s in samples):
            actual=[int(torch.as_tensor(s['frame_index']).item()) for s in samples]
            if actual!=indices.tolist(): raise ValueError(f'Frame ordering mismatch: {raw_id}')
        hit,hit_frame=hits[raw_id]
        if hit_frame not in indices or abs(times[np.where(indices==hit_frame)[0][0]]-hit)>.1:
            raise ValueError(f'Impact alignment mismatch for episode {raw_id}')
        target_data=reference_kinematics(sources,times,references,finite_difference,
            lowpass_zero_phase,ev.get('target_velocity_lowpass_hz',5.0))
        for protocol in ('teacher_forced','chunked_replay'):
            adapter.reset();actions=[]
            for index,sample in enumerate(samples):
                replan=protocol=='teacher_forced' or index%execution==0
                if replan: adapter.reset()
                observation={k:v.unsqueeze(0) for k,v in sample.items()
                             if k.startswith('observation.') and torch.is_tensor(v)}
                if adapter.device.type=='cuda': torch.cuda.synchronize(adapter.device)
                start=time.perf_counter();action=adapter.predict_one(observation)
                if adapter.device.type=='cuda': torch.cuda.synchronize(adapter.device)
                latency.append({'protocol':protocol,'episode':raw_id,'frame':index,
                    'replan':int(replan),'latency_ms':(time.perf_counter()-start)*1000})
                actions.append(action)
            velocity=np.asarray(actions)
            limits=np.asarray(ev.get('action_abs_limits',[3.14]*6),dtype=float)
            velocity=np.clip(velocity,-limits,limits)
            metrics,series=compute_episode_metrics(times,sources[references.joint_angle_reconstruction],
                velocity,hit,target_data['action_velocity'])
            series['joint_acceleration_mae_rad_s2']=np.mean(np.abs(
                finite_difference(velocity,times)-target_data['acceleration']),axis=1)
            series['gello_robot_tracking_mae_rad']=np.mean(np.abs(sources['q_gello']-sources['q_robot']),axis=1)
            c=condition(raw_id);sub=f'{c}_{positions[raw_id]}'
            for window,mask in [('overall',np.ones(len(times),bool)),('hitting_pm2s',np.abs(times-hit)<=2)]:
                for metric,values in series.items():
                    stats=quantiles(values[mask]);episodes.append({'protocol':protocol,'episode':raw_id,
                        'condition':c,'subsetting':sub,'window':window,'metric':metric,**stats})
                    for i in np.where(mask)[0]:
                        frames.append({'protocol':protocol,'episode':raw_id,'condition':c,
                            'subsetting':sub,'window':window,'metric':metric,'time':float(times[i]),
                            'value':float(values[i])})
                    for group in ('holistic',c,sub):
                        groups[(protocol,window,metric,group)].extend(values[mask].tolist())
            print(f'[{protocol}] episode {raw_id}',flush=True)
    write_csv(out/'frame_metrics.csv',frames);write_csv(out/'episode_metrics.csv',episodes)
    write_csv(out/'latency.csv',latency)
    write_csv(out/'frame_distribution_summary.csv',[
        {'protocol':p,'window':w,'metric':m,'group':g,**quantiles(v)}
        for (p,w,m,g),v in sorted(groups.items())])
    balanced=defaultdict(list)
    for row in episodes:
        for group in ('holistic',row['condition'],row['subsetting']):
            balanced[(row['protocol'],row['window'],row['metric'],group)].append(row['mean'])
    write_csv(out/'episode_balanced_summary.csv',[
        {'protocol':p,'window':w,'metric':m,'group':g,**quantiles(v)}
        for (p,w,m,g),v in sorted(balanced.items())])
    conditions=['C1_seen_positions_dark','C2_unseen_positions_normal','C3_unseen_positions_dark']
    for protocol in ('teacher_forced','chunked_replay'):
        for window in ('overall','hitting_pm2s'):
            for metric,unit in [('joint_angle_mae_rad','rad'),('ee_position_mm','mm'),
                                ('ee_orientation_deg','degrees')]:
                boxplot({c:groups[(protocol,window,metric,c)] for c in conditions},
                    f'{protocol} {window} {metric}',unit,out/'figures'/f'{protocol}_{window}_{metric}.png')
                boxplot({f'{c}_{letter}':groups[(protocol,window,metric,f'{c}_{letter}')]
                    for c,letters in zip(conditions,('abcd','efgh','efgh')) for letter in letters},
                    f'{protocol} {window} by position',unit,
                    out/'figures'/f'{protocol}_{window}_{metric}_12_subsettings.png')
    (out/'manifest.json').write_text(json.dumps({'checkpoint':ev['checkpoints'][0],
        'protocols':['teacher_forced','chunked_replay'],'execution_steps':execution,
        'references':references.__dict__,'episodes':list(range(101,125)),
        'warning':'Recorded-observation replay; not closed-loop dynamics. No wrench-head metrics.'},indent=2)+'\n')
    print(f'Evaluation complete: {out}')

def main(argv=None):
    parser=argparse.ArgumentParser(prog='diffusion_runner evaluate')
    parser.add_argument('--config',required=True)
    args=parser.parse_args(argv);evaluate(args.config)

if __name__=='__main__':main()
