"""Observation-conditioned future-wrench evaluation for ForceDreamingDiffusion.

Matches training's global conditioning, target normalization, and t+1 target
alignment. Never invokes diffusion denoising or supplies future actions.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .common import load_yaml
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingDiffusion
from .evaluation_policy_adapter import resolve_pretrained_model
from .evaluation_wrench_metrics import wrench_metrics, summary


def write_csv(path, rows):
    if not rows: raise ValueError(f'No rows for {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def checkpoint_root(path):
    policy=resolve_pretrained_model(path)
    root=policy.parent
    if not (root/'force_dream_head.pt').is_file():
        raise FileNotFoundError(root/'force_dream_head.pt')
    return root,policy


def force_stats(root):
    path=Path(root)/'meta'/'stats.json'
    stats=json.loads(path.read_text(encoding='utf-8'))['observation.state']
    mean=np.asarray(stats['mean'],dtype=np.float32).reshape(-1)
    std=np.asarray(stats['std'],dtype=np.float32).reshape(-1)
    if mean.shape!=(12,) or std.shape!=(12,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError(f'Invalid 12D normalization statistics: {path}')
    return mean[-6:],np.maximum(std[-6:],1e-6)


def episode_info(cfg):
    # Require explicit episode order: never silently map raw 101 to an arbitrary
    # internal LeRobot episode index.
    ranges=cfg.get('episode_ranges')
    if ranges!=[[101,124]]:
        raise ValueError('Evaluation requires episode_ranges: [[101, 124]]')
    return [f'episode_{i:06d}' for i in range(101,125)]


def load_hit_frames(path):
    """Read explicit episode/frame mapping, avoiding guessed impact timestamps."""
    with Path(path).open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    if not rows: raise ValueError('Empty hit-frame CSV')
    keys=set(rows[0]); episode_key=next((x for x in ('episode','episode_index','episode_id','episode_number') if x in keys),None)
    frame_key=next((x for x in ('image_frame_index','hitting_frame','hit_frame','frame_index') if x in keys),None)
    if episode_key is None or frame_key is None:
        raise ValueError(f'Hit CSV requires episode and hit-frame columns, found {sorted(keys)}')
    result={}
    for row in rows:
        episode=int(row[episode_key]);frame=int(row[frame_key])
        if episode in result: raise ValueError(f'Duplicate impact episode {episode}')
        result[episode]=frame
    return result


def load_positions(path):
    with Path(path).open(newline='',encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
    if not rows: raise ValueError('Empty position mapping')
    keys=set(rows[0]);ek=next((k for k in ('episode','episode_index','episode_id') if k in keys),None)
    pk=next((k for k in ('position','position_label') if k in keys),None)
    if not ek or not pk: raise ValueError('Position CSV needs episode and position columns')
    result={}
    for row in rows:
        episode=int(row[ek]);position=row[pk].strip().lower()
        if episode in result: raise ValueError(f'Duplicate position episode {episode}')
        result[episode]=position
    return result


def condition(episode):
    if 101<=episode<=108:return 'seen_dark'
    if 109<=episode<=116:return 'unseen_normal'
    if 117<=episode<=124:return 'unseen_dark'
    raise ValueError(f'Unexpected episode {episode}')


def predict_wrench(model,preprocessor,raw,device):
    """Reproduce exactly the conditioning branch in ForceDreamingDiffusion.forward.

    The checkpoint's LazyLinear weights are loaded before the first forward.
    Future wrench and future action labels are deliberately removed.
    """
    observations={k:v for k,v in raw.items() if k.startswith('observation.')}
	#normalize input
    batch=preprocessor(observations)
    batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
    work=dict(batch)
    config=model.policy.config
    if config.image_features:
        for key in config.image_features:
            if config.n_obs_steps==1 and work[key].ndim==4:
                work[key]=work[key].unsqueeze(1)
        work['observation.images']=torch.stack([work[k] for k in config.image_features],dim=-4)
    with torch.inference_mode():
        conditioning=model.policy.diffusion._prepare_global_conditioning(work)
        prediction=model.force_head(conditioning).reshape(conditioning.shape[0],model.horizon,6)
    if not torch.isfinite(prediction).all(): raise FloatingPointError('Nonfinite predicted wrench')
    return prediction.cpu().numpy()


def evaluate(config_path):
    config=load_yaml(config_path); ds=config['dataset'];ev=config['evaluation']
    checkpoints=ev['checkpoints']
    if len(checkpoints)!=1: raise ValueError('Evaluate one checkpoint per run')
    root,policy_path=checkpoint_root(checkpoints[0])
    training_root=Path(ds['training_stats_root']).expanduser().resolve()
    mean,std=force_stats(training_root)
    fps=float(ds['fps']);horizon_expected=int(ev.get('horizon',32))
    if fps<=0:raise ValueError('fps must be positive')
    names=episode_info(ds)
    hits=load_hit_frames(ev['hit_csv']);positions=load_positions(ev['positions_csv'])
    for episode in range(101,125):
        if episode not in hits or episode not in positions: raise ValueError(f'Missing hit/position for {episode}')
        expected=('a','b','c','d') if episode<=108 else ('e','f','g','h')
        if positions[episode] not in expected: raise ValueError(f'Invalid position for episode {episode}')
    for start in (101,109,117):
        counts=Counter(positions[i] for i in range(start,start+8))
        if set(counts.values())!={2} or len(counts)!=4: raise ValueError('Each condition needs two episodes per position')
    device=torch.device(ev.get('device','cuda'))
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy=DiffusionPolicy.from_pretrained(policy_path).to(device).eval()
    horizon=int(policy.config.horizon)
    if horizon!=horizon_expected:raise ValueError(f'Checkpoint horizon {horizon} != {horizon_expected}')
    preprocessor,_=make_pre_post_processors(policy.config,policy_path)
    delta={'action':[i/fps for i in policy.config.action_delta_indices],
           'observation.state':[i/fps for i in policy.config.observation_delta_indices]}
    delta.update({k:[i/fps for i in policy.config.observation_delta_indices]
                  for k in policy.config.image_features})
    base=LeRobotDataset(ds['repo_id'],root=Path(ds['root']),delta_timestamps=delta)
    dataset=ForceDreamingDataset(base,ds['prepared_root'],horizon,names)
    model=ForceDreamingDiffusion(policy,horizon).to(device).eval()
    weights=torch.load(root/'force_dream_head.pt',map_location='cpu',weights_only=True)
    model.force_head.load_state_dict(weights,strict=True)
    model.force_head.to(device).eval()
    loader=DataLoader(dataset,batch_size=int(ev.get('batch_size',1)),shuffle=False,
                      num_workers=int(ev.get('num_workers',0)),pin_memory=device.type=='cuda')
    by_episode=defaultdict(list)
    for raw in loader:
		#denormlize the predicted wrench using MEAN_STD
        predicted=predict_wrench(model,preprocessor,raw,device)*std+mean
        target=raw['future_ft'].cpu().numpy()
        valid=~raw['future_ft_is_pad'].cpu().numpy().astype(bool)
        episode=raw['episode_index'].cpu().numpy().reshape(-1)
        frames=raw['frame_index'].cpu().numpy().reshape(-1)
        for j in range(len(episode)):
            by_episode[int(episode[j])].append((int(frames[j]),predicted[j],target[j],valid[j]))
    if len(by_episode)!=24:raise ValueError('Expected 24 validation episodes')
    out=Path(ev['output_directory']).expanduser().resolve()/'wrench_future_prediction'
    if out.exists() and any(out.iterdir()) and not ev.get('overwrite',False):
        raise FileExistsError(f'{out} exists; set evaluation.overwrite=true')
    out.mkdir(parents=True,exist_ok=True)
    all_rows=[];episode_rows=[];aggregates=defaultdict(list);episode_aggregates=defaultdict(list)
    for raw_episode,internal in zip(range(101,125),sorted(by_episode),strict=True):
        records=sorted(by_episode[internal],key=lambda x:x[0]);frames=[r[0] for r in records]
        if frames!=list(range(len(records))):
            raise ValueError(f'Nonconsecutive frames in episode {raw_episode}')
        # Prepared targets are at t+1...t+horizon, NOT at the current t.
        # The first predicted future step from frame t belongs to frame t+1.
        first={frame+1:(pred[0],target[0]) for frame,pred,target,valid in records if valid[0]}
        impact=hits[raw_episode]
        if impact not in frames:raise ValueError(f'Impact frame not present: {raw_episode}')
        time_frames=np.asarray(sorted(first));times=time_frames/fps
        predicted=np.asarray([first[i][0] for i in time_frames])
        target=np.asarray([first[i][1] for i in time_frames])
        if not len(times):
            raise ValueError('No future wrench predictions')
        metrics=wrench_metrics(times,predicted,target,impact/fps)
        group=condition(raw_episode);position=positions[raw_episode]
        for frame,p,y in zip(time_frames,predicted,target):
            row={'episode':raw_episode,'condition':group,'position':position,'target_frame':int(frame),
                 'time_s':float(frame/fps)}
            row.update({f'pred_{name}':float(p[i]) for i,name in enumerate(('fx','fy','fz','tx','ty','tz'))})
            row.update({f'target_{name}':float(y[i]) for i,name in enumerate(('fx','fy','fz','tx','ty','tz'))})
            all_rows.append(row)
        episode_rows.append({'episode':raw_episode,'condition':group,'position':position,**metrics})
        for window in ('overall','impact_pm0p5s'):
            mask=np.ones(len(times),bool) if window=='overall' else np.abs(times-impact/fps)<=.5
            if not mask.any():raise ValueError(f'No impact samples for {raw_episode}')
            d=predicted[mask]-target[mask]
            error_metrics = [('force_error_N',np.linalg.norm(d[:,:3],axis=1)),
                             ('torque_error_Nm',np.linalg.norm(d[:,3:],axis=1))]
            error_metrics += [(f'{label}_error',d[:,j]) for j,label in enumerate(
                ('fx_N','fy_N','fz_N','tx_Nm','ty_Nm','tz_Nm'))]
            for metric,values in error_metrics:
                for name in ('holistic',group,f'{group}_{position}'):
                    aggregates[(name,window,metric)].extend(values.tolist())
                    episode_aggregates[(name,window,metric)].append(float(np.mean(np.abs(values))))
        print(f'[Wrench] episode {raw_episode} complete',flush=True)
    write_csv(out/'frame_predictions.csv',all_rows)
    (out/'episode_metrics.json').write_text(json.dumps(episode_rows,indent=2)+'\n')
    write_csv(out/'group_summary.csv',[{'group':g,'window':w,'metric':m,**summary(values)}
                                      for (g,w,m),values in sorted(aggregates.items())])
    write_csv(out/'episode_balanced_summary.csv',[{'group':g,'window':w,'metric':m,**summary(values)}
        for (g,w,m),values in sorted(episode_aggregates.items())])
    (out/'manifest.json').write_text(json.dumps({'checkpoint':str(root),'training_stats_root':str(training_root),
       'normalization':'training observation.state last six mean/std','target':'prepared observation_ft at t+1...t+horizon',
       'reported_forecast':'first horizon element, t+1','fps':fps,'episodes':24,
       'conditioning':'recorded observation only, no future actions','impact_window_seconds':0.5,
       'note':'Offline observation-conditioned wrench forecast, not physical closed-loop impact performance'},indent=2)+'\n')
    print(f'Wrench evaluation saved to {out}')
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(prog='diffusion_runner wrench-evaluate')
    parser.add_argument('--config',required=True)
    args=parser.parse_args(argv)
    evaluate(args.config)

if __name__=='__main__':main()
