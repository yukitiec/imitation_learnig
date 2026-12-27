"""Two recorded-observation offline Diffusion protocols.

Teacher forced: reset policy and infer a new action at every frame.
Chunked replay: infer every execution_steps frames, consume the policy's
internal action queue between replanning points without future observations.
This is *open-loop recorded-state replay*, not closed-loop physical rollout.
"""
from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from .common import load_yaml,write_json
from .evaluation_policy_adapter import OfflineDiffusionPolicyAdapter
from .evaluation_streaming import Moments,CSVWriter
from .evaluation_figures import six_panel
from .evaluate_diffusion_legacy import episode_names,raw_trajectory,reconstruction

def _action(policy,pre,post,observation,device):
    processed=pre({k:v.clone() if torch.is_tensor(v) else v for k,v in observation.items()})
    processed={k:v.to(device) if torch.is_tensor(v) else v for k,v in processed.items()}
    with torch.inference_mode():
        action=post(policy.select_action(processed))
    arr=torch.as_tensor(action).detach().cpu().numpy().reshape(-1)
    if arr.shape!=(6,) or not np.isfinite(arr).all():raise ValueError('Invalid action')
    return arr.astype(np.float64)

def run(config_path):
    doc=load_yaml(config_path);ds=doc['dataset'];ev=doc['evaluation']
    torch.set_num_threads(max(1,int(ev.get('torch_num_threads',2))))
    steps=int(ev.get('execution_steps',8))
    if steps<1:raise ValueError('execution_steps must be positive')
    adapter=OfflineDiffusionPolicyAdapter(ev['checkpoints'],str(ev.get('device','cuda')))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    base=LeRobotDataset(ds['repo_id'],root=Path(ds['root']))
    metadata=getattr(base,'hf_dataset',None)
    if metadata is None or 'episode_index' not in metadata.column_names:
        raise RuntimeError('LeRobot hf_dataset episode metadata required')
    names=episode_names(ds.get('episode_ranges',[]))
    ids=sorted(set(map(int,metadata['episode_index'])))
    if len(ids)!=len(names):raise ValueError('Episode mapping mismatch')
    out=Path(ev['output_directory']).expanduser().resolve()/'two_protocols'
    if out.exists() and any(out.iterdir()) and not ev.get('overwrite',False):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    index={episode:[] for episode in ids}
    for i,e in enumerate(metadata['episode_index']):index[int(e)].append(i)
    reports={};figures=[]
    for protocol in ('teacher_forced','chunked_replay'):
        metric=Moments();maxima=Moments();latencies=[];reconstruction_reports=[]
        writer=CSVWriter(out/f'{protocol}_actions.csv')
        try:
            for episode,name in zip(ids,names):
                predictions=[];targets=[]
                adapter.reset()
                # No policy model is duplicated. Each checkpoint is evaluated sequentially.
                for local_idx,dataset_idx in enumerate(index[episode]):
                    sample=base[dataset_idx]
                    observation={k:v.unsqueeze(0) for k,v in sample.items()
                                 if k.startswith('observation.') and torch.is_tensor(v)}
                    if not observation:raise ValueError('Missing observations')
                    target=torch.as_tensor(sample['action']).detach().cpu().numpy().reshape(-1)
                    if target.shape!=(6,):raise ValueError('Action must have 6 components')
                    action_list=[]
                    start=time.perf_counter()
                    for policy,pre,post,_ in adapter.items:
                        if protocol=='teacher_forced':policy.reset()
                        # For chunked replay, select_action consumes the internal
                        # queue until empty; reset at each execution_steps boundary
                        # to force replanning using the current recorded observation.
                        elif local_idx%steps==0:policy.reset()
                        action_list.append(_action(policy,pre,post,observation,adapter.device))
                    if adapter.device.type=='cuda':torch.cuda.synchronize(adapter.device)
                    latencies.append((time.perf_counter()-start)*1000)
                    pred=np.mean(action_list,axis=0)
                    uncertainty=np.std(action_list,axis=0,ddof=1) if len(action_list)>1 else np.zeros(6)
                    metric.update((pred-target)[None]);maxima.update(pred[None]);predictions.append(pred);targets.append(target)
                    row={'episode':name,'frame':local_idx,'replanned':bool(protocol=='teacher_forced' or local_idx%steps==0)}
                    row.update({f'pred_{j}':float(pred[j]) for j in range(6)})
                    row.update({f'target_{j}':float(target[j]) for j in range(6)})
                    row.update({f'ensemble_std_{j}':float(uncertainty[j]) for j in range(6)})
                    writer.append(row)
                t,q=raw_trajectory(Path(ds['raw_root']),name)
                v=np.asarray(predictions)
                if len(t)!=len(v):raise ValueError(f'Frame mismatch {name}: {len(t)} != {len(v)}')
                integrated=reconstruction(t,q,v);error=integrated-q
                rmse=np.sqrt(np.mean(error*error,axis=0))
                reconstruction_reports.append({'episode':name,'joint_angle_rmse':rmse.tolist()})
                fig=out/protocol/f'{name}_joint_reconstruction.png'
                six_panel(t,q,fig,f'{protocol}: {name}','Joint angle [rad]',integrated);figures.append(str(fig))
                fig=out/protocol/f'{name}_joint_reconstruction_error.png'
                six_panel(t,error,fig,f'{protocol} error: {name}','Joint angle error [rad]');figures.append(str(fig))
                print(f'[diffusion {protocol}] {name}',flush=True)
        finally:writer.close()
        latency=np.asarray(latencies)
        reports[protocol]={'frames':metric.n,'per_joint_mae':metric.result()['mae'],
          'per_joint_rmse':metric.result()['rmse'],'maximum_abs_predicted_velocity':maxima.result()['maximum'],
          'inference_latency_ms':{'mean':float(latency.mean()),'p50':float(np.percentile(latency,50)),
          'p95':float(np.percentile(latency,95)),'p99':float(np.percentile(latency,99)),'maximum':float(latency.max())},
          'action_reconstruction':reconstruction_reports}
    result={'protocols':reports,'execution_steps':steps,'episodes':names,
      'description':{'teacher_forced':'Recorded observation at every frame; policy reset each frame',
      'chunked_replay':'Recorded observation at replan boundary; queued action executed for up to execution_steps frames'},
      'figures':figures}
    write_json(out/'summary.json',result)
    return result

def main(argv=None):
    p=argparse.ArgumentParser(prog='diffusion two-protocol evaluator')
    p.add_argument('--config',required=True)
    a=p.parse_args(argv);run(a.config)
if __name__=='__main__':main()
