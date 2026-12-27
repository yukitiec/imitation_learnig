"""One-episode-at-a-time future-wrench evaluation, t+1 alignment."""
from __future__ import annotations
import argparse,csv,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from .common import load_yaml,write_json
from .evaluation_policy_adapter import resolve_pretrained_model
from .evaluation_streaming import CSVWriter
from .evaluation_wrench_metrics import wrench_metrics,summary
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingDiffusion

def _mapping(path,episode_candidates,frame_candidates):
 with Path(path).open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
 if not rows:raise ValueError(f'Empty CSV {path}')
 ek=next((k for k in episode_candidates if k in rows[0]),None)
 fk=next((k for k in frame_candidates if k in rows[0]),None)
 if ek is None or fk is None:raise ValueError(f'Invalid CSV columns {path}')
 result={}
 for row in rows:
  i=int(row[ek]);value=row[fk];value=int(value) if fk!='position' else value.strip().lower()
  if i in result:raise ValueError(f'Duplicate episode {i}')
  result[i]=value
 return result

def predict(model,preprocessor,raw,device):
 obs={k:v for k,v in raw.items() if k.startswith('observation.')}
 batch=preprocessor(obs);work={k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
 config=model.policy.config
 if config.image_features:
  for key in config.image_features:
   if config.n_obs_steps==1 and work[key].ndim==4:work[key]=work[key].unsqueeze(1)
  work['observation.images']=torch.stack([work[k] for k in config.image_features],dim=-4)
 with torch.inference_mode():
  conditioning=model.policy.diffusion._prepare_global_conditioning(work)
  prediction=model.force_head(conditioning).reshape(conditioning.shape[0],model.horizon,6)
 return prediction.detach().cpu().numpy()

def evaluate(config_path):
 doc=load_yaml(config_path);ds=doc['dataset'];ev=doc['evaluation'];torch.set_num_threads(int(ev.get('torch_num_threads',2)))
 if len(ev['checkpoints'])!=1:raise ValueError('One checkpoint required')
 policy_path=resolve_pretrained_model(ev['checkpoints'][0]);head=policy_path.parent/'force_dream_head.pt'
 if not head.is_file():raise FileNotFoundError(head)
 stats=json.loads((Path(ds['training_stats_root'])/'meta'/'stats.json').read_text())['observation.state']
 mean=np.asarray(stats['mean'][-6:],dtype=float);std=np.maximum(np.asarray(stats['std'][-6:],dtype=float),1e-6)
 if mean.shape!=(6,) or std.shape!=(6,) or not np.isfinite(mean).all() or not np.isfinite(std).all():raise ValueError('Invalid training stats')
 fps=float(ds['fps']);names=[f'episode_{i:06d}' for i in range(101,125)]
 if ds['episode_ranges']!=[[101,124]]:raise ValueError('Expected 101-124')
 hits=_mapping(ev['hit_csv'],('idx_episode','episode','episode_index','episode_id'),('hit_frame_index','image_frame_index','hitting_frame','frame_index'))
 positions=_mapping(ev['positions_csv'],('idx_episode','episode','episode_index','episode_id'),('position',))
 for i in range(101,125):
  if i not in hits or i not in positions:raise ValueError(f'Missing episode metadata {i}')
  if positions[i] not in ('abcd' if i<=108 else 'efgh'):raise ValueError('Invalid position')
 device=torch.device(ev.get('device','cuda'))
 from lerobot.datasets.lerobot_dataset import LeRobotDataset
 from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
 from lerobot.policies.factory import make_pre_post_processors
 policy=DiffusionPolicy.from_pretrained(policy_path).to(device).eval();horizon=int(policy.config.horizon)
 if horizon!=int(ev.get('horizon',32)):raise ValueError('Horizon mismatch')
 preprocessor,_=make_pre_post_processors(policy.config,policy_path)
 delta={'action':[i/fps for i in policy.config.action_delta_indices], 'observation.state':[i/fps for i in policy.config.observation_delta_indices]}
 delta.update({k:[i/fps for i in policy.config.observation_delta_indices] for k in policy.config.image_features})
 base=LeRobotDataset(ds['repo_id'],root=Path(ds['root']),delta_timestamps=delta)
 dataset=ForceDreamingDataset(base,ds['prepared_root'],horizon,names)
 model=ForceDreamingDiffusion(policy,horizon).to(device).eval()
 # LazyLinear may require a first conditioning forward before loading weights.
 weights=torch.load(head,map_location='cpu',weights_only=True)
 loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=int(ev.get('num_workers',0)),pin_memory=False)
 out=Path(ev['output_directory'])/'wrench_future_prediction'
 if out.exists() and any(out.iterdir()) and not ev.get('overwrite',False):raise FileExistsError(out)
 out.mkdir(parents=True,exist_ok=True)
 writer=CSVWriter(out/'frame_predictions.csv');episode_reports=[];aggregates=defaultdict(list);balanced=defaultdict(list)
 current=None;records=[];internal_seen=[];loaded=False
 def finish(internal,rows):
  if internal is None:return
  raw_id=101+len(internal_seen)-1
  if raw_id>124:raise ValueError('More than 24 episodes')
  ordered=sorted(rows,key=lambda r:r[0]);frames=[r[0] for r in ordered]
  if frames!=list(range(len(frames))):raise ValueError(f'Frame alignment failed {raw_id}')
  first={frame+1:(pred[0],target[0]) for frame,pred,target,valid in ordered if valid[0]}
  if hits[raw_id] not in frames or not first:raise ValueError(f'Impact/forecast missing {raw_id}')
  keys=np.asarray(sorted(first));times=keys/fps;p=np.asarray([first[i][0] for i in keys]);y=np.asarray([first[i][1] for i in keys])
  result=wrench_metrics(times,p,y,hits[raw_id]/fps)
  group='seen_dark' if raw_id<=108 else ('unseen_normal' if raw_id<=116 else 'unseen_dark')
  pos=positions[raw_id];episode_reports.append({'episode':raw_id,'condition':group,'position':pos,**result})
  for frame,pr,gt in zip(keys,p,y):
   row={'episode':raw_id,'condition':group,'position':pos,'target_frame':int(frame),'time_s':float(frame/fps)}
   row.update({f'pred_{k}':float(pr[j]) for j,k in enumerate(('fx','fy','fz','tx','ty','tz'))})
   row.update({f'target_{k}':float(gt[j]) for j,k in enumerate(('fx','fy','fz','tx','ty','tz'))});writer.append(row)
  for window in ('overall','impact_pm0p5s'):
   mask=np.ones(len(times),bool) if window=='overall' else np.abs(times-hits[raw_id]/fps)<=.5
   if not mask.any():raise ValueError('Empty impact window')
   d=p[mask]-y[mask];metrics=[('force_error_N',np.linalg.norm(d[:,:3],axis=1)),('torque_error_Nm',np.linalg.norm(d[:,3:],axis=1))]
   metrics += [(f'{label}_error',d[:,j]) for j,label in enumerate(('fx_N','fy_N','fz_N','tx_Nm','ty_Nm','tz_Nm'))]
   for metric,values in metrics:
    for key in ('holistic',group,f'{group}_{pos}'):
     aggregates[(key,window,metric)].extend(values.tolist());balanced[(key,window,metric)].append(float(np.mean(np.abs(values))))
  print(f'[wrench] episode={raw_id} complete',flush=True)
 try:
  for raw in loader:
   internal=int(torch.as_tensor(raw['episode_index']).reshape(-1)[0])
   if internal!=current:
    if current is not None:finish(current,records)
    if internal in internal_seen:raise ValueError('Noncontiguous episodes')
    internal_seen.append(internal);current=internal;records=[]
   if not loaded:
    # Build lazy force head with real observation conditioning before strict load.
    with torch.inference_mode():predict(model,preprocessor,raw,device)
    model.force_head.load_state_dict(weights,strict=True);loaded=True
   pred=predict(model,preprocessor,raw,device)[0]*std+mean
   target=raw['future_ft'].cpu().numpy()[0];valid=~raw['future_ft_is_pad'].cpu().numpy()[0].astype(bool)
   frame=int(torch.as_tensor(raw['frame_index']).reshape(-1)[0]);records.append((frame,pred,target,valid))
  finish(current,records)
 finally:writer.close()
 if len(episode_reports)!=24:raise ValueError('Expected exactly 24 episodes')
 write_json(out/'episode_metrics.json',episode_reports)
 for filename,source in [('group_summary.csv',aggregates),('episode_balanced_summary.csv',balanced)]:
  csvout=CSVWriter(out/filename)
  try:
   for (group,window,metric),values in sorted(source.items()):csvout.append({'group':group,'window':window,'metric':metric,**summary(values)})
  finally:csvout.close()
 write_json(out/'manifest.json',{'checkpoint':str(policy_path),'training_stats_root':ds['training_stats_root'],'normalization':'training observation.state last six mean/std','reported_forecast':'first future horizon element, t+1','episodes':24,'conditioning':'recorded observations only','impact_window_seconds':.5})
 return out

def main(argv=None):
 p=argparse.ArgumentParser(prog='diffusion_runner wrench-evaluate');p.add_argument('--config',required=True);a=p.parse_args(argv);evaluate(a.config)

if __name__=='__main__':
	main()
