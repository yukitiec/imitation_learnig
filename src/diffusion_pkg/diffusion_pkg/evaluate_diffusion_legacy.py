"""Memory-bounded action evaluation with complete per-episode reconstruction."""
from __future__ import annotations
import argparse,csv,json,subprocess,sys,time
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from .common import load_yaml,write_json
from .evaluation_policy_adapter import OfflineDiffusionPolicyAdapter,resolve_pretrained_model
from .evaluation_streaming import Moments,CSVWriter
from .evaluation_figures import six_panel

def episode_names(ranges):
 names=[]
 for start,end in ranges:
  if int(end)<int(start):raise ValueError('Invalid episode range')
  names.extend(f'episode_{i:06d}' for i in range(int(start),int(end)+1))
 return names

def raw_trajectory(root,name):
 path=Path(root)/name/'data.csv'
 with path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
 if len(rows)<2:raise ValueError(f'Insufficient frames: {path}')
 tk='time' if 'time' in rows[0] else 'elapsed_time'
 keys=next((ks for ks in ([f'q_robot_{j}' for j in range(6)],[f'q{j}' for j in range(6)]) if all(k in rows[0] for k in ks)),None)
 if keys is None:raise ValueError(f'Joint columns absent: {path}')
 t=np.asarray([float(r[tk]) for r in rows]);q=np.asarray([[float(r[k]) for k in keys] for r in rows])
 if not np.isfinite(t).all() or not np.isfinite(q).all() or not np.all(np.diff(t)>0):raise ValueError(f'Invalid raw data: {path}')
 return t,q

def reconstruction(t,q,v):
 out=np.empty_like(v,dtype=float);out[0]=q[0]
 out[1:]=q[0]+np.cumsum(.5*(v[1:]+v[:-1])*np.diff(t)[:,None],axis=0)
 return out

def evaluate(config_path):
 doc=load_yaml(config_path);ds=doc['dataset'];ev=doc['evaluation'];torch.set_num_threads(int(ev.get('torch_num_threads',2)))
 checkpoints=ev['checkpoints'];out=Path(ev['output_directory']).expanduser().resolve()
 if out.exists() and any(out.iterdir()) and not ev.get('overwrite',False):raise FileExistsError(out)
 out.mkdir(parents=True,exist_ok=True)
 print('[diffusion] Loading checkpoint',flush=True)
 adapter=OfflineDiffusionPolicyAdapter(checkpoints,str(ev.get('device','cuda')))
 from lerobot.datasets.lerobot_dataset import LeRobotDataset
 dataset=LeRobotDataset(ds['repo_id'],root=Path(ds['root']))
 loader=DataLoader(dataset,batch_size=int(ev.get('batch_size',1)),shuffle=False,num_workers=int(ev.get('num_workers',0)),pin_memory=False)
 names=episode_names(ds.get('episode_ranges',[]));raw_root=Path(ds.get('raw_root',''))
 # Raw episodes are mapped to internal indices in ascending order, as in the original evaluator.
 meta=getattr(dataset,'hf_dataset',None)
 if meta is None or 'episode_index' not in meta.column_names:raise RuntimeError('LeRobot episode_index metadata unavailable')
 internal=sorted({int(x) for x in meta['episode_index']})
 if names and len(internal)!=len(names):raise ValueError('Raw/LeRobot episode count mismatch')
 mapping=dict(zip(internal,names))
 stats=Moments();pred_stats=Moments();unc_sum=np.zeros(6);latencies=[];n=0
 current=None;vel=[];reconstruction_reports=[];figure_paths=[]
 writer=CSVWriter(out/'action_predictions.csv')
 def finalize(episode,velocity):
  if episode is None:return
  if not names or not raw_root.is_dir():return
  name=mapping[episode];t,q=raw_trajectory(raw_root,name);v=np.asarray(velocity)
  if len(t)!=len(v):raise ValueError(f'Frame mismatch for {name}: raw={len(t)} predicted={len(v)}')
  qp=reconstruction(t,q,v);error=qp-q
  root=out/'figures';p=root/f'{name}_joint_reconstruction.png';six_panel(t,q,p,f'Joint reconstruction: {name}','Joint angle [rad]',qp);figure_paths.append(str(p))
  p=root/f'{name}_joint_reconstruction_error.png';six_panel(t,error,p,f'Joint reconstruction error: {name}','Error [rad]');figure_paths.append(str(p))
  reconstruction_reports.append({'episode':name,'joint_angle_rmse':np.sqrt(np.mean(error**2,axis=0)).tolist()})
 try:
  for batch in loader:
   target=torch.as_tensor(batch['action']).cpu().numpy()
   if target.ndim==3:target=target[:,0,:]
   obs={k:v for k,v in batch.items() if k.startswith('observation.')}
   if adapter.device.type=='cuda':torch.cuda.synchronize(adapter.device)
   start=time.perf_counter();pred,unc=adapter.predict_batch(obs)
   if adapter.device.type=='cuda':torch.cuda.synchronize(adapter.device)
   latencies.append((time.perf_counter()-start)*1000)
   if pred.shape!=target.shape or unc.shape!=target.shape:raise ValueError('Shape mismatch')
   stats.update(pred-target);pred_stats.update(pred);unc_sum+=unc.sum(0)
   episodes=torch.as_tensor(batch['episode_index']).reshape(-1).tolist()
   for j,episode in enumerate(episodes):
    episode=int(episode)
    if episode!=current:
     if current is not None:finalize(current,vel)
     if current is not None and episode<=current:raise ValueError('Episode ordering changed')
     current=episode;vel=[]
    vel.append(pred[j].copy())
    row={'index':n,'episode_index':episode}
    row.update({f'pred_{k}':float(pred[j,k]) for k in range(6)})
    row.update({f'target_{k}':float(target[j,k]) for k in range(6)})
    row.update({f'uncertainty_{k}':float(unc[j,k]) for k in range(6)})
    writer.append(row);n+=1
  finalize(current,vel)
 finally:writer.close()
 if n==0:raise ValueError('Empty evaluation')
 if names and len(reconstruction_reports)!=len(names):raise ValueError('Not all episodes reconstructed')
 a=np.asarray(latencies);result={'dataset':{'repo_id':ds['repo_id'],'root':ds['root'],'frames':n,'episodes':len(internal)},
  'checkpoints':[str(resolve_pretrained_model(x)) for x in checkpoints],
  'ensemble_size':adapter.ensemble_size,'num_inference_steps':adapter.num_inference_steps,
  'per_joint_mae':stats.result()['mae'],'per_joint_rmse':stats.result()['rmse'],
  'maximum_abs_predicted_velocity':pred_stats.result()['maximum'],
  'per_joint_ensemble_std_mean':(unc_sum/n).tolist(),
  'inference_latency_ms':{'mean':float(a.mean()),'p50':float(np.percentile(a,50)),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'maximum':float(a.max())},
  'action_reconstruction':reconstruction_reports,'figures':figure_paths,'force_prediction':None}
 write_json(out/'summary.json',result)
 # Run force head separately to release the action model first. Avoid recursive evaluation.
 if (resolve_pretrained_model(checkpoints[0]).parent/'force_dream_head.pt').is_file() and ev.get('evaluate_force_head',True):
  del adapter,dataset,loader
  import gc;gc.collect()
  if torch.cuda.is_available():torch.cuda.empty_cache()
  subprocess.run([sys.executable,'-m','diffusion_pkg.runner','wrench-evaluate','--config',str(config_path)],check=True)
  result['force_prediction']={'output_directory':str(out/'wrench_future_prediction'),'protocol':'observation_conditioned_t_plus_1'}
  write_json(out/'summary.json',result)
 print(f'[diffusion] Complete {out}',flush=True);return result

def main(argv=None):
 p=argparse.ArgumentParser(prog='diffusion_runner evaluate');p.add_argument('--config',required=True);a=p.parse_args(argv);evaluate(a.config)
if __name__=='__main__':main()
