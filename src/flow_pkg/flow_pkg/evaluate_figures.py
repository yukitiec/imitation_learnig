"""Memory-bounded, two-protocol recorded-observation Flow evaluation."""
from __future__ import annotations
import csv,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np,torch
from .evaluation_references import References,raw_trajectories,derivative,filtered_velocity,integrate
from .evaluation_conditions import read_mapping,condition,hit_frames
from .evaluation_metrics import stats,fk_errors
from .evaluation_plots import boxplot,wrench_series_plot,wrench_error_boxplots
from .evaluation_wrench import evaluate_wrench

class Writer:
 def __init__(self,path):
  path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
  self.stream=path.open('w',newline='',encoding='utf-8');self.writer=None
 def append(self,row):
  if self.writer is None:
   self.writer=csv.DictWriter(self.stream,fieldnames=list(row));self.writer.writeheader()
  self.writer.writerow(row)
 def close(self):self.stream.close()

def model_path(path):
 p=Path(path).expanduser().resolve()
 for candidate in (p,p/'pretrained_model'):
  if (candidate/'model.pt').is_file() and (candidate/'config.json').is_file():return candidate
 raise FileNotFoundError(p)

def as_observation(sample,device,mode):
 keys=['state','left','right']+(['left_flow','right_flow'] if mode=='dis' else [])
 if any(k not in sample for k in keys):raise KeyError('Missing observation feature')
 return {k:torch.as_tensor(sample[k]).unsqueeze(0).to(device) for k in keys}

def sample_plan(model,obs,seed):
 gen=torch.Generator(device=obs['state'].device).manual_seed(int(seed))
 noise=torch.randn((1,model.config.horizon,6),device=obs['state'].device,generator=gen)
 return model.sample(obs['state'],obs['left'],obs['right'],noise=noise,
  left_flow=obs.get('left_flow'),right_flow=obs.get('right_flow'),return_force=model.config.force_dreaming)

def evaluate_with_figures(args):
 from .runner import read_config,dataset_from_config
 from .model import FlowPolicy
 cfg=read_config(args.config);ev=cfg['evaluation'];ds=cfg['dataset'];refs=References.from_dict(ev.get('references'))
 if len(ev['checkpoints'])!=1:raise ValueError('Exactly one checkpoint required')
 device=torch.device(ev.get('device','cuda'))
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 torch.set_num_threads(max(1,int(ev.get('torch_num_threads',2))))
 model=FlowPolicy.load(model_path(ev['checkpoints'][0]),device).eval()
 execution=int(ev.get('execution_steps',8));offset=int(model.config.n_obs_steps)-1
 if execution<1 or execution>int(model.config.n_action_steps):raise ValueError('execution_steps out of bounds')
 if offset<0 or offset+execution>int(model.config.horizon):raise ValueError('Chunk offset exceeds horizon')
 seeds=[int(s) for s in ev.get('noise_seeds',[0,1,2,3,4])]
 if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Noise seeds must be nonempty and unique')
 dataset=dataset_from_config(cfg,model.config)
 # Prefer metadata-only indexing: never materialize decoded camera images.
 # FlowDataset exposes its LeRobotDataset as `.base`, not `.dataset`.
 base=getattr(dataset,'base',None)
 if base is None:
  base=getattr(dataset,'dataset',None)
 if base is None:
  raise RuntimeError('FlowDataset has no underlying LeRobotDataset (.base)')
 table=getattr(base,'hf_dataset',None)
 if table is None or not {'episode_index','frame_index'}.issubset(set(table.column_names)):
  raise RuntimeError('Underlying LeRobot hf_dataset lacks episode/frame metadata')
 if len(table)!=len(dataset):
  raise ValueError('FlowDataset and LeRobot metadata lengths differ')
 indices=defaultdict(list)
 for idx,(e,f) in enumerate(zip(table['episode_index'],table['frame_index'])):
  indices[int(e)].append((int(f),idx))
 if len(indices)!=24:raise ValueError('Expected 24 validation episodes')
 if ds.get('episode_ranges')!=[[101,124]]:raise ValueError('Expected explicit raw episodes 101..124')
 mapping=read_mapping(ev['positions_csv']);hits=hit_frames(ev['hit_csv'])
 output=Path(ev['output']).expanduser().resolve();root=output.parent
 if output.exists() and not ev.get('overwrite',False):raise FileExistsError(output)
 if root.exists() and any(root.glob('frame_metrics.csv')) and not ev.get('overwrite',False):raise FileExistsError(root/'frame_metrics.csv')
 root.mkdir(parents=True,exist_ok=True)
 writers={name:Writer(root/name) for name in ('frame_metrics.csv','episode_metrics.csv','latency.csv','wrench_frame_metrics.csv')}
 distributions=defaultdict(list);episode_means=defaultdict(list);force_groups=defaultdict(list);force_box=defaultdict(list)
 wrench_reports=[];episode_count=0
 try:
  with torch.inference_mode():
   for raw_id,internal in zip(range(101,125),sorted(indices)):
    entries=sorted(indices[internal]);frames=[f for f,_ in entries]
    if frames!=list(range(len(entries))):raise ValueError(f'Nonconsecutive frames: {raw_id}')
    times,sources=raw_trajectories(Path(ds['raw_root']),raw_id)
    if len(times)!=len(entries):raise ValueError(f'Frame mismatch {raw_id}')
    hit=hits[raw_id]
    if hit not in frames:raise ValueError(f'Missing hit frame {raw_id}')
    hit_time=float(times[hit]);group=condition(raw_id);sub=f'{group}_{mapping[raw_id]}'
    target_v=derivative(sources[refs.action_prediction],times)
    accel_v=filtered_velocity(sources[refs.acceleration],times,ev.get('target_velocity_lowpass_hz',5.0))
    target_acc=derivative(accel_v,times)
    for protocol in ('teacher_forced','chunked_replay'):
     velocity=np.empty((len(times),6));w_times=[];w_pred=[];w_target=[]
     action_plan=None;ft_plan=None
     for i,(_,dataset_index) in enumerate(entries):
      # Only decode frames at planning boundaries for chunked replay.
      replan=protocol=='teacher_forced' or i%execution==0
      if replan:
       sample=dataset[dataset_index];obs=as_observation(sample,device,model.config.image_processing_method)
       plans=[];forces=[]
       for seed in seeds:
        if device.type=='cuda':torch.cuda.synchronize(device)
        start=time.perf_counter();res=sample_plan(model,obs,seed+raw_id*100003+i)
        if device.type=='cuda':torch.cuda.synchronize(device)
        writers['latency.csv'].append({'episode':raw_id,'protocol':protocol,'frame':i,'seed':seed,'latency_ms':(time.perf_counter()-start)*1000})
        action,ft=res if isinstance(res,tuple) else (res,None)
        plans.append(action[0].detach().cpu().numpy())
        if ft is not None:forces.append(ft[0].detach().cpu().numpy())
       action_plan=np.mean(plans,axis=0);ft_plan=np.mean(forces,axis=0) if forces else None
       del obs,plans,forces,res,action,ft
      j=offset if protocol=='teacher_forced' else offset+i%execution
      velocity[i]=action_plan[j]
      if model.config.force_dreaming and replan and i+1<len(times):
       if ft_plan is None:raise ValueError('Missing force prediction head')
       # t+1 target. A newly sampled plan is scored only at its own time.
       target=torch.as_tensor(sample['future_ft']).cpu().numpy()[0]
       valid=sample.get('force_valid')
       if valid is not None and not bool(torch.as_tensor(valid).reshape(-1)[0]):
        pass
       else:
        predicted=np.asarray(ft_plan[0],dtype=float)
        if predicted.shape!=(6,) or target.shape!=(6,) or not np.isfinite(predicted).all():raise ValueError('Invalid wrench')
        w_times.append(times[i+1]);w_pred.append(predicted);w_target.append(target)
        error=predicted-target
        row={'episode':raw_id,'protocol':protocol,'condition':group,'subsetting':sub,
         'target_frame':i+1,'time_s':float(times[i+1]),'hit_time_s':hit_time,
         **{f'{axis}_error':float(error[k]) for k,axis in enumerate(('fx','fy','fz','tx','ty','tz'))},
         'force_error_N':float(np.linalg.norm(error[:3])),'torque_error_Nm':float(np.linalg.norm(error[3:]))}
        writers['wrench_frame_metrics.csv'].append(row)
        for window,inside in (('overall',True),('impact_pm0p5s',abs(times[i+1]-hit_time)<=.5)):
         if inside:
          for metric in ('force_error_N','torque_error_Nm'):
           for key in ('holistic',group,sub):force_groups[(protocol,window,metric,key)].append(row[metric])
          for axis in ('fx','fy','fz','tx','ty','tz'):force_box[(protocol,window,axis)].append(abs(row[f'{axis}_error']))
      if replan:del sample
     reconstructed=integrate(sources[refs.joint_angle_reconstruction][0],velocity,times)
     ee_pos,ee_ori=fk_errors(reconstructed,sources[refs.joint_angle_reconstruction])
     measures={'action_velocity_mae_rad_s':np.mean(np.abs(velocity-target_v),axis=1),
      'joint_angle_mae_rad':np.mean(np.abs(reconstructed-sources[refs.joint_angle_reconstruction]),axis=1),
      'ee_position_mm':ee_pos,'ee_orientation_deg':ee_ori,
      'acceleration_mae_rad_s2':np.mean(np.abs(derivative(velocity,times)-target_acc),axis=1),
      'gello_robot_tracking_mae_rad':np.mean(np.abs(sources['q_gello']-sources['q_robot']),axis=1)}
     for window,mask in (('overall',np.ones(len(times),bool)),('impact_pm2s',np.abs(times-hit_time)<=2)):
      for metric,values in measures.items():
       selected=values[mask]
       writers['episode_metrics.csv'].append({'episode':raw_id,'protocol':protocol,'condition':group,'subsetting':sub,'window':window,'metric':metric,**stats(selected)})
       for frame in np.flatnonzero(mask):writers['frame_metrics.csv'].append({'episode':raw_id,'protocol':protocol,'condition':group,'subsetting':sub,'window':window,'metric':metric,'frame':int(frame),'time_s':float(times[frame]),'value':float(values[frame])})
       for key in ('holistic',group,sub):
        distributions[(protocol,window,metric,key)].extend(selected.tolist())
        episode_means[(protocol,window,metric,key)].append(float(selected.mean()))
     if model.config.force_dreaming:
      if not w_times:raise ValueError(f'No valid force forecasts {raw_id} {protocol}')
      wt=np.asarray(w_times);wp=np.asarray(w_pred);wy=np.asarray(w_target)
      # Sparse chunked impact window may be empty; explicitly mark as unavailable.
      if np.any(np.abs(wt-hit_time)<=.5):
       metrics=evaluate_wrench(wt,wp,wy,hit_time)
      else:
       metrics={'overall':evaluate_wrench(wt,wp,wy,hit_time,window=float(np.max(np.abs(wt-hit_time))+1))['overall'],
        'impact_pm0p5s':None,'impact_peaks':None,'note':'No replanning forecast within impact window'}
      wrench_reports.append({'episode':raw_id,'protocol':protocol,'condition':group,'subsetting':sub,'metrics':metrics})
      wrench_series_plot(wt,wp,wy,hit_time,root/'figures'/'wrench'/f'episode_{raw_id:06d}_{protocol}.png',f'Episode {raw_id}: {protocol} t+1 wrench')
     print(f'[flow] {raw_id} {protocol} completed',flush=True)
    episode_count+=1
 finally:
  for writer in writers.values():writer.close()
 # CSV summary written without storing all frame rows.
 for name,source in (('frame_distribution_summary.csv',distributions),('episode_balanced_summary.csv',episode_means)):
  w=Writer(root/name)
  try:
   for (protocol,window,metric,group),values in sorted(source.items()):w.append({'protocol':protocol,'window':window,'metric':metric,'group':group,**stats(values)})
  finally:w.close()
 if model.config.force_dreaming:
  (root/'wrench_episode_metrics.json').write_text(json.dumps(wrench_reports,indent=2)+'\n')
  w=Writer(root/'wrench_group_summary.csv')
  try:
   for (protocol,window,metric,group),values in sorted(force_groups.items()):w.append({'protocol':protocol,'window':window,'metric':metric,'group':group,**stats(values)})
  finally:w.close()
  for (protocol,window,axis),values in sorted(force_box.items()):
   boxplot({axis:values},f'{protocol}: {axis} {window}','Absolute error [N]' if axis.startswith('f') else 'Absolute error [Nm]',root/'figures'/'wrench'/f'{protocol}_{window}_{axis}_boxplot.png')
 for protocol in ('teacher_forced','chunked_replay'):
  for window in ('overall','impact_pm2s'):
   for metric,unit in (('joint_angle_mae_rad','rad'),('ee_position_mm','mm'),('ee_orientation_deg','deg')):
    names=('seen_dark','unseen_normal','unseen_dark')
    boxplot({n:distributions[(protocol,window,metric,n)] for n in names},f'{protocol} {window} {metric}',unit,root/'figures'/f'{protocol}_{window}_{metric}.png')
    subs=[f'{c}_{p}' for c,letters in zip(names,('abcd','efgh','efgh')) for p in letters]
    boxplot({n:distributions[(protocol,window,metric,n)] for n in subs},f'{protocol} {window} subsettings',unit,root/'figures'/f'{protocol}_{window}_{metric}_12_subsettings.png')
 report={'episodes':episode_count,'protocols':['teacher_forced','chunked_replay'],'references':vars(refs),
  'execution_steps':execution,'noise_seeds':seeds,'checkpoint':str(model_path(ev['checkpoints'][0])),
  'force_dreaming':bool(model.config.force_dreaming),
  'warning':'Offline recorded observations, not closed-loop dynamics; wrench t+1 is scored only on fresh plans'}
 output.write_text(json.dumps(report,indent=2)+'\n');return report
