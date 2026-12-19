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
