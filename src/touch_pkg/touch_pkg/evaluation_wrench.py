"""Teacher-conditioned force-head diagnostic for ForceDreamingACT.

IMPORTANT: ACT's training forward pass conditions its VAE on recorded actions.
These are NOT deployable forecasts and are not comparable to action-only replay.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from .evaluation_wrench_metrics import evaluate_wrench, summarize


def _stats(root):
    data = json.loads((root/'meta'/'stats.json').read_text(encoding='utf-8'))
    out = {}
    for feature, size in [('observation.state',12),('action',6)]:
        mean = np.asarray(data[feature]['mean'], dtype=np.float32).reshape(-1)
        std = np.asarray(data[feature]['std'], dtype=np.float32).reshape(-1)
        if len(mean)!=size or len(std)!=size or not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError(f'Invalid {feature} statistics')
        out[feature] = (mean, np.maximum(std,1e-6))
    return out


def _checkpoint(path):
    p = Path(path).expanduser().resolve()
    if p.name == 'pretrained_model':
        p = p.parent
    if not (p/'force_dream_head.pt').is_file() or not (p/'pretrained_model').is_dir():
        raise FileNotFoundError(f'Incomplete force-dreaming checkpoint: {p}')
    return p


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def _enable_teacher_conditioned_vae(policy: nn.Module) -> None:
    """Enable ACT's VAE training branch, without dropout or BN updates.

    The upstream ACT loss forward requires VAE statistics; eval() bypasses
    those statistics and can produce None in the KL expression. No gradients
    are enabled here; this diagnostic uses torch.inference_mode().
    """
    policy.train()
    for module in policy.modules():
        if isinstance(module, (nn.modules.batchnorm._BatchNorm,
                               nn.modules.dropout._DropoutNd,
                               nn.AlphaDropout, nn.FeatureAlphaDropout)):
            module.eval()
    if not policy.training:
        raise RuntimeError('ACT VAE training branch was not enabled')
    if getattr(policy.config, 'use_vae', True) is False:
        raise ValueError('Teacher-conditioned wrench diagnostic requires ACT VAE')


def run_wrench_diagnostic(evaluation: dict, dataset: dict) -> Path:
    """Compute time-aligned one-step force forecasts under teacher conditioning.

    The dataset must expose action windows matching the ACT training horizon.
    Ground truth wrench is taken from converted observation.state[-6:] at the
    corresponding frame, which preserves training preprocessing and units.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from .force_dreaming_model import ForceDreamingACT
    from act_pkg.evaluation_metrics import hit_events, condition
    from act_pkg.evaluation_conditions import load_positions

    cfg = evaluation['evaluation']; ds = evaluation['dataset']
    root = Path(ds['root']).expanduser().resolve()
    checkpoint_list = cfg['checkpoints']
    if len(checkpoint_list)!=1:
        raise ValueError('One force-dreaming checkpoint per evaluation')
    ckpt = _checkpoint(checkpoint_list[0])
    device = torch.device(cfg.get('device','cuda'))
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(max(1,int(cfg.get('torch_num_threads',2))))
    torch.manual_seed(int(cfg.get('wrench_seed',0)))
    if device.type=='cuda':
        torch.cuda.manual_seed_all(int(cfg.get('wrench_seed',0)))
    print('[touch wrench] loading ACT checkpoint',flush=True)
    policy = ACTPolicy.from_pretrained(ckpt/'pretrained_model').to(device).eval()
    model = ForceDreamingACT(policy).to(device).eval()
    state_dict = torch.load(ckpt/'force_dream_head.pt',map_location='cpu',weights_only=True)
    model.force_head.load_state_dict(state_dict,strict=True)
    _enable_teacher_conditioned_vae(policy)
    if model.force_head.training:
        raise RuntimeError('Force head must remain in eval mode')
    print('[touch wrench] teacher-conditioned ACT VAE enabled; gradients disabled',flush=True)
    stats = _stats(root)
    fps = float(ds.get('fps',60))
    horizon = int(policy.config.chunk_size)
    if horizon<1: raise ValueError('Invalid ACT chunk_size')
    delta = {'action':[i/fps for i in range(horizon)]}
    base = LeRobotDataset(ds['repo_id'],root=root,delta_timestamps=delta)
    # Index metadata only. Never retain decoded images/action windows.
    table = getattr(base, 'hf_dataset', None)
    if table is None or 'episode_index' not in table.column_names:
        raise RuntimeError('LeRobot episode metadata unavailable; refusing full-frame scan')
    by_episode=defaultdict(list)
    for i, episode_index in enumerate(table['episode_index']):
        by_episode[int(episode_index)].append(i)
    if len(by_episode)!=24: raise ValueError('Expected 24 episodes')
    hits=hit_events(Path(cfg['hit_csv']))
    positions=load_positions(Path(cfg['positions_csv']))
    out=Path(cfg['output_directory'])/'wrench_teacher_conditioned'
    if out.exists() and any(out.iterdir()) and not cfg.get('overwrite',False):
        raise FileExistsError(f'{out} exists; set evaluation.overwrite=true')
    out.mkdir(parents=True,exist_ok=True)
    reports=[]
    frame_path=out/'frame_predictions.csv'
    frame_stream=frame_path.open('w',newline='',encoding='utf-8')
    frame_writer=None
    try:
        for raw_id,internal_id in zip(range(101,125),sorted(by_episode),strict=True):
            indices=by_episode[internal_id]
            raw=Path(ds['raw_root'])/f'episode_{raw_id:06d}'/'data.csv'
            with raw.open(newline='',encoding='utf-8') as f: records=list(csv.DictReader(f))
            if len(records)!=len(indices):
                raise ValueError(f'Raw/converted frame mismatch: {raw_id}')
            times=np.asarray([float(r['time']) for r in records]); hit_time,hit_frame=hits[raw_id]
            frames=[int(r['frame_index']) for r in records]
            if hit_frame not in frames or abs(times[frames.index(hit_frame)]-hit_time)>.1:
                raise ValueError(f'Hit alignment mismatch: {raw_id}')
            predictions=[]; targets=[]
            for index,dataset_index in enumerate(indices):
                sample=base[dataset_index]
                # The training VAE uses the recorded future action chunk.
                action=sample['action'].to(device).float()
                if action.shape != (horizon,6):
                    raise ValueError(f'Expected action [{horizon},6], got {tuple(action.shape)}')
                state=sample['observation.state'].to(device).float()
                if state.shape != (12,):
                    raise ValueError(f'Expected 12D state, got {tuple(state.shape)}')
                data={key:value.unsqueeze(0).to(device) for key,value in sample.items()
                      if key.startswith('observation.') and torch.is_tensor(value)}
                mean,std=stats['observation.state']; am,astd=stats['action']
                data['observation.state']=(state-torch.as_tensor(mean,device=device))/torch.as_tensor(std,device=device)
                data['observation.state']=data['observation.state'].unsqueeze(0)
                data['action']=((action-torch.as_tensor(am,device=device))/torch.as_tensor(astd,device=device)).unsqueeze(0)
                pad=sample.get('action_is_pad',torch.zeros(horizon,dtype=torch.bool))
                data['action_is_pad']=torch.as_tensor(pad,device=device).bool().reshape(1,horizon)
                if bool(data['action_is_pad'][0,0]):
                    raise ValueError(f'Invalid first action at episode {raw_id}, frame {index}')
                model._decoder_tokens=None
                with torch.inference_mode():
                    policy(data)
                    tokens=model._decoder_tokens
                    if tokens is None or tokens.ndim!=3 or tokens.shape[1]<1:
                        raise RuntimeError('ACT decoder token hook did not fire')
                    predicted=model.force_head(tokens[:,0,:]).squeeze(0)
                if predicted.shape!=(6,): raise ValueError('Unexpected force-head output')
                # Normalized target is observation.state[-6:], matching training.
                ft_mean,ft_std=mean[-6:],std[-6:]
                physical=predicted.cpu().numpy()*ft_std+ft_mean
                measured=state[-6:].cpu().numpy()
                predictions.append(physical);targets.append(measured)
                row={'episode':raw_id,'condition':condition(raw_id),
                    'position':positions[raw_id],'frame':index,'time_s':float(times[index]),
                    **{f'pred_{j}':float(physical[j]) for j in range(6)},
                    **{f'target_{j}':float(measured[j]) for j in range(6)}}
                if frame_writer is None:
                    frame_writer=csv.DictWriter(frame_stream,fieldnames=list(row))
                    frame_writer.writeheader()
                frame_writer.writerow(row)
                model._decoder_tokens = None
                del sample, data, action, state, tokens, predicted
            result=evaluate_wrench(times,np.asarray(predictions),np.asarray(targets),hit_time)
            reports.append({'episode':raw_id,'condition':condition(raw_id),
                            'position':positions[raw_id],**result})
            print(f'[wrench teacher-conditioned] episode={raw_id}',flush=True)
    finally:
        model._decoder_tokens = None
        model.close()
        frame_stream.close()
    (out/'episode_metrics.json').write_text(json.dumps(reports,indent=2)+'\n',encoding='utf-8')
    aggregate=[]
    for group in ['holistic']+sorted({r['condition'] for r in reports})+sorted({r['condition']+'_'+r['position'] for r in reports}):
        chosen=[r for r in reports if group=='holistic' or r['condition']==group or r['condition']+'_'+r['position']==group]
        for window in ('overall','impact_pm0p5s'):
            for metric in ('force_norm_error_N','torque_norm_error_Nm'):
                # Episode-balanced mean of per-episode MAE/RMSE.
                values=np.asarray([r[window][metric]['mae'] for r in chosen])
                aggregate.append({'group':group,'window':window,'metric':metric,**summarize(values)})
    _write_csv(out/'episode_balanced_summary.csv',aggregate)
    (out/'manifest.json').write_text(json.dumps({
        'protocol':'teacher_conditioned_act_training_forward',
        'warning':'Ground-truth future action chunks are provided to ACT VAE; NOT an inference-time wrench forecast.',
        'head':'force_dream_head.pt','force_normalization':'observation.state[-6:] mean/std',
        'temporal_alignment':'decoder token 0 compared with converted state wrench at same frame',
        'checkpoint':str(ckpt),'episodes':24,'impact_window_s':0.5,
        'vae_forward_mode':'training branch with dropout/BatchNorm disabled and no gradients',
        'wrench_seed':int(cfg.get('wrench_seed',0))},indent=2)+'\n')
    return out
