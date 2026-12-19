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


def _training_force_stats(checkpoint, evaluation_config):
    """Never use validation-set statistics to denormalize the trained head.

    New checkpoints carry their exact training statistics. Older checkpoints
    require an explicitly configured training_stats_root, not a guessed path.
    """
    record = checkpoint / 'force_normalization.json'
    if record.is_file():
        data = json.loads(record.read_text(encoding='utf-8'))
        mean = np.asarray(data['mean'], dtype=np.float32).reshape(-1)
        std = np.asarray(data['std'], dtype=np.float32).reshape(-1)
        source = data.get('source', str(record))
    else:
        source_root = evaluation_config.get('training_stats_root')
        if not source_root:
            raise FileNotFoundError(
                f'{record} missing. For legacy checkpoints explicitly set '
                'evaluation.training_stats_root to the ORIGINAL training LeRobot dataset.'
            )
        source = str(Path(source_root).expanduser().resolve() / 'meta' / 'stats.json')
        training = _stats(Path(source_root).expanduser().resolve())
        mean, std = (v[-6:] for v in training['observation.state'])
    if mean.shape != (6,) or std.shape != (6,) or not np.isfinite(mean).all() \
            or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Invalid training wrench normalization')
    return mean, std, source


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
    from lerobot.policies.factory import make_pre_post_processors
    policy = ACTPolicy.from_pretrained(ckpt/'pretrained_model').to(device).eval()
    preprocessor, _ = make_pre_post_processors(policy.config, ckpt/'pretrained_model')
    model = ForceDreamingACT(policy).to(device).eval()
    state_dict = torch.load(ckpt/'force_dream_head.pt',map_location='cpu',weights_only=True)
    model.force_head.load_state_dict(state_dict,strict=True)
    ft_mean, ft_std, stats_source = _training_force_stats(ckpt, cfg)
    fps = float(ds.get('fps',60))
    horizon = int(policy.config.chunk_size)
    if horizon<1: raise ValueError('Invalid ACT chunk_size')
    delta = {'action':[i/fps for i in range(horizon)]}
    base = LeRobotDataset(ds['repo_id'],root=root,delta_timestamps=delta)
    by_episode=defaultdict(list)
    for i in range(len(base)):
        sample=base[i]
        by_episode[int(torch.as_tensor(sample['episode_index']).item())].append(sample)
    if len(by_episode)!=24: raise ValueError('Expected 24 episodes')
    hits=hit_events(Path(cfg['hit_csv']))
    positions=load_positions(Path(cfg['positions_csv']))
    out=Path(cfg['output_directory'])/'wrench_teacher_conditioned'
    if out.exists() and any(out.iterdir()) and not cfg.get('overwrite',False):
        raise FileExistsError(f'{out} exists; set evaluation.overwrite=true')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; reports=[]
    try:
        for raw_id,internal_id in zip(range(101,125),sorted(by_episode),strict=True):
            samples=by_episode[internal_id]
            raw=Path(ds['raw_root'])/f'episode_{raw_id:06d}'/'data.csv'
            with raw.open(newline='',encoding='utf-8') as f: records=list(csv.DictReader(f))
            if len(records)!=len(samples):
                raise ValueError(f'Raw/converted frame mismatch: {raw_id}')
            times=np.asarray([float(r['time']) for r in records]); hit_time,hit_frame=hits[raw_id]
            frames=[int(r['frame_index']) for r in records]
            if hit_frame not in frames or abs(times[frames.index(hit_frame)]-hit_time)>.1:
                raise ValueError(f'Hit alignment mismatch: {raw_id}')
            predictions=[]; targets=[]
            for index,sample in enumerate(samples):
                # The training VAE uses the recorded future action chunk.
                action=sample['action'].to(device).float()
                if action.shape != (horizon,6):
                    raise ValueError(f'Expected action [{horizon},6], got {tuple(action.shape)}')
                state=sample['observation.state'].to(device).float()
                if state.shape != (12,):
                    raise ValueError(f'Expected 12D state, got {tuple(state.shape)}')
                # Use the saved Step8 preprocessor, not a second hand-written
                # normalization. This is a teacher-conditioned diagnostic.
                data = {key: value.unsqueeze(0) for key, value in sample.items()
                        if key.startswith('observation.') and torch.is_tensor(value)}
                data['action'] = action.unsqueeze(0)
				#normzalize input data.
                data = preprocessor(data)
                data = {key: value.to(device) if torch.is_tensor(value) else value
                        for key, value in data.items()}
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
                physical=predicted.cpu().numpy()*ft_std+ft_mean
                measured=state[-6:].cpu().numpy()
                predictions.append(physical);targets.append(measured)
                rows.append({'episode':raw_id,'condition':condition(raw_id),
                    'position':positions[raw_id],'frame':index,'time_s':float(times[index]),
                    **{f'pred_{j}':float(physical[j]) for j in range(6)},
                    **{f'target_{j}':float(measured[j]) for j in range(6)}})
            result=evaluate_wrench(times,np.asarray(predictions),np.asarray(targets),hit_time)
            reports.append({'episode':raw_id,'condition':condition(raw_id),
                            'position':positions[raw_id],**result})
            print(f'[wrench teacher-conditioned] episode={raw_id}',flush=True)
    finally:
        model.close()
    _write_csv(out/'frame_predictions.csv',rows)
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
        'head':'force_dream_head.pt',
        'force_normalization':'training observation.state[-6:] mean/std',
        'force_normalization_source':stats_source,
        'temporal_alignment':'decoder token 0 compared with converted state wrench at same frame',
        'checkpoint':str(ckpt),'episodes':24,'impact_window_s':0.5},indent=2)+'\n')
    return out
