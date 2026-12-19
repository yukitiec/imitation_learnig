"""Force-dreaming Diffusion training with rolling primary-loss checkpoint selection.

Custom PyTorch loop: unlike lerobot-train, this trainer creates its own output.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import shutil
from collections import deque
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from .common import load_yaml,write_json
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingDiffusion
from .image_features import validate_dataset_images,assert_shared_diffusion_encoder

ALLOWED_FORCE_WEIGHTS=(0.0005,0.001,0.002,0.003,0.004,0.005,0.006,0.007,0.008,0.009,0.01,0.05,0.1)
WEIGHTS=('model.safetensors','pytorch_model.bin','model.pt','model.pth')


def require_mapping(document:dict[str,Any],key:str)->dict[str,Any]:
    value=document.get(key)
    if not isinstance(value,dict): raise ValueError(f'{key} must be a mapping')
    return value


def positive_int(mapping:dict[str,Any],key:str,section:str)->int:
    value=mapping.get(key,0)
    if isinstance(value,bool): raise ValueError(f'{section}.{key} must be positive')
    try: parsed=int(value)
    except (ValueError,TypeError) as exc: raise ValueError(f'{section}.{key} must be positive') from exc
    if parsed<1: raise ValueError(f'{section}.{key} must be positive')
    return parsed


def positive_float(mapping:dict[str,Any],key:str,section:str)->float:
    value=float(mapping.get(key,0.0))
    if not math.isfinite(value) or value<=0: raise ValueError(f'{section}.{key} must be finite positive')
    return value


def episode_names(ranges:Any)->list[str]:
    if not isinstance(ranges,list) or not ranges: raise ValueError('episode_ranges must be nonempty')
    names=[];seen=set()
    for pair in ranges:
        if not isinstance(pair,list) or len(pair)!=2: raise ValueError(f'Invalid range {pair}')
        first,last=map(int,pair)
        if first<0 or last<first: raise ValueError(f'Invalid range {pair}')
        for index in range(first,last+1):
            if index in seen: raise ValueError(f'Duplicate episode {index}')
            seen.add(index);names.append(f'episode_{index:06d}')
    return names


def resolve_pretrained_model(path:str|Path)->Path:
    candidate=Path(path).expanduser().resolve()
    for folder in (candidate,candidate/'pretrained_model'):
        if folder.is_dir() and any((folder/n).is_file() for n in WEIGHTS): return folder
    raise FileNotFoundError(f'No pretrained diffusion policy at {candidate}')


def load_force_statistics(dataset_root:Path)->tuple[Tensor,Tensor]:
    path=dataset_root/'meta'/'stats.json'
    stats=json.loads(path.read_text(encoding='utf-8'))
    mean=torch.as_tensor(stats['observation.state']['mean'],dtype=torch.float32).reshape(-1)
    std=torch.as_tensor(stats['observation.state']['std'],dtype=torch.float32).reshape(-1)
    if mean.numel()!=12 or std.numel()!=12 or not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError('Invalid 12D force state statistics')
    return mean[-6:],std[-6:].clamp_min(1e-6)


def seed_everything(seed:int)->None:
    if seed<0: raise ValueError('seed must be nonnegative')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def resolve_output(output_root:Any,lambda_force:float,seed:int)->Path:
    root=Path(output_root).expanduser().resolve()
    output=root/f'lambda_{lambda_force:g}'/f'seed_{seed}'
    if seed<0 or root not in output.parents or output.name!=f'seed_{seed}': raise ValueError('Unsafe output path')
    return output


def prepare_output(output:Path,overwrite:bool,dry_run:bool)->None:
    if output.is_symlink(): raise ValueError(f'Refusing symlinked output: {output}')
    if not output.exists():
        if not dry_run: output.mkdir(parents=True,exist_ok=False)
        return
    if dry_run: print(f'Dry run: preserving {output}');return
    if not overwrite: raise FileExistsError(f'{output} exists; pass --overwrite')
    if not output.is_dir(): raise ValueError('Output is not a directory')
    shutil.rmtree(output);output.mkdir(parents=True,exist_ok=False)


def move_batch(batch:dict[str,Any],device:torch.device)->dict[str,Any]:
    return {key:value.to(device,non_blocking=True) if torch.is_tensor(value) else value
            for key,value in batch.items()}


def nonfinite_gradient_names(model:torch.nn.Module)->list[str]:
    return [name for name,param in model.named_parameters()
            if param.grad is not None and not torch.isfinite(param.grad).all()]


def update_checkpoint_link(output:Path,name:str,step:int)->None:
    """Atomically switch best/last to a complete numbered checkpoint."""
    base=output/'checkpoints';checkpoint=base/f'{step:06d}'
    if not (checkpoint/'pretrained_model').is_dir() or not (checkpoint/'force_dream_head.pt').is_file():
        raise FileNotFoundError(f'Incomplete checkpoint: {checkpoint}')
    link=base/name;pending=base/f'{name}_pending'
    if link.exists() and not link.is_symlink(): raise FileExistsError(f'Refusing to replace {link}')
    if pending.is_symlink(): pending.unlink()
    elif pending.exists(): raise FileExistsError(f'Unexpected pending path: {pending}')
    pending.symlink_to(checkpoint.name,target_is_directory=True)
    os.replace(pending,link)


def save_checkpoint(*,output:Path,step:int,model:ForceDreamingDiffusion,
                    optimizer:torch.optim.Optimizer,preprocessor:Any,
                    postprocessor:Any,metadata:dict[str,Any])->Path:
    checkpoint=output/'checkpoints'/f'{step:06d}'
    checkpoint.mkdir(parents=True,exist_ok=False)
    pretrained=checkpoint/'pretrained_model'
    model.policy.save_pretrained(pretrained)
    preprocessor.save_pretrained(pretrained);postprocessor.save_pretrained(pretrained)
    for name in ('policy_preprocessor.json','policy_postprocessor.json'):
        if not (pretrained/name).is_file(): raise RuntimeError(f'Missing processor artifact: {name}')
    torch.save(model.force_head.state_dict(),checkpoint/'force_dream_head.pt')
    torch.save(optimizer.state_dict(),checkpoint/'optimizer.pt')
    write_json(checkpoint/'manifest.json',{'step':step,**metadata})
    update_checkpoint_link(output,'last',step)
    return checkpoint


def _resolve_episode_names(dataset_cfg:dict,dataset_root:Path)->list[str]:
    """Use augmented Touch split manifest when configured, else legacy ranges."""
    if dataset_cfg.get('split_config'):
        from touch_pkg.split_resolver import resolve,verify_lerobot_order
        names=resolve({'dataset':dataset_cfg},split='train',require_prepared=True)
        return verify_lerobot_order(names,dataset_root)
    return episode_names(dataset_cfg['episode_ranges'])


def train(config_path:str,seed:int,lambda_force_override:float|None,max_steps:int|None,
          overwrite:bool,dry_run:bool)->None:
    config=load_yaml(config_path)
    dataset_cfg=require_mapping(config,'dataset');model_cfg=require_mapping(config,'model')
    training=require_mapping(config,'training')
    if seed<0: raise ValueError('seed must be nonnegative')
    weight=float(model_cfg['lambda_force'] if lambda_force_override is None else lambda_force_override)
    if weight not in ALLOWED_FORCE_WEIGHTS: raise ValueError(f'lambda_force must be one of {ALLOWED_FORCE_WEIGHTS}')
    steps=int(max_steps) if max_steps is not None else positive_int(training,'steps','training')
    if steps<1: raise ValueError('steps must be positive')
    horizon=positive_int(model_cfg,'horizon','model')
    root=Path(dataset_cfg['root']).expanduser().resolve()
    prepared=Path(dataset_cfg['prepared_root']).expanduser().resolve()
    initial=resolve_pretrained_model(model_cfg['initial_policy'])
    if not (root/'meta'/'info.json').is_file(): raise FileNotFoundError(root/'meta'/'info.json')
    processing=dataset_cfg.get('image_processing',{})
    mode=processing.get('method','none') if processing.get('enabled',False) else 'none'
    image_info=validate_dataset_images(root,expected_mode=mode)
    device=torch.device(str(training.get('device','cuda')))
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    output=resolve_output(training['output_root'],weight,seed)
    resolved={'config':str(Path(config_path).expanduser().resolve()),'dataset_root':str(root),
              'prepared_root':str(prepared),'initial_policy':str(initial),'lambda_force':weight,
              'horizon':horizon,'steps':steps,'seed':seed,'output':str(output),'device':str(device)}
    print(json.dumps(resolved,indent=2),flush=True)
    if dry_run:
        prepare_output(output,overwrite,True)
        return
    # Validate inputs before removing any previous run.
    names=_resolve_episode_names(dataset_cfg,root)
    batch_size=positive_int(training,'batch_size','training')
    workers=int(training.get('num_workers',4))
    if workers<0: raise ValueError('num_workers must be nonnegative')
    best_window=positive_int({'window':training.get('best_window_steps',100)},'window','training')
    log_every=positive_int(training,'log_every_steps','training')
    checkpoint_every=positive_int(training,'checkpoint_every_steps','training')
    max_grad=positive_float(training,'max_grad_norm','training')
    lr=positive_float(training,'learning_rate','training')
    weight_decay=float(training.get('weight_decay',1e-4))
    if not math.isfinite(weight_decay) or weight_decay<0: raise ValueError('Invalid weight decay')
    prepare_output(output,overwrite,False)
    seed_everything(seed)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy=DiffusionPolicy.from_pretrained(initial).to(device).train()
    assert_shared_diffusion_encoder(policy)
    if set(policy.config.image_features)!=set(image_info['image_features']):
        raise ValueError('Image keys mismatch')
    if int(policy.config.horizon)!=horizon: raise ValueError('Checkpoint horizon mismatch')
    preprocessor,postprocessor=make_pre_post_processors(policy.config,initial)
    fps=float(dataset_cfg['fps'])
    delta={'action':[i/fps for i in policy.config.action_delta_indices],
           'observation.state':[i/fps for i in policy.config.observation_delta_indices]}
    delta.update({key:[i/fps for i in policy.config.observation_delta_indices]
                  for key in policy.config.image_features})
    base=LeRobotDataset(str(dataset_cfg['repo_id']),root=root,delta_timestamps=delta)
    dataset=ForceDreamingDataset(base,prepared,horizon,names)
    if len(dataset)<batch_size: raise ValueError('Dataset smaller than batch size')
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=True,drop_last=True,
        num_workers=workers,pin_memory=device.type=='cuda',persistent_workers=workers>0)
    ft_mean,ft_std=load_force_statistics(root)
    ft_mean=ft_mean.to(device);ft_std=ft_std.to(device)
    model=ForceDreamingDiffusion(policy,horizon).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    run=None
    if bool(training.get('wandb',False)):
        import wandb
        run=wandb.init(project=str(training.get('wandb_project','ur5e-force-dreaming-diffusion')),
            name=f'lambda_{weight:g}_seed_{seed}',dir=str(output),config={**resolved,'wandb':True})
    window=deque(maxlen=best_window)
    best_score=float('inf');iterator=iter(loader)
    try:
        for step in range(1,steps+1):
            try: raw=next(iterator)
            except StopIteration: iterator=iter(loader);raw=next(iterator)
            future_ft=raw.pop('future_ft').to(device,non_blocking=True).float()
            future_pad=raw.pop('future_ft_is_pad').to(device,non_blocking=True).bool()
            batch=move_batch(preprocessor(raw),device)
            future_ft=(future_ft-ft_mean)/ft_std
            if not torch.isfinite(future_ft).all(): raise FloatingPointError('Nonfinite future wrench')
            optimizer.zero_grad(set_to_none=True)
            loss,parts,_=model(batch,future_ft,future_pad,weight)
            if not all(bool(torch.isfinite(x).all()) for x in (loss,parts['diffusion'],parts['force'])):
                raise FloatingPointError(f'Nonfinite loss at {step}')
            loss.backward()
            bad=nonfinite_gradient_names(model)
            if bad: raise FloatingPointError(f'Nonfinite gradients: {bad[:20]}')
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),max_grad)
            if not torch.isfinite(grad): raise FloatingPointError('Nonfinite gradient norm')
            optimizer.step()
            primary=float(parts['diffusion'].detach().item())
            window.append(primary)
            if step==1 or step%log_every==0 or step==steps:
                print(f"step={step} total={loss.item():.6f} diffusion={primary:.6f} force={parts['force'].item():.6f} R_F={parts['R_F'].item():.6f}",flush=True)
                if run is not None:
                    run.log({'loss/total':float(loss.detach().item()),'loss/diffusion':primary,
                        'loss/force':float(parts['force'].item()),'train/grad_norm':float(grad),
                        'train/lambda_force':weight},step=step)
            if step%checkpoint_every==0 or step==steps:
                save_checkpoint(output=output,step=step,model=model,optimizer=optimizer,
                    preprocessor=preprocessor,postprocessor=postprocessor,metadata=resolved)
                score=float(np.mean(window))
                if math.isfinite(score) and score<best_score:
                    update_checkpoint_link(output,'best',step)
                    write_json(output/'checkpoints'/'best_metric.json',{
                        'metric':'rolling_train_diffusion_loss','score':score,'step':step,
                        'window_steps':best_window,'selection_source':'training'})
                    best_score=score
                    if run is not None:
                        run.summary['best_step']=step;run.summary['best_diffusion_loss']=score
    finally:
        if run is not None: run.finish()


def main(argv:list[str]|None=None)->None:
    parser=argparse.ArgumentParser(prog='diffusion_runner dream-train')
    parser.add_argument('--config',required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--lambda-force',type=float,choices=ALLOWED_FORCE_WEIGHTS)
    parser.add_argument('--max-steps',type=int)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args(argv)
    train(args.config,args.seed,args.lambda_force,args.max_steps,args.overwrite,args.dry_run)

if __name__=='__main__': main()
