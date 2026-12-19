"""LeRobot Diffusion launcher with non-destructive checkpoint recovery.

LeRobot owns output directory creation. Console losses are training-only
proxies and must never turn a successful training run into a failed run.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from .common import load_yaml, write_json
from .image_features import validate_dataset_images

DEFAULT_DOWN_DIMS = (512, 1024, 2048)
WEIGHT_FILES = ('model.safetensors','pytorch_model.bin','model.pt','model.pth')
STEP_PATTERN = re.compile(r'\b(?:step|steps|update|updates)\s*[:=]\s*(\d+(?:\.\d+)?)([KM]?)\b', re.I)
LOSS_PATTERN = re.compile(r'\b(?:train[/_]loss|loss)\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)',re.I)

@dataclass(frozen=True)
class ResolvedTraining:
    dataset_repo_id: str
    dataset_root: Path
    output_dir: Path
    seed: int
    steps: int
    horizon: int
    n_obs_steps: int
    n_action_steps: int
    num_inference_steps: int
    noise_scheduler_type: str
    down_dims: tuple[int,...]
    image_mode: str
    image_features: tuple[str,...]


def cli_flag(name: str, value: Any) -> str:
    return f'--{name}={str(value).lower() if isinstance(value,bool) else value}'


def require_mapping(document: dict[str,Any], key: str) -> dict[str,Any]:
    value=document.get(key)
    if not isinstance(value,dict): raise ValueError(f'{key} must be a mapping')
    return value


def positive_int(mapping: dict[str,Any], key: str, section: str) -> int:
    value=mapping.get(key)
    if isinstance(value,bool): raise ValueError(f'{section}.{key} must be positive integer')
    try: parsed=int(value)
    except (ValueError,TypeError) as exc: raise ValueError(f'{section}.{key} must be positive integer') from exc
    if parsed<1: raise ValueError(f'{section}.{key} must be positive')
    return parsed


def parse_down_dims(policy: dict[str,Any]) -> tuple[int,...]:
    raw=policy.get('down_dims',DEFAULT_DOWN_DIMS)
    if not isinstance(raw,(list,tuple)) or not raw: raise ValueError('down_dims must be nonempty')
    dims=tuple(int(x) for x in raw)
    if any(x<1 for x in dims): raise ValueError('down_dims must be positive')
    return dims


def downsampling_factor(down_dims: tuple[int,...]) -> int:
    return 2**len(down_dims)


def validate_policy_shape(*,horizon:int,n_obs_steps:int,n_action_steps:int,down_dims:tuple[int,...])->None:
    if horizon%downsampling_factor(down_dims): raise ValueError('horizon must be divisible by downsampling factor')
    if n_obs_steps>horizon or n_action_steps>horizon-n_obs_steps+1:
        raise ValueError('Invalid observation/action window')


def resolve(config_path:str,seed:int,max_steps:int|None)->tuple[dict[str,Any],ResolvedTraining]:
    config=load_yaml(config_path)
    dataset=require_mapping(config,'dataset');policy=require_mapping(config,'policy')
    training=require_mapping(config,'training');output=require_mapping(config,'output')
    root=Path(dataset['root']).expanduser().resolve()
    if not (root/'meta'/'info.json').is_file(): raise FileNotFoundError(root/'meta'/'info.json')
    processing=dataset.get('image_processing',{})
    if not isinstance(processing,dict): raise ValueError('image_processing must be a mapping')
    mode=str(processing.get('method','none')).lower() if processing.get('enabled',False) else 'none'
    if mode not in ('none','dis'): raise ValueError('Only none/dis image modes supported')
    if policy.get('shared_image_encoder',True) is not True: raise ValueError('Shared encoder required')
    info=validate_dataset_images(root,expected_mode=mode,shared_encoder=True)
    horizon=positive_int(policy,'horizon','policy');n_obs=positive_int(policy,'n_obs_steps','policy')
    n_action=positive_int(policy,'n_action_steps','policy');dims=parse_down_dims(policy)
    validate_policy_shape(horizon=horizon,n_obs_steps=n_obs,n_action_steps=n_action,down_dims=dims)
    scheduler=str(policy.get('noise_scheduler_type','DDIM')).upper()
    if scheduler not in ('DDIM','DDPM'): raise ValueError('Scheduler must be DDIM/DDPM')
    steps=positive_int({'steps':max_steps if max_steps is not None else training.get('steps')},'steps','training')
    if seed<0: raise ValueError('seed must be nonnegative')
    return config,ResolvedTraining(str(dataset['repo_id']),root,Path(output['directory']).expanduser().resolve()/f'seed_{seed}',seed,steps,horizon,n_obs,n_action,positive_int(policy,'num_inference_steps','policy'),scheduler,dims,mode,tuple(info['image_features']))


def build_command(config:dict[str,Any],r:ResolvedTraining)->list[str]:
    t=config['training'];o=config['output']
    settings={'dataset.repo_id':r.dataset_repo_id,'dataset.root':r.dataset_root,
      'policy.type':'diffusion','policy.device':t.get('device','cuda'),'policy.push_to_hub':False,
      'policy.horizon':r.horizon,'policy.n_obs_steps':r.n_obs_steps,
      'policy.n_action_steps':r.n_action_steps,'policy.num_inference_steps':r.num_inference_steps,
      'policy.noise_scheduler_type':r.noise_scheduler_type,'batch_size':positive_int(t,'batch_size','training'),
      'steps':r.steps,'log_freq':positive_int(t,'log_every_steps','training'),
      'save_freq':positive_int(t,'checkpoint_every_steps','training'),'output_dir':r.output_dir,
      'job_name':f"{o.get('job_name','ur5e_diffusion')}_seed_{r.seed}",
      'seed':r.seed,'wandb.enable':t.get('wandb',False)}
    command=['lerobot-train']+[cli_flag(k,v) for k,v in settings.items()]
    if r.down_dims!=DEFAULT_DOWN_DIMS:
        command.append(cli_flag('policy.down_dims','['+','.join(map(str,r.down_dims))+']'))
    return command


def prepare_output(path:Path,*,overwrite:bool,dry_run:bool)->None:
    if path.is_symlink(): raise ValueError(f'Refusing symlinked output: {path}')
    if not path.exists(): return
    if dry_run: print(f'Dry run: preserving {path}');return
    if not overwrite: raise FileExistsError(f'{path} exists; pass --overwrite')
    if not re.fullmatch(r'seed_\d+',path.name): raise ValueError('Unsafe output path')
    if not path.is_dir(): raise ValueError('Output must be a directory')
    shutil.rmtree(path)


def run_and_capture_training(command:list[str],output_dir:Path)->Path:
    """Log beside output until LeRobot creates it. Preserve log on failure."""
    output_dir.parent.mkdir(parents=True,exist_ok=True)
    temporary=output_dir.parent/f'{output_dir.name}_lerobot_training.log'
    with temporary.open('w',encoding='utf-8') as log:
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line)
            code=process.wait()
    if code: raise RuntimeError(f'lerobot-train exited {code}; log: {temporary}')
    if not output_dir.is_dir(): raise RuntimeError(f'LeRobot did not create {output_dir}')
    final=output_dir/'lerobot_training.log'
    shutil.move(str(temporary),str(final))
    return final


def parse_training_losses(log_path:Path)->dict[int,float]:
    """Parse LeRobot `step:75K ... loss:0.207` and ordinary integer steps."""
    if not log_path.is_file(): return {}
    losses={}
    for line in log_path.read_text(encoding='utf-8',errors='replace').splitlines():
        if any(term in line.lower() for term in ('eval/loss','validation_loss','val/loss')): continue
        step=STEP_PATTERN.search(line);loss=LOSS_PATTERN.search(line)
        if not (step and loss): continue
        scale={'':1,'K':1000,'M':1000000}[step.group(2).upper()]
        scaled=float(step.group(1))*scale
        value=float(loss.group(1))
        if math.isfinite(scaled) and scaled.is_integer() and math.isfinite(value):
            losses[int(scaled)]=value
    return losses


def find_saved_checkpoints(output_dir:Path)->list[tuple[int,Path]]:
    """Only discover numbered checkpoints under checkpoints/, never `best`/`last`."""
    base=output_dir/'checkpoints'
    if not base.is_dir(): return []
    found=[]
    for folder in base.iterdir():
        match=re.fullmatch(r'(?:checkpoint[_-]|step[_-])?(\d+)',folder.name,re.I)
        if not match or folder.is_symlink() or not folder.is_dir(): continue
        pretrained=folder/'pretrained_model'
        if pretrained.is_dir() and any((pretrained/n).is_file() for n in WEIGHT_FILES):
            found.append((int(match.group(1)),pretrained))
    return sorted(found,key=lambda item:item[0])


def select_best_checkpoint(config:dict[str,Any],output_dir:Path)->dict[str,Any]|None:
    """Never fail completed training solely because a best score is unavailable."""
    settings=config['training'].get('best_checkpoint',{})
    if not isinstance(settings,dict): raise ValueError('best_checkpoint must be a mapping')
    if not settings.get('enabled',False): return None
    if settings.get('metric')!='train_loss' or settings.get('selection_mode')!='min':
        raise ValueError('Best selection supports train_loss/min')
    losses=parse_training_losses(output_dir/'lerobot_training.log')
    saved=find_saved_checkpoints(output_dir)
    interval=positive_int(config['training'],'log_every_steps','training')
    candidates=[]
    for step,path in saved:
        eligible=[s for s in losses if 0<=step-s<=interval]
        if eligible:
            matched=max(eligible)
            candidates.append({'checkpoint_step':step,'loss_step':matched,'score':losses[matched],'path':str(path)})
    report={'metric':'train_loss','selection_mode':'min','logged_loss_count':len(losses),
            'saved_checkpoint_count':len(saved),'candidates':candidates,
            'warning':'Training-log proxy, not validation-best.'}
    if not candidates:
        report.update(status='unavailable',reason='No step-aligned saved checkpoint/loss pairs; weights preserved')
        write_json(output_dir/'best_checkpoint.json',report)
        print('[Best Diffusion] unavailable; checkpoints preserved',flush=True)
        return report
    winner=min(candidates,key=lambda item:item['score'])
    best=output_dir/'checkpoints'/'best'
    if best.exists() and not best.is_symlink(): raise FileExistsError(f'Refusing to replace {best}')
    pending=best.with_name('best_pending')
    if pending.is_symlink(): pending.unlink()
    elif pending.exists(): raise FileExistsError(f'Unexpected pending link: {pending}')
    pending.symlink_to(os.path.relpath(winner['path'],best.parent),target_is_directory=True)
    os.replace(pending,best)
    report.update(status='selected',winner=winner)
    write_json(output_dir/'best_checkpoint.json',report)
    print(f"[Best Diffusion] step={winner['checkpoint_step']} loss={winner['score']:.6f}",flush=True)
    return report


def train(config_path:str,seed:int,dry_run:bool,overwrite:bool,max_steps:int|None,
          select_best_only:bool=False)->None:
    config,r=resolve(config_path,seed,max_steps)
    settings=config['training'].get('best_checkpoint',{})
    if not isinstance(settings,dict): raise ValueError('best_checkpoint must be a mapping')
    if settings.get('enabled',False) and (settings.get('metric')!='train_loss' or settings.get('selection_mode')!='min'):
        raise ValueError('best_checkpoint requires train_loss/min')
    if select_best_only:
        if not r.output_dir.is_dir(): raise FileNotFoundError(r.output_dir)
        report=select_best_checkpoint(config,r.output_dir)
        print('[Best Diffusion]',report.get('status') if report else 'disabled')
        return
    command=build_command(config,r)
    print(f'Diffusion preflight: image_mode={r.image_mode}, features={list(r.image_features)}, horizon_multiple={downsampling_factor(r.down_dims)}')
    print('Executing:',shlex.join(command),flush=True)
    if dry_run: return
    prepare_output(r.output_dir,overwrite=overwrite,dry_run=False)
    manifest={'config':str(Path(config_path).expanduser().resolve()),'dataset_root':str(r.dataset_root),
              'output_dir':str(r.output_dir),'seed':seed,'steps':r.steps,'image_mode':r.image_mode,
              'image_features':list(r.image_features),'command':command,'best_checkpoint':settings}
    r.output_dir.parent.mkdir(parents=True,exist_ok=True)
    pending=r.output_dir.parent/f'seed_{seed}_training_manifest.json'
    write_json(pending,manifest)
    run_and_capture_training(command,r.output_dir)
    # Finalize the manifest independently of best checkpoint selection.
    shutil.move(str(pending),str(r.output_dir/'training_manifest.json'))
    select_best_checkpoint(config,r.output_dir)


def main(argv:list[str]|None=None)->None:
    parser=argparse.ArgumentParser(prog='diffusion_runner train')
    parser.add_argument('--config',required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--max-steps',type=int)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--select-best-only',action='store_true',help='Recover checkpoint selection without retraining')
    args=parser.parse_args(argv)
    if args.select_best_only and (args.overwrite or args.dry_run or args.max_steps is not None):
        parser.error('--select-best-only cannot be combined with --overwrite, --dry-run or --max-steps')
    train(args.config,args.seed,args.dry_run,args.overwrite,args.max_steps,args.select_best_only)

if __name__=='__main__': main()
