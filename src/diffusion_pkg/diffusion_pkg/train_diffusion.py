from __future__ import annotations
import argparse, shlex, shutil, subprocess
from pathlib import Path
from .common import load_yaml, write_json

def flag(k,v): 
    return f"--{k}={'true' if v is True else 'false' if v is False else v}"

def train(path,seed,dry,overwrite,max_steps):
    c=load_yaml(path)
    d,p,t,o=(c[k] for k in ("dataset","policy","training","output"))

    root=Path(d["root"]).expanduser().resolve() 
    out=Path(o["directory"]).expanduser().resolve()/f"seed_{seed}"
    
    if not (root/"meta"/"info.json").is_file(): 
        raise FileNotFoundError(root/"meta"/"info.json")

    if out.exists() and not dry:
        if not overwrite: 
            raise FileExistsError(out)
        if out.is_symlink(): 
            raise ValueError(f"Refusing symlink: {out}")
        shutil.rmtree(out)

    steps=int(max_steps or t["steps"])
    cmd=["lerobot-train",flag("dataset.repo_id",d["repo_id"]),flag("dataset.root",root),flag("policy.type","diffusion"),flag("policy.device",t.get("device","cuda")),flag("policy.push_to_hub",False),flag("policy.horizon",p["horizon"]),flag("policy.n_obs_steps",p["n_obs_steps"]),flag("policy.n_action_steps",p["n_action_steps"]),flag("policy.num_inference_steps",p["num_inference_steps"]),flag("policy.noise_scheduler_type",p.get("noise_scheduler_type","DDIM")),flag("batch_size",t["batch_size"]),flag("steps",steps),flag("log_freq",t["log_every_steps"]),flag("save_freq",t["checkpoint_every_steps"]),flag("output_dir",out),flag("job_name",f"{o.get('job_name','ur5e_diffusion')}_seed_{seed}"),flag("seed",seed),flag("wandb.enable",t.get("wandb",False))]
    manifest={"config":str(Path(path).resolve()),"dataset":str(root),"output":str(out),"seed":seed,"steps":steps,"command":cmd}
    write_json(out.parent/f"seed_{seed}_training_manifest.json",manifest)
    print("Executing:",shlex.join([str(x) for x in cmd]),flush=True)
    if not dry: 
        subprocess.run(cmd,check=True)

def main(argv=None):
    p=argparse.ArgumentParser(prog="diffusion_runner train") 
    p.add_argument("--config",required=True) 
    p.add_argument("--seed",type=int,default=0) 
    p.add_argument("--max-steps",type=int) 
    p.add_argument("--dry-run",action="store_true") 
    p.add_argument("--overwrite",action="store_true") 
    a=p.parse_args(argv) 
    train(a.config,a.seed,a.dry_run,a.overwrite,a.max_steps)

if __name__=="__main__": 
    main()
