from __future__ import annotations
import argparse,json,random,shutil
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from .common import load_yaml,write_json
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingDiffusion

def names(ranges): 
    return [f"episode_{i:06d}" for a,b in ranges for i in range(int(a),int(b)+1)]

def main(argv=None):
 p=argparse.ArgumentParser(prog="diffusion_runner dream-train")
 p.add_argument("--config",required=True)
 p.add_argument("--seed",type=int,default=0)
 p.add_argument("--lambda-force",type=float,choices=(0.01,0.05,0.1))
 p.add_argument("--max-steps",type=int)
 p.add_argument("--overwrite",action="store_true")
 a=p.parse_args(argv)
 
 c=load_yaml(a.config)
 d,m,t=c["dataset"],c["model"],c["training"] 
 lam=float(a.lambda_force or m["lambda_force"])
 steps=int(a.max_steps or t["steps"])
 out=Path(t["output_root"])/f"lambda_{lam:g}"/f"seed_{a.seed}"
 
 if out.exists():
  if not a.overwrite: 
    raise FileExistsError(out)
  shutil.rmtree(out)
 
 out.mkdir(parents=True)
 random.seed(a.seed)
 np.random.seed(a.seed)
 torch.manual_seed(a.seed)
 device=torch.device(t.get("device","cuda"))

 from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
 from lerobot.policies.factory import make_pre_post_processors
 from lerobot.datasets.lerobot_dataset import LeRobotDataset

 policy=DiffusionPolicy.from_pretrained(m["initial_policy"]).to(device)
 policy.train()
 
 pre,post=make_pre_post_processors(policy.config,m["initial_policy"])
 delta={"action":[i/float(d["fps"]) for i in policy.config.action_delta_indices],"observation.state":[i/float(d["fps"]) for i in policy.config.observation_delta_indices]}
 # overwrite or add new key-value pairs
 delta|={k:[i/float(d["fps"]) for i in policy.config.observation_delta_indices] for k in policy.config.image_features}
 base=LeRobotDataset(d["repo_id"],root=Path(d["root"]),delta_timestamps=delta)
 ds=ForceDreamingDataset(base,d["prepared_root"],int(m["horizon"]),names(d["episode_ranges"]))
 dl=DataLoader(ds,batch_size=int(t["batch_size"]),shuffle=True,drop_last=True,num_workers=int(t.get("num_workers",4)),pin_memory=True)
 model=ForceDreamingDiffusion(policy,int(m["horizon"])).to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=float(t["learning_rate"]),weight_decay=float(t.get("weight_decay",1e-4)))
 it=iter(dl)
 for step in range(1,steps+1):
  try: 
    b=next(it)
  except StopIteration: 
    it=iter(dl); b=next(it)
  future=b.pop("future_ft").to(device)
  pad=b.pop("future_ft_is_pad").to(device)
  b=pre(b)
  b={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in b.items()}
  fm=b["observation.state"].new_tensor(json.loads((Path(d["root"])/"meta/stats.json").read_text())["observation.state"]["mean"][-6:])
  fs=b["observation.state"].new_tensor(json.loads((Path(d["root"])/"meta/stats.json").read_text())["observation.state"]["std"][-6:]).clamp_min(1e-6) 
  future=(future-fm)/fs
  opt.zero_grad(set_to_none=True) 
  loss,parts,_=model(b,future,pad,lam)
  
  if not torch.isfinite(loss): 
    raise FloatingPointError(f"nonfinite loss step {step}")
  
  loss.backward()
  torch.nn.utils.clip_grad_norm_(model.parameters(),float(t.get("max_grad_norm",10)))
  opt.step()
  
  if step==1 or step%int(t.get("log_every_steps",10))==0: 
    print(f"step={step} total={loss.item():.6f} diffusion={parts['diffusion'].item():.6f} force={parts['force'].item():.6f}")
  if step==steps or step%int(t.get("checkpoint_every_steps",5000))==0:
   ck=out/"checkpoints"/f"{step:06d}" 
   ck.mkdir(parents=True) 
   policy.save_pretrained(ck/"pretrained_model")
   pre.save_pretrained(ck/"preprocessor")
   post.save_pretrained(ck/"postprocessor")
   torch.save(model.force_head.state_dict(),ck/"force_dream_head.pt")
   write_json(ck/"manifest.json",{"step":step,"lambda_force":lam})

if __name__=="__main__": 
    main()
