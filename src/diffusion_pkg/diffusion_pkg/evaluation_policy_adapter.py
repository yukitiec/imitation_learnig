"""ROS-free diffusion policy inference, with explicit queue semantics."""
from __future__ import annotations
from pathlib import Path
import torch
import numpy as np

WEIGHTS=('model.safetensors','pytorch_model.bin','model.pt','model.pth')

def resolve_pretrained_model(path):
    path=Path(path).expanduser().resolve()
    for candidate in (path,path/'pretrained_model'):
        if candidate.is_dir() and any((candidate/n).is_file() for n in WEIGHTS):
            return candidate
    raise FileNotFoundError(f'No policy weights under {path}')

class OfflineDiffusionPolicyAdapter:
    """Each call consumes one queued action; reset triggers a new plan.

    The preprocessor/postprocessor are applied once per action. Never apply
    normalization to already normalized observations or outputs.
    """
    def __init__(self,checkpoints,device='cuda'):
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors
        self.device=torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        self.items=[]
        for path in checkpoints:
            path=resolve_pretrained_model(path)
            policy=DiffusionPolicy.from_pretrained(path).to(self.device).eval()
            pre,post=make_pre_post_processors(policy.config,path)
            self.items.append((policy,pre,post,path))
        if len(self.items)!=1:
            raise ValueError('Evaluate one checkpoint at a time to preserve queue semantics')
        self.policy=self.items[0][0]
        self.n_obs_steps=int(self.policy.config.n_obs_steps)
        self.n_action_steps=int(self.policy.config.n_action_steps)
        self.image_features=tuple(self.policy.config.image_features)
        self.expected_state_dim=int(self.policy.config.input_features['observation.state'].shape[0])
        if int(self.policy.config.output_features['action'].shape[0])!=6:
            raise ValueError('Expected six joint velocity outputs')

    def reset(self):
        self.policy.reset()

    @torch.inference_mode()
    def predict_one(self,observation):
        policy,pre,post,_=self.items[0]
        data={k:v.clone() for k,v in observation.items() if k.startswith('observation.') and torch.is_tensor(v)}
        if 'observation.state' not in data:
            raise ValueError('Missing state observation')
        data=pre(data)
        data={k:v.to(self.device) if torch.is_tensor(v) else v for k,v in data.items()}
        action=post(policy.select_action(data))
        value=torch.as_tensor(action).detach().cpu().numpy().reshape(-1).astype(float)
        if value.shape!=(6,) or not np.isfinite(value).all():
            raise ValueError(f'Invalid policy action: {value.shape}')
        return value
