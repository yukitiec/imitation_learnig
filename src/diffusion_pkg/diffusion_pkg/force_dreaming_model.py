from __future__ import annotations
import torch
from torch import nn, Tensor
import torch.nn.functional as F

class ForceDreamingDiffusion(nn.Module):
    """LeRobot DP plus a future-F/T head on shared global conditioning.

    This deliberately uses DiffusionModel._prepare_global_conditioning from the
    pinned LeRobot commit. The auxiliary loss updates state/image encoders; the
    training-only head is omitted from deployment.
    """
    def __init__(self, policy: nn.Module, horizon: int, force_dim: int=6):
        super().__init__(); self.policy=policy; self.horizon=horizon
        self.force_head=nn.Sequential(nn.LazyLinear(512),nn.Mish(),nn.Linear(512,horizon*force_dim))

    def forward(self,batch:dict[str,Tensor],future_ft:Tensor,future_pad:Tensor,lambda_force:float):
        
        diffusion_loss,_=self.policy(batch)
        work=dict(batch)
        
        if self.policy.config.image_features:
            for k in self.policy.config.image_features:
                if self.policy.config.n_obs_steps==1 and work[k].ndim==4: work[k]=work[k].unsqueeze(1)
            work["observation.images"]=torch.stack([work[k] for k in self.policy.config.image_features],dim=-4)
        
        cond=self.policy.diffusion._prepare_global_conditioning(work)
        pred=self.force_head(cond).reshape(cond.shape[0],self.horizon,6)
        h=min(self.horizon,future_ft.shape[1]); pred=pred[:,:h]; target=future_ft[:,:h]; valid=(~future_pad[:,:h]).unsqueeze(-1).expand_as(pred)
        raw=F.smooth_l1_loss(pred,target,reduction="none")
        force=(raw*valid).sum()/valid.sum().clamp_min(1)
        weighted_force = float(lambda_force) * force
        
        # Scalar objective ratio, not a gradient magnitude ratio.
        ratio = weighted_force.detach() / diffusion_loss.detach().abs().clamp_min(1e-8)
        
        return diffusion_loss + weighted_force, {
            "diffusion": diffusion_loss.detach(),
            "force": force.detach(),
            "weighted_force": weighted_force.detach(),
            "R_F": ratio.detach(),
        }, pred
