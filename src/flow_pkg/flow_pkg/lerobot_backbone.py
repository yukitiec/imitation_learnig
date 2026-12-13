"""Reuse LeRobot's temporal U-Net for the CFM velocity field."""
from __future__ import annotations
from torch import nn

class LeRobotConditionalUNet(nn.Module):
    def __init__(self, *, action_dim, global_cond_dim, horizon, n_obs_steps,
                 n_action_steps, down_dims, kernel_size, n_groups, time_embed_dim):
        from lerobot.configs.types import (
            FeatureType,
            PolicyFeature,
        )
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionConditionalUnet1d
        super().__init__()
        config = DiffusionConfig(
            input_features={'observation.state': PolicyFeature(type=FeatureType.STATE,
                                                               shape=(global_cond_dim,))},
            output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
            horizon=horizon, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps,
            down_dims=tuple(down_dims), kernel_size=kernel_size, n_groups=n_groups,
            diffusion_step_embed_dim=time_embed_dim, use_film_scale_modulation=True,
        )
        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=global_cond_dim)

    def forward(self, trajectory, flow_time, condition):
        return self.unet(trajectory, flow_time*100.0, global_cond=condition)
