"""Temporal 1-D Conditional U-Net wrapper for Conditional Flow Matching velocity fields."""
from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

# Scale continuous flow time t in [0, 1] into the [0, 100] range expected by
# LeRobot DiffusionConditionalUnet1d's sinusoidal timestep embeddings.
FLOW_TIME_EMBEDDING_SCALE = 100.0


class LeRobotConditionalUNet(nn.Module):
    """Reuse LeRobot's ``DiffusionConditionalUnet1d`` as the CFM velocity predictor ``v(x_t, t | c)``."""

    def __init__(
        self,
        *,
        action_dim: int,
        global_cond_dim: int,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        down_dims: Sequence[int],
        kernel_size: int,
        n_groups: int,
        time_embed_dim: int,
    ) -> None:
        super().__init__()
        dims = tuple(int(dim) for dim in down_dims)
        if len(dims) < 2 or any(dim < 1 or dim % int(n_groups) != 0 for dim in dims):
            raise ValueError(
                f"down_dims must have >=2 entries divisible by n_groups={n_groups}, "
                f"got {dims}"
            )
        downsample_factor = 2 ** len(dims)
        if int(horizon) % downsample_factor != 0:
            raise ValueError(
                f"horizon={horizon} must be divisible by {downsample_factor} "
                f"(2 ** len(down_dims) for down_dims={list(dims)})"
            )

        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import (
            DiffusionConditionalUnet1d,
        )

        config = DiffusionConfig(
            input_features={
                "observation.state": PolicyFeature(
                    type=FeatureType.STATE, shape=(int(global_cond_dim),)
                )
            },
            output_features={
                "action": PolicyFeature(
                    type=FeatureType.ACTION, shape=(int(action_dim),)
                )
            },
            horizon=int(horizon),
            n_obs_steps=int(n_obs_steps),
            n_action_steps=int(n_action_steps),
            down_dims=dims,
            kernel_size=int(kernel_size),
            n_groups=int(n_groups),
            diffusion_step_embed_dim=int(time_embed_dim),
            use_film_scale_modulation=True,
        )
        self.unet = DiffusionConditionalUnet1d(
            config, global_cond_dim=int(global_cond_dim)
        )

    def forward(
        self,
        trajectory: Tensor,
        flow_time: Tensor,
        condition: Tensor,
    ) -> Tensor:
        """Predict velocity ``dx/dt`` with shape ``(B, horizon, action_dim)``."""
        return self.unet(
            trajectory,
            flow_time * FLOW_TIME_EMBEDDING_SCALE,
            global_cond=condition,
        )