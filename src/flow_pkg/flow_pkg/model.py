"""Conditional flow matching with separate LeRobot RGB encoders and temporal U-Net."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import torch
from torch import nn
import torch.nn.functional as F
from .normalization import MeanStdNormalizer
from .lerobot_vision import LeRobotVisionEncoder
from .lerobot_backbone import LeRobotConditionalUNet

@dataclass
class FlowConfig:
    state_dim: int = 6
    action_dim: int = 6
    horizon: int = 32
    n_obs_steps: int = 2
    n_action_steps: int = 6
    hidden_dim: int = 256
    image_dim: int = 128  # legacy compatibility
    layers: int = 4  # legacy compatibility
    ode_steps: int = 16
    force_dreaming: bool = False
    architecture: str = 'lerobot_conditional_unet1d'
    unet_down_dims: tuple[int, ...] = (128, 256, 512)
    unet_kernel_size: int = 5
    unet_groups: int = 8
    time_embed_dim: int = 128
    force_hidden_dim: int = 256
    force_action_detach: bool = False  # legacy compatibility; unused
    normalization_mode: str = 'MIN_MAX'
    vision_backbone: str = 'resnet18'
    image_size: tuple[int, int] = (512, 512)
    separate_rgb_encoders: bool = False
    shared_image_encoder: bool = True
    image_processing_method: str = "none"
    pretrained_backbone_weights: str | None = 'ResNet18_Weights.IMAGENET1K_V1'
    use_group_norm: bool = False
    spatial_softmax_num_keypoints: int = 32

    def validate(self):
        if self.state_dim not in (6, 12) or self.action_dim != 6:
            raise ValueError('Expected 6D/12D state and 6D actions')
        if self.architecture != 'lerobot_conditional_unet1d':
            raise ValueError('Only LeRobot temporal U-Net is supported')
        if not (1 <= self.n_action_steps <= self.horizon) or self.n_obs_steps < 1:
            raise ValueError('Invalid action/observation horizons')
        if self.ode_steps < 1 or self.hidden_dim < 1 or self.force_hidden_dim < 1:
            raise ValueError('Invalid model dimensions')
        if self.normalization_mode.upper() != 'MIN_MAX':
            raise ValueError('This parity configuration requires MIN_MAX state/action')
        if self.image_processing_method not in ('none', 'dis'):
            raise ValueError('image_processing_method must be none or dis')
        if self.shared_image_encoder == self.separate_rgb_encoders:
            raise ValueError('Choose shared_image_encoder or separate_rgb_encoders')
        if len(self.unet_down_dims) < 2 or any(d % self.unet_groups for d in self.unet_down_dims):
            raise ValueError('Invalid U-Net channels')

class ObservationForceHead(nn.Module):
    """Future wrench is predicted only from current observation conditioning."""
    def __init__(self, condition_dim, horizon, hidden):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(nn.Linear(condition_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, horizon*6))

    def forward(self, condition):
        return self.net(condition).reshape(-1, self.horizon, 6)

class FlowPolicy(nn.Module):
    def __init__(self, config: FlowConfig):
        super().__init__()
        config.validate()
        self.config = config
        # Diagnostic values are overwritten on every training forward.
        self.last_R_F = torch.tensor(0.0)
        self.last_weighted_force = torch.tensor(0.0)
        self.normalizer = MeanStdNormalizer(config.state_dim, config.action_dim,
                                            mode=config.normalization_mode)
        vision_kwargs = dict(image_size=tuple(config.image_size), backbone=config.vision_backbone,
                             pretrained_backbone_weights=config.pretrained_backbone_weights,
                             use_group_norm=config.use_group_norm,
                             spatial_softmax_num_keypoints=config.spatial_softmax_num_keypoints)
        self.left_image_encoder = LeRobotVisionEncoder(**vision_kwargs)
        self.right_image_encoder = (self.left_image_encoder if config.shared_image_encoder
                                    else LeRobotVisionEncoder(**vision_kwargs))
        self.left_flow_encoder = (self.left_image_encoder if config.shared_image_encoder
                                  else LeRobotVisionEncoder(**vision_kwargs)) if config.image_processing_method == 'dis' else None
        self.right_flow_encoder = (self.left_image_encoder if config.shared_image_encoder
                                   else LeRobotVisionEncoder(**vision_kwargs)) if config.image_processing_method == 'dis' else None
        visual_dim = self.left_image_encoder.feature_dim
        if visual_dim != self.right_image_encoder.feature_dim:
            raise ValueError('Camera feature dimensions differ')
        raw_dim = config.n_obs_steps*(config.state_dim + (4 if config.image_processing_method == "dis" else 2)*visual_dim)
        self.observation_encoder = nn.Sequential(nn.Linear(raw_dim, config.hidden_dim), nn.SiLU())
        self.unet = LeRobotConditionalUNet(
            action_dim=config.action_dim, global_cond_dim=config.hidden_dim,
            horizon=config.horizon, n_obs_steps=config.n_obs_steps,
            n_action_steps=config.n_action_steps, down_dims=tuple(config.unet_down_dims),
            kernel_size=config.unet_kernel_size, n_groups=config.unet_groups,
            time_embed_dim=config.time_embed_dim)
        self.force_head = (ObservationForceHead(config.hidden_dim, config.horizon,
                                               config.force_hidden_dim)
                           if config.force_dreaming else None)

    def encode(self, state, left, right, left_flow=None, right_flow=None):
        if state.ndim != 3 or state.shape[1:] != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(f'Invalid state history {tuple(state.shape)}')
        b, s, _ = state.shape
        features = [state]
        pairs = [(left, self.left_image_encoder), (right, self.right_image_encoder)]
        if self.config.image_processing_method == 'dis':
            if left_flow is None or right_flow is None:
                raise ValueError('DIS requires both optical flow cameras')
            pairs.extend(((left_flow, self.left_flow_encoder), (right_flow, self.right_flow_encoder)))
        for image, encoder in pairs:
            if image.ndim != 5 or image.shape[:3] != (b, s, 3):
                raise ValueError(f'Invalid RGB history {tuple(image.shape)}')
            features.append(encoder(image.reshape(-1, *image.shape[-3:])).reshape(b, s, -1))
        return self.observation_encoder(torch.cat(features, dim=-1).reshape(b, -1))

    def velocity(self, x, t, condition):
        return self.unet(x, t, condition)

    def predict_force(self, condition):
        if self.force_head is None:
            raise RuntimeError('Force head is disabled')
        return self.normalizer.denormalize_force(self.force_head(condition))

    def forward(self, state, left, right, action, *, future_ft=None, force_weight=0., left_flow=None, right_flow=None,
                action_mask=None, force_mask=None):
        self.normalizer.require_fitted()
        target = self.normalizer.normalize_action(action)
        condition = self.encode(self.normalizer.normalize_state(state), left, right, left_flow, right_flow)
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        xt = (1-t[:, None, None])*noise+t[:, None, None]*target
        loss_elements = (self.velocity(xt, t, condition)-(target-noise)).square()
        if action_mask is None:
            flow_loss = loss_elements.mean()
        else:
            mask = action_mask.to(loss_elements.dtype).unsqueeze(-1)
            flow_loss = (loss_elements*mask).sum()/(mask.sum()*target.shape[-1]).clamp_min(1)
        force_loss = flow_loss.new_zeros(())
        if self.force_head is None and force_weight != 0:
            raise ValueError('force_weight must be zero when force dreaming is disabled')
        if self.force_head is not None:
            if future_ft is None:
                raise ValueError('future_ft is required for force dreaming')
            forecast = self.force_head(condition)
            target_ft = self.normalizer.normalize_force(future_ft)
            element = F.smooth_l1_loss(forecast, target_ft, reduction='none')
            if force_mask is None:
                force_loss = element.mean()
            else:
                mask = force_mask.to(element.dtype).unsqueeze(-1)
                force_loss = (element*mask).sum()/(mask.sum()*6).clamp_min(1)
        weighted_force = float(force_weight) * force_loss
        self.last_R_F = (weighted_force.detach() / flow_loss.detach().abs().clamp_min(1e-8))
        self.last_weighted_force = weighted_force.detach()
        return flow_loss + weighted_force, flow_loss.detach(), force_loss.detach()

    def loss(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def sample(self, state, left, right, *, steps=None, noise=None, return_force=False, left_flow=None, right_flow=None):
        self.normalizer.require_fitted()
        condition = self.encode(self.normalizer.normalize_state(state), left, right, left_flow, right_flow)
        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        x = torch.randn(shape, dtype=state.dtype, device=state.device) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f'Invalid noise shape {tuple(x.shape)}')
        count = self.config.ode_steps if steps is None else int(steps)
        if count < 1:
            raise ValueError('ODE steps must be positive')
        for i in range(count):
            t = torch.full((shape[0],), i/count, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, condition)/count
        actions = self.normalizer.denormalize_action(x)
        if return_force:
            return actions, self.predict_force(condition)
        return actions

    def save(self, directory):
        self.normalizer.require_fitted()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory/'model.pt')
        (directory/'config.json').write_text(json.dumps(asdict(self.config), indent=2))

    @classmethod
    def load(cls, directory, device='cpu'):
        directory = Path(directory)
        config = FlowConfig(**json.loads((directory/'config.json').read_text()))
        model = cls(config)
        model.load_state_dict(torch.load(directory/'model.pt', map_location='cpu', weights_only=True), strict=True)
        model.normalizer.require_fitted()
        return model.to(device).eval()
