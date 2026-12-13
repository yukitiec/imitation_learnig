# About Conditional Flow Matching Architecture

- Current flow matching is pretty fast for sampling at 5 ms compared to Diffusion policy implemented via LeRobot.
- To investigate this fast sampling, I checked the implementation `flow_pkg/flow_pkg/model.py` for FLow matching architecture.
	- I notice the model is pretty simple
	- image encoder by ResNet,
	- proprioception and force/torque encoder by MLP
	- flow velocity prediction by MLP network.
	- The training & flow loss continuously decrease, so the learning process proceed well.

- In contrast, as far as I know, in LeRobot, the noise predictor is implemented by U-net, and its iterative denoising process by DDIM sampling method takes time.
	- I am not sure about the current method is okay

- I also check the [open-source implementation](https://gitingest.com/HRI-EU/flow_matching/tree/master) and [diagram](https://gitdiagram.com/hri-eu/flow_matching) which uses transformer based encoder and decoder. Additionally, they use `torchcfm` library. 
- BERT is for text embeddings which has nothing to do with my project, but I am wondering current `flow_pkg/flow_pkg/model.py` is acceptable. I thinkg diffusio policy and flow matching can share the same architecture but with different objectives. Anyway, I wanna know the architecture for diffusion policy, open-source implementation and current my flow matching model.

- What do you think about the architecture of flow matching?

## Reference

### flow_pkg/flow_pkg/model.py

```python
"""Image/state conditioned flow matching with checkpoint-owned normalization."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .normalization import MeanStdNormalizer


@dataclass
class FlowConfig:
    state_dim: int = 6
    action_dim: int = 6
    horizon: int = 30
    n_obs_steps: int = 2
    n_action_steps: int = 12
    hidden_dim: int = 256
    image_dim: int = 128
    layers: int = 4
    ode_steps: int = 8
    force_dreaming: bool = False

    def validate(self):
        if self.state_dim not in (6, 12) or self.action_dim != 6:
            raise ValueError("Expected state_dim=6/12 and action_dim=6")
        if not (1 <= self.n_action_steps <= self.horizon):
            raise ValueError("Invalid horizon or n_action_steps")
        if min(self.n_obs_steps, self.hidden_dim, self.image_dim, self.layers, self.ode_steps) < 1:
            raise ValueError("All network dimensions and ODE steps must be positive")


class ImageEncoder(nn.Module):
    def __init__(self, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.layers(x))


class FlowPolicy(nn.Module):
    """Public API accepts raw physical state/action and [0,1] RGB tensors."""
    def __init__(self, config: FlowConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.normalizer = MeanStdNormalizer(config.state_dim, config.action_dim)
        self.image_encoder = ImageEncoder(config.image_dim)
        cond_size = config.n_obs_steps * (config.state_dim + 2 * config.image_dim)
        self.condition = nn.Sequential(nn.Linear(cond_size, config.hidden_dim), nn.SiLU())
        self.input = nn.Linear(config.horizon * config.action_dim + config.hidden_dim + 1,
                               config.hidden_dim)
        self.blocks = nn.Sequential(*(ResidualBlock(config.hidden_dim) for _ in range(config.layers)))
        self.output = nn.Linear(config.hidden_dim, config.horizon * config.action_dim)
        self.force_head = (nn.Sequential(nn.Linear(config.hidden_dim, 512), nn.SiLU(),
                                         nn.Linear(512, 512), nn.SiLU(),
                                         nn.Linear(512, config.horizon * 6))
                           if config.force_dreaming else None)

    def encode(self, state, left, right):
        b, s, d = state.shape
        if (s, d) != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(f"Unexpected state shape {tuple(state.shape)}")
        if left.shape[:2] != (b, s) or right.shape[:2] != (b, s):
            raise ValueError("Image history and state history disagree")
        features = [state]
        for image in (left, right):
            if image.ndim != 5 or image.shape[2] != 3:
                raise ValueError(f"Expected [B,S,3,H,W], got {tuple(image.shape)}")
            features.append(self.image_encoder(image.reshape(-1, *image.shape[-3:])).reshape(b, s, -1))
        return self.condition(torch.cat(features, -1).reshape(b, -1))

    def velocity(self, x, t, cond):
        b = x.shape[0]
        h = self.input(torch.cat((x.reshape(b, -1), cond, t.reshape(b, 1)), -1))
        h = self.blocks(h)
        return self.output(h).reshape(b, self.config.horizon, self.config.action_dim)

    def forward(self, state, left, right, action, *, future_ft=None,
                force_weight=0.0, action_mask=None, force_mask=None):
        self.normalizer.require_fitted()
        action = self.normalizer.normalize_action(action)
        cond = self.encode(self.normalizer.normalize_state(state), left, right)
        x0 = torch.randn_like(action)
        t = torch.rand(action.shape[0], device=action.device, dtype=action.dtype)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * action
        sq = (self.velocity(xt, t, cond) - (action - x0)).square()
        if action_mask is None:
            flow_loss = sq.mean()
        else:
            mask = action_mask.to(sq.dtype).unsqueeze(-1)
            flow_loss = (sq * mask).sum() / (mask.sum() * sq.shape[-1]).clamp_min(1)
        force_loss = flow_loss.new_zeros(())
        if self.force_head is not None:
            if future_ft is None:
                raise ValueError("Force-dreaming requires future_ft targets")
            pred = self.force_head(cond).reshape(-1, self.config.horizon, 6)
            target = self.normalizer.normalize_force(future_ft)
            element_loss = F.smooth_l1_loss(pred, target, reduction="none")
            if force_mask is None:
                force_loss = element_loss.mean()
            else:
                mask = force_mask.to(element_loss.dtype).unsqueeze(-1)
                force_loss = (element_loss * mask).sum() / (mask.sum() * 6).clamp_min(1)
        return flow_loss + float(force_weight) * force_loss, flow_loss.detach(), force_loss.detach()

    def loss(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def sample(self, state, left, right, *, steps=None, noise=None):
        self.normalizer.require_fitted()
        cond = self.encode(self.normalizer.normalize_state(state), left, right)
        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        x = torch.randn(shape, device=state.device, dtype=state.dtype) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f"Noise shape {tuple(x.shape)} != {shape}")
        count = self.config.ode_steps if steps is None else int(steps)
        if count < 1:
            raise ValueError("ODE steps must be positive")
        for i in range(count):
            t = torch.full((shape[0],), i / count, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, cond) / count
        return self.normalizer.denormalize_action(x)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.normalizer.require_fitted()
        torch.save(self.state_dict(), directory / "model.pt")
        (directory / "config.json").write_text(json.dumps(asdict(self.config), indent=2))

    @classmethod
    def load(cls, directory, device="cpu"):
        directory = Path(directory)
        config = FlowConfig(**json.loads((directory / "config.json").read_text()))
        model = cls(config)
        model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True), strict=True)
        model.normalizer.require_fitted()
        return model.to(device).eval()
```

### ~/imitation_ws/external/flow_matching/examples/flow_pubht_transformer.py

```python
#!/usr/bin/env python
#
# Copyright (c) 2024, Honda Research Institute Europe GmbH
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#  this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
#  notice, this list of conditions and the following disclaimer in the
#  documentation and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#  contributors may be used to endorse or promote products derived from
#  this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
# IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
# THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# This notebook is an example of "Affordance-based Robot Manipulation with Flow Matching" https://arxiv.org/abs/2409.01083

import sys
import time

sys.dont_write_bytecode = True
sys.path.append('../models')
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import pusht
import torch.nn as nn
from tqdm import tqdm
from resnet import get_resnet
from TransformerForDiffusion import TransformerForDiffusion
from resnet import replace_bn_with_gn
import collections
from diffusers.training_utils import EMAModel
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from diffusers.optimization import get_scheduler
from termcolor import colored
import cv2
from skvideo.io import vwrite
from torchcfm.conditional_flow_matching import *
from torchcfm.utils import *
from torchcfm.models.models import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor

##################################
dataset_path = "pusht_cchi_v7_replay.zarr.zip"

obs_horizon = 1
pred_horizon = 16
action_dim = 2
action_horizon = 8
num_epochs = 3001
vision_feature_dim = 514

# create dataset from file
dataset = pusht.PushTImageDataset(
    dataset_path=dataset_path,
    pred_horizon=pred_horizon,
    obs_horizon=obs_horizon,
    action_horizon=action_horizon
)

# save training data statistics (min, max) for each dim
stats = dataset.stats

# create dataloader
dataloader = DataLoader(
    dataset,
    batch_size=64,
    num_workers=4,
    shuffle=True,
    # accelerate cpu-gpu transfer
    pin_memory=True,
    # don't kill worker process afte each epoch
    persistent_workers=True
)

##################################################################
# create network object
vision_encoder = get_resnet('resnet18')
vision_encoder = replace_bn_with_gn(vision_encoder)
noise_pred_net = TransformerForDiffusion(
    input_dim=action_dim,
    output_dim=action_dim,
    horizon=pred_horizon,
    cond_dim=vision_feature_dim
)
nets = nn.ModuleDict({
    'vision_encoder': vision_encoder,
    'noise_pred_net': noise_pred_net
}).to(device)

##################################################################
sigma = 0.0
ema = EMAModel(
    parameters=nets.parameters(),
    power=0.75)
optimizer = torch.optim.AdamW(params=nets.parameters(), lr=1e-4, weight_decay=1e-6)
lr_scheduler = get_scheduler(
    name='cosine',
    optimizer=optimizer,
    num_warmup_steps=500,
    num_training_steps=len(dataloader) * num_epochs
)

FM = ConditionalFlowMatcher(sigma=sigma)
avg_loss_train_list = []
avg_loss_val_list = []

########################################################################
#### Train the model
for epoch in range(0, num_epochs):
    total_loss_train = 0.0
    for data in tqdm(dataloader):
        x_img = data['image'][:, :obs_horizon].to(device)
        x_pos = data['agent_pos'][:, :obs_horizon].to(device)
        x_traj = data['action'].to(device)

        x_traj = x_traj.float()
        x0 = torch.randn(x_traj.shape, device=device)
        timestep, xt, ut = FM.sample_location_and_conditional_flow(x0, x_traj)

        # encoder vision features
        image_features = nets['vision_encoder'](x_img.flatten(end_dim=1))
        image_features = image_features.reshape(*x_img.shape[:2], -1)
        obs_features = torch.cat([image_features, x_pos], dim=-1)
        # obs_cond = obs_features.flatten(start_dim=1)
        obs_cond = obs_features

        vt = nets['noise_pred_net'](xt, timestep, obs_cond)

        loss = torch.mean((vt - ut) ** 2)
        total_loss_train += loss.detach()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()

        # update Exponential Moving Average of the model weights
        ema.step(nets.parameters())

    avg_loss_train = total_loss_train / len(dataloader)
    avg_loss_train_list.append(avg_loss_train.detach().cpu().numpy())
    print(colored(f"epoch: {epoch:>02},  loss_train: {avg_loss_train:.10f}", 'yellow'))

    if epoch % 1000 == 0:
        ema.copy_to(nets.parameters())
        PATH = './flow_ema_%05d.pth' % epoch
        torch.save({'vision_encoder': nets.vision_encoder.state_dict(),
                    'noise_pred_net': nets.noise_pred_net.state_dict(),
                    'epoch': epoch,
                    'ema': ema.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict()
                    }, PATH)
        ema.restore(nets.parameters())

sys.exit(0)

########################################################################
###### test the model
PATH = './flow_ema_trans_03000.pth'
state_dict = torch.load(PATH, map_location='cuda')
ema_nets = nets
ema_nets.vision_encoder.load_state_dict(state_dict['vision_encoder'])
ema_nets.noise_pred_net.load_state_dict(state_dict['noise_pred_net'])

test_start_seed = 1000
n_test = 500

max_steps = 300
env = pusht.PushTImageEnv()

for epoch in range(n_test):
    seed = test_start_seed + epoch

    for pp in range(10):
        env.seed(seed)

        obs, info = env.reset()
        obs_deque = collections.deque(
            [obs] * obs_horizon, maxlen=obs_horizon)
        imgs = [env.render(mode='rgb_array')]
        rewards = list()
        done = False
        step_idx = 0

        with tqdm(total=max_steps, desc="Eval PushTImageEnv") as pbar:
            while not done:
                B = 1
                x_img = np.stack([x['image'] for x in obs_deque])
                x_pos = np.stack([x['agent_pos'] for x in obs_deque])
                x_pos = pusht.normalize_data(x_pos, stats=stats['agent_pos'])

                x_img = torch.from_numpy(x_img).to(device, dtype=torch.float32)
                x_pos = torch.from_numpy(x_pos).to(device, dtype=torch.float32)
                # infer action
                with torch.no_grad():
                    # get image features
                    image_features = ema_nets['vision_encoder'](x_img)
                    obs_features = torch.cat([image_features, x_pos], dim=-1)
                    obs_cond = obs_features.unsqueeze(0)

                    timehorion = 16
                    for i in range(timehorion):
                        noise = torch.rand(1, pred_horizon, action_dim).to(device)
                        x0 = noise.expand(x_img.shape[0], -1, -1)
                        timestep = torch.tensor([i / timehorion]).to(device)

                        if i == 0:
                            vt = nets['noise_pred_net'](x0, timestep, obs_cond)
                            traj = (vt * 1 / timehorion + x0)

                        else:
                            vt = nets['noise_pred_net'](traj, timestep, obs_cond)
                            traj = (vt * 1 / timehorion + traj)

                naction = traj.detach().to('cpu').numpy()
                naction = naction[0]
                action_pred = pusht.unnormalize_data(naction, stats=stats['action'])

                # only take action_horizon number of actions
                start = obs_horizon - 1
                end = start + action_horizon
                action = action_pred[start:end, :]

                # execute action_horizon number of steps
                for j in range(len(action)):
                    # stepping env
                    obs, reward, done, _, info = env.step(action[j])
                    # save observations
                    obs_deque.append(obs)
                    # and reward/vis
                    rewards.append(reward)

                    img = env.render(mode='rgb_array')
                    imgs.append(img)

                    # update progress bar
                    step_idx += 1

                    pbar.update(1)
                    pbar.set_postfix(reward=reward)

                    if step_idx > max_steps:
                        done = True
                    if done:
                        break
```

## ### ~/imitation_ws/external/flow_matching/external/models/TransformerForDiffusion.py

```python
from typing import Union, Optional, Tuple
import logging
import torch
import torch.nn as nn
from diffusion_policy.model.diffusion.positional_embedding import SinusoidalPosEmb
from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin

logger = logging.getLogger(__name__)


class TransformerForDiffusion(ModuleAttrMixin):
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 horizon: int,
                 n_obs_steps: int = None,
                 cond_dim: int = 0,
                 n_layer: int = 12,
                 n_head: int = 12,
                 n_emb: int = 768,
                 p_drop_emb: float = 0.1,
                 p_drop_attn: float = 0.1,
                 causal_attn: bool = False,
                 time_as_cond: bool = True,
                 obs_as_cond: bool = False,
                 n_cond_layers: int = 0
                 ) -> None:
        super().__init__()

        # compute number of tokens for main trunk and condition encoder
        if n_obs_steps is None:
            n_obs_steps = horizon

        T = horizon
        T_cond = 1
        if not time_as_cond:
            T += 1
            T_cond -= 1
        obs_as_cond = cond_dim > 0
        if obs_as_cond:
            assert time_as_cond
            T_cond += n_obs_steps

        # input embedding stem
        self.input_emb = nn.Linear(input_dim, n_emb)
        self.pos_emb = nn.Parameter(torch.zeros(1, T, n_emb))
        self.drop = nn.Dropout(p_drop_emb)

        # cond encoder
        self.time_emb = SinusoidalPosEmb(n_emb)
        self.cond_obs_emb = None

        if obs_as_cond:
            self.cond_obs_emb = nn.Linear(cond_dim, n_emb)

        self.cond_pos_emb = None
        self.encoder = None
        self.decoder = None
        encoder_only = False
        if T_cond > 0:
            self.cond_pos_emb = nn.Parameter(torch.zeros(1, T_cond, n_emb))
            if n_cond_layers > 0:
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=n_emb,
                    nhead=n_head,
                    dim_feedforward=4 * n_emb,
                    dropout=p_drop_attn,
                    activation='gelu',
                    batch_first=True,
                    norm_first=True
                )
                self.encoder = nn.TransformerEncoder(
                    encoder_layer=encoder_layer,
                    num_layers=n_cond_layers
                )
            else:
                self.encoder = nn.Sequential(
                    nn.Linear(n_emb, 4 * n_emb),
                    nn.Mish(),
                    nn.Linear(4 * n_emb, n_emb)
                )
            # decoder
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=n_emb,
                nhead=n_head,
                dim_feedforward=4 * n_emb,
                dropout=p_drop_attn,
                activation='gelu',
                batch_first=True,
                norm_first=True  # important for stability
            )
            self.decoder = nn.TransformerDecoder(
                decoder_layer=decoder_layer,
                num_layers=n_layer
            )
        else:
            # encoder only BERT
            encoder_only = True

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=n_emb,
                nhead=n_head,
                dim_feedforward=4 * n_emb,
                dropout=p_drop_attn,
                activation='gelu',
                batch_first=True,
                norm_first=True
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer=encoder_layer,
                num_layers=n_layer
            )

        # attention mask
        if causal_attn:
            # causal mask to ensure that attention is only applied to the left in the input sequence
            # torch.nn.Transformer uses additive mask as opposed to multiplicative mask in minGPT
            # therefore, the upper triangle should be -inf and others (including diag) should be 0.
            sz = T
            mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
            mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
            self.register_buffer("mask", mask)

            if time_as_cond and obs_as_cond:
                S = T_cond
                t, s = torch.meshgrid(
                    torch.arange(T),
                    torch.arange(S),
                    indexing='ij'
                )
                mask = t >= (s - 1)  # add one dimension since time is the first token in cond
                mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
                self.register_buffer('memory_mask', mask)
            else:
                self.memory_mask = None
        else:
            self.mask = None
            self.memory_mask = None

        # decoder head
        self.ln_f = nn.LayerNorm(n_emb)
        self.head = nn.Linear(n_emb, output_dim)

        # constants
        self.T = T
        self.T_cond = T_cond
        self.horizon = horizon
        self.time_as_cond = time_as_cond
        self.obs_as_cond = obs_as_cond
        self.encoder_only = encoder_only

        # init
        self.apply(self._init_weights)
        logger.info(
            "number of parameters: %e", sum(p.numel() for p in self.parameters())
        )

    def _init_weights(self, module):
        ignore_types = (nn.Dropout,
                        SinusoidalPosEmb,
                        nn.TransformerEncoderLayer,
                        nn.TransformerDecoderLayer,
                        nn.TransformerEncoder,
                        nn.TransformerDecoder,
                        nn.ModuleList,
                        nn.Mish,
                        nn.Sequential)
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            weight_names = [
                'in_proj_weight', 'q_proj_weight', 'k_proj_weight', 'v_proj_weight']
            for name in weight_names:
                weight = getattr(module, name)
                if weight is not None:
                    torch.nn.init.normal_(weight, mean=0.0, std=0.02)

            bias_names = ['in_proj_bias', 'bias_k', 'bias_v']
            for name in bias_names:
                bias = getattr(module, name)
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
        elif isinstance(module, TransformerForDiffusion):
            torch.nn.init.normal_(module.pos_emb, mean=0.0, std=0.02)
            if module.cond_obs_emb is not None:
                torch.nn.init.normal_(module.cond_pos_emb, mean=0.0, std=0.02)
        elif isinstance(module, ignore_types):
            # no param
            pass
        else:
            raise RuntimeError("Unaccounted module {}".format(module))

    def get_optim_groups(self, weight_decay: float = 1e-3):
        """
        This long function is unfortunately doing something very simple and is being very defensive:
        We are separating out all parameters of the model into two buckets: those that will experience
        weight decay for regularization and those that won't (biases, and layernorm/embedding weights).
        We are then returning the PyTorch optimizer object.
        """

        # separate out all parameters to those that will and won't experience regularizing weight decay
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, torch.nn.MultiheadAttention)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = "%s.%s" % (mn, pn) if mn else pn  # full param name

                if pn.endswith("bias"):
                    # all biases will not be decayed
                    no_decay.add(fpn)
                elif pn.startswith("bias"):
                    # MultiheadAttention bias starts with "bias"
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    # weights of whitelist modules will be weight decayed
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    # weights of blacklist modules will NOT be weight decayed
                    no_decay.add(fpn)

        # special case the position embedding parameter in the root GPT module as not decayed
        no_decay.add("pos_emb")
        no_decay.add("_dummy_variable")
        if self.cond_pos_emb is not None:
            no_decay.add("cond_pos_emb")

        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert (
                len(inter_params) == 0
        ), "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert (
                len(param_dict.keys() - union_params) == 0
        ), "parameters %s were not separated into either decay/no_decay set!" % (
            str(param_dict.keys() - union_params),
        )

        # create the pytorch optimizer object
        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(list(decay))],
                "weight_decay": weight_decay,
            },
            {
                "params": [param_dict[pn] for pn in sorted(list(no_decay))],
                "weight_decay": 0.0,
            },
        ]
        return optim_groups

    def configure_optimizers(self,
                             learning_rate: float = 1e-4,
                             weight_decay: float = 1e-3,
                             betas: Tuple[float, float] = (0.9, 0.95)):
        optim_groups = self.get_optim_groups(weight_decay=weight_decay)
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas
        )
        return optimizer

    def forward(self,
                sample: torch.Tensor,
                timestep: Union[torch.Tensor, float, int],
                cond: Optional[torch.Tensor] = None, **kwargs):
        """
        x: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        cond: (B,T',cond_dim)
        output: (B,T,input_dim)
        """
        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])
        time_emb = self.time_emb(timesteps).unsqueeze(1)
        # (B,1,n_emb)

        # process input
        input_emb = self.input_emb(sample)

        if self.encoder_only:
            # BERT
            token_embeddings = torch.cat([time_emb, input_emb], dim=1)
            t = token_embeddings.shape[1]
            position_embeddings = self.pos_emb[
                                  :, :t, :
                                  ]  # each position maps to a (learnable) vector
            x = self.drop(token_embeddings + position_embeddings)
            # (B,T+1,n_emb)
            x = self.encoder(src=x, mask=self.mask)
            # (B,T+1,n_emb)
            x = x[:, 1:, :]
            # (B,T,n_emb)
        else:
            # encoder
            cond_embeddings = time_emb
            if self.obs_as_cond:
                cond_obs_emb = self.cond_obs_emb(cond)
                # (B,To,n_emb)
                cond_embeddings = torch.cat([cond_embeddings, cond_obs_emb], dim=1)
            tc = cond_embeddings.shape[1]
            position_embeddings = self.cond_pos_emb[
                                  :, :tc, :
                                  ]  # each position maps to a (learnable) vector
            x = self.drop(cond_embeddings + position_embeddings)
            x = self.encoder(x)
            memory = x
            # (B,T_cond,n_emb)

            # decoder
            token_embeddings = input_emb
            t = token_embeddings.shape[1]
            position_embeddings = self.pos_emb[
                                  :, :t, :
                                  ]  # each position maps to a (learnable) vector
            x = self.drop(token_embeddings + position_embeddings)
            # (B,T,n_emb)
            x = self.decoder(
                tgt=x,
                memory=memory,
                tgt_mask=self.mask,
                memory_mask=self.memory_mask
            )
            # (B,T,n_emb)

        # head
        x = self.ln_f(x)
        x = self.head(x)
        # (B,T,n_out)
        return x
```

