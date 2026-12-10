from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class DiffusionPolicyAdapter:
    def __init__(self, checkpoints, device="cuda"):
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.device = torch.device(device)
        self.items = []
        for p in checkpoints:
            p = Path(p).expanduser().resolve()
            policy = DiffusionPolicy.from_pretrained(p).to(self.device).eval()
            pre, post = make_pre_post_processors(policy.config, p)
            self.items.append((policy, pre, post))

    def reset(self):
        for p, _, _ in self.items:
            p.reset()

    @torch.inference_mode()
    def predict(self, obs):
        outputs = []
        for policy, pre, post in self.items:
            b = {
                "observation.state": torch.from_numpy(obs.state).unsqueeze(0),
                "observation.images.left": torch.from_numpy(obs.left_rgb)
                .permute(2, 0, 1)
                .float()
                .div(255)
                .unsqueeze(0),
                "observation.images.right": torch.from_numpy(obs.right_rgb)
                .permute(2, 0, 1)
                .float()
                .div(255)
                .unsqueeze(0),
            }
            b = pre(b)
            b = {
                k: (v.to(self.device) if torch.is_tensor(v) else v)
                for k, v in b.items()
            }
            y = (
                post(policy.select_action(b))
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
            )
            outputs.append(y)
        x = np.stack(outputs)
        return x.mean(0), x.std(0, ddof=1) if len(x) > 1 else np.zeros(6)
