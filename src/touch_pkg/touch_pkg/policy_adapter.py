"""Force-conditioned ACT uses the same asynchronous, postprocessed ACT path.

The auxiliary dreaming head is training-only; deploy the saved ACT policy.
"""
from pathlib import Path
from act_pkg.policy_adapter import AsyncACTPolicyAdapter, resolve_checkpoint

class ForceACTPolicyAdapter(AsyncACTPolicyAdapter):
    SUPPORTED_MODES = ('force_conditioned', 'force_dreaming')

    def __init__(self, checkpoints, *, policy_mode, device='cuda',
                 prefetch_remaining=0, image_processing_method='none',
                 action_rate_hz=60.0):
        if policy_mode not in self.SUPPORTED_MODES:
            raise ValueError(f'Invalid policy_mode: {policy_mode}')
        paths = [resolve_checkpoint(path) for path in checkpoints]
        if policy_mode == 'force_dreaming':
            for path in paths:
                if not (path.parent / 'force_dream_head.pt').is_file():
                    raise FileNotFoundError(f'Missing force head beside {path}')
        super().__init__(paths, device=device,
                         prefetch_remaining=prefetch_remaining,
                         image_processing_method=image_processing_method,
                         action_rate_hz=action_rate_hz)
        if self.expected_state_dim != 12:
            raise ValueError('Force ACT requires [q_robot, Fx, Fy, Fz, Tx, Ty, Tz] (12D)')
        self.policy_mode = policy_mode
