"""Force ACT and Force-Dreaming ACT share the corrected AsyncACT scheduler.

The auxiliary dreaming head is training-only; deploy the saved ACT policy and
its matching LeRobot processors. Force observations must be 12D.
"""
from __future__ import annotations
from act_pkg.policy_adapter import AsyncACTPolicyAdapter, resolve_checkpoint


class ForceACTPolicyAdapter(AsyncACTPolicyAdapter):
    SUPPORTED_MODES = ('force_conditioned', 'force_dreaming')

    def __init__(self, checkpoints, *, policy_mode, device='cuda', **kwargs):
        if policy_mode not in self.SUPPORTED_MODES:
            raise ValueError(f'Invalid force ACT policy mode: {policy_mode}')
        paths = [resolve_checkpoint(path) for path in checkpoints]
        super().__init__(paths, device=device, expected_state_dim=12, **kwargs)
        self.policy_mode = policy_mode
