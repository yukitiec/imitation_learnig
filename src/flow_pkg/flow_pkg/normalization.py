"""Checkpoint-persistent LeRobot-style MIN_MAX state/action scaling."""
from __future__ import annotations
import torch
from torch import nn

class MeanStdNormalizer(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, mode: str = 'MIN_MAX', epsilon: float = 1e-6):
        super().__init__()
        self.mode = mode.upper()
        self.epsilon = epsilon
        if self.mode not in ('MIN_MAX', 'MEAN_STD'):
            raise ValueError(self.mode)
        for name, size in [('state', state_dim), ('action', action_dim), ('force', 6)]:
            for field, fill in [('mean', 0.), ('std', 1.), ('min', 0.), ('max', 1.)]:
                self.register_buffer(f'{name}_{field}', torch.full((size,), fill))
        self.register_buffer('fitted', torch.tensor(False))

    @torch.no_grad()
    def fit(self, *, state_mean, state_std, action_mean, action_std, force_mean=None,
            force_std=None, state_min=None, state_max=None, action_min=None,
            action_max=None, force_min=None, force_max=None):
        values = {'state_mean': state_mean, 'state_std': state_std,
                  'action_mean': action_mean, 'action_std': action_std,
                  'force_mean': force_mean, 'force_std': force_std,
                  'state_min': state_min, 'state_max': state_max,
                  'action_min': action_min, 'action_max': action_max,
                  'force_min': force_min, 'force_max': force_max}
		
		# STATE & ACTION => MIN_MAX normalizeation in the same way as DP.
        if self.mode == 'MIN_MAX':
            for key in ('state_min', 'state_max', 'action_min', 'action_max'):
                if values[key] is None:
                    raise ValueError(f'Missing required MIN_MAX statistic: {key}')
        for name, value in values.items():
            if value is None:
                continue
            target = getattr(self, name)
            tensor = torch.as_tensor(value, dtype=target.dtype, device=target.device)
            if tensor.shape != target.shape or not torch.isfinite(tensor).all():
                raise ValueError(f'Invalid {name}: {tuple(tensor.shape)}')
            if name.endswith('_std'):
                tensor = tensor.clamp_min(self.epsilon)
            target.copy_(tensor)
        for name in ('state', 'action'):
            if torch.any(getattr(self, name+'_max') < getattr(self, name+'_min')):
                raise ValueError(f'{name} maximum below minimum')
        self.fitted.fill_(True)

    def require_fitted(self):
        if not bool(self.fitted.item()):
            raise RuntimeError('Normalization statistics not fitted')

    def _transform(self, x, name, inverse=False):
        self.require_fitted()
        if name == 'force' or self.mode == 'MEAN_STD':
            mean, std = getattr(self, name+'_mean'), getattr(self, name+'_std')
            return x * std + mean if inverse else (x-mean)/std
        lo, hi = getattr(self, name+'_min'), getattr(self, name+'_max')
        span = hi-lo
        if inverse:
            return (x+1)*span/2+lo
        return torch.where(span > self.epsilon,
                           2*(x-lo)/span.clamp_min(self.epsilon)-1,
                           torch.zeros_like(x))

    def normalize_state(self, x): return self._transform(x, 'state')
    def normalize_action(self, x): return self._transform(x, 'action')
    def denormalize_action(self, x): return self._transform(x, 'action', True)
    def normalize_force(self, x): return self._transform(x, 'force')
    def denormalize_force(self, x): return self._transform(x, 'force', True)
