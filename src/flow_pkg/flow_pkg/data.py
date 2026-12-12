"""LeRobot dataset bridge with explicit 60 Hz action/observation offsets."""
from __future__ import annotations

from pathlib import Path
import torch
from torch.utils.data import Dataset


class FlowDataset(Dataset):
    def __init__(self, repo_id, root, config, fps=60):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        self.config = config
        self.fps = fps
        self.base = LeRobotDataset(
            repo_id, root=Path(root),
            delta_timestamps={
                'action': [i / fps for i in range(config.horizon)],
                'observation.state': [i / fps for i in range(1-config.n_obs_steps, 1)],
                'observation.images.left': [i / fps for i in range(1-config.n_obs_steps, 1)],
                'observation.images.right': [i / fps for i in range(1-config.n_obs_steps, 1)],
            },
        )
        self.future_state = None
        if config.force_dreaming:
            self.future_state = LeRobotDataset(
                repo_id, root=Path(root),
                delta_timestamps={
                    'observation.state': [i / fps for i in range(config.horizon)],
                },
            )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        row = self.base[index]
        state = torch.as_tensor(row['observation.state']).float()
        action = torch.as_tensor(row['action']).float()
        left = torch.as_tensor(row['observation.images.left']).float()
        right = torch.as_tensor(row['observation.images.right']).float()
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if action.ndim == 1:
            raise ValueError('LeRobot action delta timestamps did not produce a horizon')
        if left.ndim == 3:
            left = left.unsqueeze(0)
            right = right.unsqueeze(0)
        if left.max() > 1.0:
            left = left / 255.0
            right = right / 255.0
        if state.shape != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(f'Unexpected state {tuple(state.shape)}')
        if action.shape != (self.config.horizon, 6):
            raise ValueError(f'Unexpected action {tuple(action.shape)}')
        # Future F/T targets require a separate prepared future-wrench dataset;
        # they cannot be derived from the *current* 12D observation.
        result = {'state': state, 'left': left, 'right': right, 'action': action}
        if self.future_state is not None:
            future = torch.as_tensor(self.future_state[index]['observation.state']).float()
            if future.shape != (self.config.horizon, 12):
                raise ValueError(f'Invalid future wrench target shape: {tuple(future.shape)}')
            result['future_ft'] = future[:, -6:]
        return result
