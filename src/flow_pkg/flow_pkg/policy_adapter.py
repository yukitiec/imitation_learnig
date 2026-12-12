from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np
import torch
from act_pkg.observation_buffer import ObservationSnapshot
from .model import FlowPolicy

POLICY_MODES = ('baseline', 'force_conditioned', 'force_dreaming')


@dataclass(frozen=True)
class TickResult:
    action: np.ndarray | None
    uncertainty: np.ndarray | None
    remaining: int
    worker_running: bool
    sampling_latency_sec: float | None
    handoff_missed: bool
    generation: int


class AsyncFlowPolicyAdapter:
    def __init__(self, checkpoints, *, policy_mode, device='cuda', prefetch_remaining=3):
        if policy_mode not in POLICY_MODES:
            raise ValueError(policy_mode)
        self.device = torch.device(device)
        self.items = [FlowPolicy.load(p, self.device) for p in checkpoints]
        if not self.items:
            raise ValueError('No flow checkpoints')
        configs = [m.config for m in self.items]
        if any(c != configs[0] for c in configs):
            raise ValueError('Ensemble model configurations differ')
        self.config = configs[0]
        if self.config.state_dim != (6 if policy_mode == 'baseline' else 12):
            raise ValueError('Checkpoint state dimension does not match policy mode')
        self.n_action_steps = self.config.n_action_steps
        self.num_inference_steps = self.config.ode_steps
        if not 1 <= prefetch_remaining < self.n_action_steps:
            raise ValueError('Invalid prefetch_remaining')
        self.prefetch_remaining = prefetch_remaining
        self._history = deque(maxlen=self.config.n_obs_steps)
        self._actions = deque()
        self._uncertainties = deque()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='flow-gpu')
        self._future = None
        self._pending = None
        self._generation = 0
        self._latency = None
        self._has_executed = False
        self._lock = RLock()

    def _frame(self, observation):
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.config.state_dim,):
            raise ValueError('Invalid state shape')
        images = []
        for image in (observation.left_rgb, observation.right_rgb):
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError('Invalid RGB image')
            images.append(torch.from_numpy(np.ascontiguousarray(image).copy()).permute(2, 0, 1).float() / 255)
        return torch.from_numpy(state.copy()), images[0], images[1]

    def _worker(self, history, stamp, generation):
        started = perf_counter()
        state = torch.stack([f[0] for f in history])[None].to(self.device)
        left = torch.stack([f[1] for f in history])[None].to(self.device)
        right = torch.stack([f[2] for f in history])[None].to(self.device)
        with torch.inference_mode():
            predictions = [model.sample(state, left, right)[:, :self.n_action_steps].cpu().numpy()[0]
                           for model in self.items]
        samples = np.stack(predictions)
        return (samples.mean(axis=0), samples.std(axis=0), perf_counter() - started, generation)

    def _submit(self, stamp):
        if self._future is not None or self._pending is not None:
            return
        history = list(self._history)
        while len(history) < self.config.n_obs_steps:
            history.insert(0, history[0])
        self._future = self._executor.submit(self._worker, history, stamp, self._generation)

    def tick(self, observation: ObservationSnapshot):
        with self._lock:
            self._history.append(self._frame(observation))
            if self._future is not None and self._future.done():
                result = self._future.result()
                self._future = None
                if result[3] == self._generation:
                    self._pending = result
                    self._latency = result[2]
            if not self._actions and self._pending is not None:
                actions, uncertainty, _, _ = self._pending
                self._actions.extend(actions.copy())
                self._uncertainties.extend(uncertainty.copy())
                self._pending = None
            if not self._actions:
                self._submit(observation.stamp_ns)
                return TickResult(None, None, 0, self._future is not None,
                                  self._latency, self._has_executed, self._generation)
            if len(self._actions) <= self.prefetch_remaining:
                self._submit(observation.stamp_ns)
            action = self._actions.popleft()
            uncertainty = self._uncertainties.popleft()
            self._has_executed = True
            return TickResult(action, uncertainty, len(self._actions),
                              self._future is not None, self._latency, False, self._generation)

    def reset(self):
        with self._lock:
            self._generation += 1
            self._history.clear()
            self._actions.clear()
            self._uncertainties.clear()
            self._pending = None
            if self._future is not None:
                self._future.cancel()
            self._future = None
            self._has_executed = False

    def close(self):
        self._executor.shutdown(wait=True, cancel_futures=True)
