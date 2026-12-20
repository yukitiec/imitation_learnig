"""Async Flow Matching inference with independent history and smoothstep handoffs.

Unlike LeRobot ACT/DP, FlowPolicy.sample() already normalizes observations
and denormalizes physical actions. Never apply LeRobot processors again.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock
from time import monotonic_ns, perf_counter
import numpy as np
import torch
from .async_core import ActionPlan, ActionScheduler, ObservationHistory, TimedObservation
from .model import FlowPolicy

POLICY_MODES = ('baseline', 'force_conditioned', 'force_dreaming')


def resolve_checkpoint(path):
    path = Path(path).expanduser().resolve()
    for candidate in (path, path / 'pretrained_model'):
        if (candidate / 'model.pt').is_file() and (candidate / 'config.json').is_file():
            return candidate
    raise FileNotFoundError(f'Flow checkpoint missing model.pt/config.json: {path}')


class AsyncFlowPolicyAdapter:
    def __init__(self, checkpoints, *, policy_mode, device='cuda',
                 prefetch_remaining=3, image_processing_method='none',
                 action_rate_hz=60.0, maximum_plan_age_sec=0.25,
                 expected_sampling_latency_sec=0.08, prefetch_margin_sec=0.02,
                 blend_steps=3, max_transition_jump=0.5):
        if policy_mode not in POLICY_MODES:
            raise ValueError(f'Invalid policy_mode: {policy_mode}')
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        self.items = [FlowPolicy.load(resolve_checkpoint(path), self.device)
                      for path in checkpoints]
        if not self.items:
            raise ValueError('At least one Flow checkpoint is required')
        self.config = self.items[0].config
        if any(model.config != self.config for model in self.items):
            raise ValueError('Ensemble checkpoints have different configurations')
        expected_state = 6 if policy_mode == 'baseline' else 12
        if self.config.state_dim != expected_state:
            raise ValueError(f'{policy_mode} requires {expected_state}D state')
        if bool(self.config.force_dreaming) != (policy_mode == 'force_dreaming'):
            raise ValueError('Policy mode and checkpoint force_dreaming flag disagree')
        if image_processing_method != self.config.image_processing_method:
            raise ValueError('DIS/RGB mode does not match checkpoint')
        if not 0 <= int(prefetch_remaining) < self.config.n_action_steps:
            raise ValueError('prefetch_remaining must be in [0, n_action_steps)')
        self.n_action_steps = int(self.config.n_action_steps)
        self.num_inference_steps = int(self.config.ode_steps)
        self.prefetch_remaining = int(prefetch_remaining)
        self.estimated_latency = float(expected_sampling_latency_sec)
        self.prefetch_margin_sec = float(prefetch_margin_sec)
        self.history = ObservationHistory(self.config.n_obs_steps,
                                          round(2e9 / action_rate_hz))
        self.scheduler = ActionScheduler(action_rate_hz, maximum_plan_age_sec,
                                         blend_steps=blend_steps,
                                         max_transition_jump=max_transition_jump)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='flow-gpu')
        self._lock = RLock()
        self._future = None
        self._generation = 0
        self._last_sensor_stamp = None
        self._last_submitted_stamp = None
        self._latencies = []
        self._closed = False

    def _frame(self, observation):
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.config.state_dim,) or not np.isfinite(state).all():
            raise ValueError('Invalid observation state')
        features = {'state': torch.from_numpy(state.copy())}
        keys = [('left', 'left_rgb'), ('right', 'right_rgb')]
        if self.config.image_processing_method == 'dis':
            keys.extend([('left_flow', 'left_flow'), ('right_flow', 'right_flow')])
        for key, attribute in keys:
            image = getattr(observation, attribute, None)
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                    image.ndim != 3 or image.shape[-1] != 3 or
                    tuple(image.shape[:2]) != tuple(self.config.image_size)):
                raise ValueError(f'Invalid or missing {attribute}')
            # normalize image from by dividing by 255.
            features[key] = (torch.from_numpy(np.ascontiguousarray(image).copy())
                             .permute(2, 0, 1).float().div_(255.0))
        return features

    def _sample(self, window, generation):
        started = perf_counter()
        keys = tuple(window[-1].features)
        batch = {key: torch.stack([frame.features[key] for frame in window], dim=0)
                 .unsqueeze(0).to(self.device) for key in keys}
        members = []
        with torch.inference_mode():
            for model in self.items:
                # FlowPolicy.sample() owns state MIN_MAX and action inverse scaling.
                # The action window begins at n_obs_steps-1, as in LeRobot DP.
                result = model.sample(batch['state'], batch['left'], batch['right'],
                                      left_flow=batch.get('left_flow'),
                                      right_flow=batch.get('right_flow'))
                start = self.config.n_obs_steps - 1
                actions = result[0, start:start + self.n_action_steps].cpu().numpy()
                if actions.shape != (self.n_action_steps, 6) or not np.isfinite(actions).all():
                    raise RuntimeError('Invalid physical Flow action chunk')
                members.append(actions.astype(np.float64, copy=False))
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
        stacked = np.stack(members)
        return ActionPlan(window[-1].receipt_ns, stacked.mean(axis=0),
                          stacked.std(axis=0, ddof=1) if len(members) > 1
                          else np.zeros_like(stacked[0]),
                          perf_counter() - started, generation)

    def tick(self, observation=None, *, now_ns=None):
        now_ns = monotonic_ns() if now_ns is None else int(now_ns)
        with self._lock:
            if self._closed:
                raise RuntimeError('Adapter closed')
            if observation is not None and observation.stamp_ns != self._last_sensor_stamp:
                self.history.append(TimedObservation(observation.stamp_ns, now_ns,
                                                     self._frame(observation)))
                self._last_sensor_stamp = observation.stamp_ns
            if self._future is not None and self._future.done():
                future, self._future = self._future, None
                plan = future.result()
                if plan.generation == self._generation:
                    self.scheduler.offer(plan)
                    self._latencies = (self._latencies + [plan.sampling_latency_sec])[-64:]
            result = self.scheduler.pop(now_ns)
            estimate = (float(np.percentile(self._latencies, 95)) if self._latencies
                        else self.estimated_latency)
            if (self.history.ready and self._future is None and
                    self.scheduler.should_prefetch(now_ns, self.prefetch_remaining,
                                                   estimate, self.prefetch_margin_sec)):
                window = self.history.window()
                if window[-1].sensor_stamp_ns != self._last_submitted_stamp:
                    self._last_submitted_stamp = window[-1].sensor_stamp_ns
                    self._future = self._pool.submit(self._sample, window, self._generation)
            return {**result, 'worker_running': self._future is not None,
                    'sampling_latency_sec': estimate, 'history_ready': self.history.ready,
                    'total_discarded': self.scheduler.total_discarded,
                    'rejected_jumps': self.scheduler.rejected_jumps}

    def reset(self):
        # Wait for the sole worker before clearing model-related state.
        with self._lock:
            if self._future is not None:
                self._future.result()
                self._future = None
            self._generation += 1
            self.history.clear()
            self.scheduler.reset()
            self._last_sensor_stamp = None
            self._last_submitted_stamp = None
            self._latencies.clear()

    def close(self):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)
