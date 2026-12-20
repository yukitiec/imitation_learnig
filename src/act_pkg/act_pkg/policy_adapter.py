"""LeRobot v0.4.x ACT: single-worker chunk inference and AsyncDP-style scheduling.

The saved LeRobot pre/postprocessors are applied exactly once. Standard ACT
_action_queue is used; temporal ensembling is deliberately unsupported.
"""
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock
from time import monotonic_ns, perf_counter
import numpy as np
import torch
from .async_core import ActionPlan, ActionScheduler

IMAGE_ATTRS = {
    'observation.images.left': 'left_rgb',
    'observation.images.right': 'right_rgb',
    'observation.images.left_flow': 'left_flow',
    'observation.images.right_flow': 'right_flow',
}


def resolve_checkpoint(value):
    root = Path(value).expanduser().resolve()
    for candidate in (root, root / 'pretrained_model'):
        if candidate.is_dir() and any((candidate / n).is_file() for n in
                                      ('model.safetensors', 'pytorch_model.bin', 'model.pt', 'model.pth')):
            return candidate
    raise FileNotFoundError(f'ACT checkpoint not found: {value}')


class AsyncACTPolicyAdapter:
    """Inference worker owns all policy/CUDA calls; ROS timer owns scheduling."""

    def __init__(self, checkpoints, *, device='cuda', prefetch_remaining=0,
                 image_processing_method='none', action_rate_hz=60.0,
                 maximum_plan_age_sec=0.25, expected_sampling_latency_sec=0.08,
                 prefetch_margin_sec=0.02, blend_steps=3,
                 max_transition_jump=0.5, expected_state_dim=None):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        self.items = []
        for path in checkpoints:
            checkpoint = resolve_checkpoint(path)
            policy = ACTPolicy.from_pretrained(checkpoint).to(self.device).eval()
            if getattr(policy.config, 'temporal_ensemble_coeff', None) is not None:
                raise ValueError('AsyncACT requires temporal_ensemble_coeff=None')
            pre, post = make_pre_post_processors(policy.config, checkpoint)
            policy.reset()
            self.items.append((policy, pre, post))
        if not self.items:
            raise ValueError('At least one ACT checkpoint is required')
        cfg = self.items[0][0].config
        self.n_action_steps = int(cfg.n_action_steps)
        self.expected_state_dim = int(cfg.input_features['observation.state'].shape[0])
        self.image_keys = tuple(cfg.image_features)
        expected = {'observation.images.left', 'observation.images.right'}
        if image_processing_method == 'dis':
            expected.update(('observation.images.left_flow', 'observation.images.right_flow'))
        if image_processing_method not in ('none', 'dis') or set(self.image_keys) != expected:
            raise ValueError('Checkpoint image features disagree with RGB/DIS setting')
        if expected_state_dim is not None and self.expected_state_dim != expected_state_dim:
            raise ValueError(f'Expected {expected_state_dim}D state, checkpoint has {self.expected_state_dim}D')
        if not 0 <= int(prefetch_remaining) < self.n_action_steps:
            raise ValueError('prefetch_remaining must be in [0, n_action_steps)')
        for policy, _, _ in self.items:
            other = policy.config
            if (int(other.n_action_steps) != self.n_action_steps or
                    tuple(other.image_features) != self.image_keys or
                    int(other.input_features['observation.state'].shape[0]) != self.expected_state_dim):
                raise ValueError('ACT ensemble checkpoint mismatch')
        self.prefetch_remaining = int(prefetch_remaining)
        self.estimated_latency = float(expected_sampling_latency_sec)
        self.prefetch_margin_sec = float(prefetch_margin_sec)
        self.scheduler = ActionScheduler(action_rate_hz, maximum_plan_age_sec,
                                         blend_steps=blend_steps,
                                         max_transition_jump=max_transition_jump)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='act-gpu')
        self._lock = RLock()
        self._future = None
        self._generation = 0
        self._latest = None
        self._last_sensor_stamp = None
        self._last_submitted_stamp = None
        self._latencies = []
        self._closed = False

    def _frame(self, observation):
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.expected_state_dim,) or not np.isfinite(state).all():
            raise ValueError('Invalid ACT observation.state')
        frame = {'observation.state': torch.from_numpy(state.copy()).unsqueeze(0)}
        for key in self.image_keys:
            image = getattr(observation, IMAGE_ATTRS[key], None)
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                    image.ndim != 3 or image.shape[-1] != 3):
                raise ValueError(f'Missing or invalid {key}')
            frame[key] = (torch.from_numpy(np.ascontiguousarray(image).copy())
                          .permute(2, 0, 1).float().div_(255).unsqueeze(0))
        return frame

    @staticmethod
    def _vector(value):
        vector = torch.as_tensor(value).detach().cpu().numpy().reshape(-1).astype(np.float64)
        if vector.shape != (6,) or not np.isfinite(vector).all():
            raise RuntimeError('Invalid physical ACT action')
        return vector.copy()

    def _sample(self, frame, source_ns, generation):
        started = perf_counter()
        chunks = []
        with torch.inference_mode():
            for policy, pre, post in self.items:
                # Resetting clears ACT's private action deque. Only this worker
                # ever touches policy state, so reset cannot race with sampling.
                policy.reset()
				#normalize input states
                processed = pre({key: value.clone() for key, value in frame.items()})
                processed = {key: value.to(self.device) if torch.is_tensor(value) else value
                             for key, value in processed.items()}
                first = policy.select_action(processed)
                queue = getattr(policy, '_action_queue', None)
                if not isinstance(queue, deque) or len(queue) != self.n_action_steps - 1:
                    raise RuntimeError('Incompatible ACT v0.4.x _action_queue contract')
                # Raw first and queued actions are normalized. Apply the saved
                # postprocessor to every action exactly once.
                actions = [self._vector(post(first))]
                actions.extend(self._vector(post(queue.popleft()))
                               for _ in range(self.n_action_steps - 1))
                chunks.append(np.stack(actions))
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
        stack = np.stack(chunks)
        return ActionPlan(source_ns, stack.mean(axis=0),
                          stack.std(axis=0, ddof=1) if len(stack) > 1
                          else np.zeros_like(stack[0]),
                          perf_counter() - started, generation)

    def tick(self, observation=None, *, now_ns=None):
        now_ns = monotonic_ns() if now_ns is None else int(now_ns)
        with self._lock:
            if self._closed:
                raise RuntimeError('ACT adapter is closed')
            if observation is not None and observation.stamp_ns != self._last_sensor_stamp:
                self._latest = (self._frame(observation), now_ns, observation.stamp_ns)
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
            if (self._latest is not None and self._future is None and
                    self.scheduler.should_prefetch(now_ns, self.prefetch_remaining,
                                                   estimate, self.prefetch_margin_sec)):
                frame, receipt, sensor_stamp = self._latest
                if sensor_stamp != self._last_submitted_stamp:
                    self._last_submitted_stamp = sensor_stamp
                    self._future = self._pool.submit(self._sample, frame, receipt, self._generation)
            return {**result, 'worker_running': self._future is not None,
                    'sampling_latency_sec': estimate,
                    'total_discarded': self.scheduler.total_discarded,
                    'rejected_jumps': self.scheduler.rejected_jumps,
                    'generation': self._generation}

    def reset(self):
        with self._lock:
            if self._future is not None:
                self._future.result()
                self._future = None
            self._generation += 1
            self.scheduler.reset()
            self._latest = None
            self._last_sensor_stamp = None
            self._last_submitted_stamp = None
            self._latencies.clear()
            for policy, _, _ in self.items:
                policy.reset()

    def close(self):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)


ACTPolicyAdapter = AsyncACTPolicyAdapter
