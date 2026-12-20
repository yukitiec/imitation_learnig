"""AsyncDP adapter with direct observation-queue population and one DDIM pass.

Requires the supplied LeRobot v0.4.3 populate_queues/predict_action_chunk contract.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock
from time import monotonic_ns, perf_counter
import numpy as np
import torch
from .async_core import ActionPlan, ActionScheduler, ObservationHistory, TimedObservation

POLICY_MODES = ('baseline', 'force_conditioned', 'force_dreaming')

def resolve_pretrained_model(value):
    root = Path(value).expanduser().resolve()
    for candidate in (root, root / 'pretrained_model'):
        if candidate.is_dir() and any((candidate / n).is_file() for n in
                                      ('model.safetensors', 'pytorch_model.bin', 'model.pt')):
            return candidate
    raise FileNotFoundError(value)

class AsyncDiffusionPolicyAdapter:
    def __init__(self, checkpoints, *, policy_mode, device='cuda', prefetch_remaining=3,
                 image_processing_method='none', action_rate_hz=60.0,
                 maximum_plan_age_sec=0.25, expected_sampling_latency_sec=0.08,
                 prefetch_margin_sec=0.02, blend_steps=3,
                 max_transition_jump=0.5):
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors
        if policy_mode not in POLICY_MODES:
            raise ValueError('Unknown policy_mode')
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        self.items = []
        for value in checkpoints:
            checkpoint = resolve_pretrained_model(value)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            pre, post = make_pre_post_processors(policy.config, checkpoint)
            self.items.append((policy, pre, post))
        if not self.items:
            raise ValueError('No checkpoints')
        config = self.items[0][0].config
        self.n_action_steps = int(config.n_action_steps)
        self.n_obs_steps = int(config.n_obs_steps)
        self.num_inference_steps = int(config.num_inference_steps)
        self.image_keys = tuple(config.image_features)
        self.expected_state_dim = int(config.input_features['observation.state'].shape[0])
        expected = {'observation.images.left', 'observation.images.right'}
        if image_processing_method == 'dis':
            expected |= {'observation.images.left_flow', 'observation.images.right_flow'}
        if image_processing_method not in ('none', 'dis') or set(self.image_keys) != expected:
            raise ValueError('Image mode and checkpoint features disagree')
        if self.expected_state_dim != (6 if policy_mode == 'baseline' else 12):
            raise ValueError('Invalid state dimension')
        if not 0 <= prefetch_remaining < self.n_action_steps:
            raise ValueError('Invalid prefetch_remaining')
        for policy, _, _ in self.items:
            c = policy.config
            if (int(c.n_obs_steps), int(c.n_action_steps), tuple(c.image_features)) != (
                    self.n_obs_steps, self.n_action_steps, self.image_keys):
                raise ValueError('Incompatible ensemble')
        self.prefetch_remaining = prefetch_remaining
        self.estimated_latency = expected_sampling_latency_sec
        self.prefetch_margin_sec = prefetch_margin_sec
        self.history = ObservationHistory(self.n_obs_steps, round(2e9 / action_rate_hz))
        self.scheduler = ActionScheduler(
            action_rate_hz, maximum_plan_age_sec,
            blend_steps=blend_steps, max_transition_jump=max_transition_jump)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dp-gpu')
        self._lock = RLock()
        self._future = None
        self._generation = 0
        self._last_sensor_stamp = None
        self._last_submitted_stamp = None
        self._closed = False
        self._latencies = []

    def _frame(self, observation):
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.expected_state_dim,) or not np.isfinite(state).all():
            raise ValueError('Invalid state')
        features = {'observation.state': torch.from_numpy(state.copy()).unsqueeze(0)}
        for key, attribute in (
            ('observation.images.left', 'left_rgb'),
            ('observation.images.right', 'right_rgb'),
            ('observation.images.left_flow', 'left_flow'),
            ('observation.images.right_flow', 'right_flow'),
        ):
            if key not in self.image_keys:
                continue
            image = getattr(observation, attribute, None)
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f'Missing or invalid {key}')
            features[key] = (torch.from_numpy(np.ascontiguousarray(image).copy())
                             .permute(2, 0, 1).float().div_(255).unsqueeze(0))
        return features

    @staticmethod
    def _vector(value):
        result = torch.as_tensor(value).detach().cpu().numpy().reshape(-1).astype(np.float64)
        if result.shape != (6,) or not np.isfinite(result).all():
            raise ValueError('Invalid physical action')
        return result.copy()

    @staticmethod
    def _normalized_chunk(policy, preprocessor, window, device):
        """Populate the exact LeRobot observation queues without warmup DDIM.

        This is deliberately version-specific: the supplied LeRobot implementation
        exposes populate_queues, OBS_STATE, OBS_IMAGES and predict_action_chunk.
        We never fabricate repeated observations or manipulate the action deque.
        """
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import OBS_STATE, OBS_IMAGES, ACTION

        policy.reset()
        required = {OBS_STATE}
        if policy.config.image_features:
            required.add(OBS_IMAGES)
        for frame in window:
            raw = {key: value.clone() for key, value in frame.features.items()}
			#normalize input states
            processed = preprocessor(raw)
            processed = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in processed.items()
            }
            if policy.config.image_features:
                # Same image stacking as DiffusionPolicy.select_action().
                processed = dict(processed)
                processed[OBS_IMAGES] = torch.stack(
                    [processed[key] for key in policy.config.image_features], dim=-4
                )
            if not required.issubset(processed):
                raise RuntimeError(f'Missing preprocessed observation keys: {required - set(processed)}')
            # populate_queues updates only recognized keys and pads early history
            # in LeRobot; here we require a complete real history window.
            policy._queues = populate_queues(policy._queues, processed)

        for key in required:
            if len(policy._queues[key]) != int(policy.config.n_obs_steps):
                raise RuntimeError(f'Incomplete observation queue: {key}')
        if len(policy._queues[ACTION]) != 0:
            raise RuntimeError('Action queue unexpectedly populated before sampling')
        # One and only one diffusion generation per policy member.
        chunk = policy.predict_action_chunk({key: None for key in required})
        expected = (1, int(policy.config.n_action_steps), 6)
        if tuple(chunk.shape) != expected or not torch.isfinite(chunk).all():
            raise RuntimeError(f'Invalid normalized chunk {tuple(chunk.shape)}; expected {expected}')
        return chunk

    def _sample(self, window, generation):
        started = perf_counter()
        members = []
        with torch.inference_mode():
            for policy, pre, post in self.items:
                normalized = self._normalized_chunk(policy, pre, window, self.device)
                # Postprocess each chronological action exactly once. LeRobot's
                # raw predict_action_chunk output is still normalized.
                actions = [self._vector(post(normalized[:, index]))
                           for index in range(self.n_action_steps)]
                members.append(np.stack(actions))
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
        stack = np.stack(members)
        return ActionPlan(window[-1].receipt_ns, stack.mean(axis=0),
                          stack.std(axis=0, ddof=1) if len(stack) > 1 else np.zeros_like(stack[0]),
                          perf_counter() - started, generation)

    def tick(self, observation=None, *, now_ns=None):
        now_ns = monotonic_ns() if now_ns is None else now_ns
        with self._lock:
            if self._closed:
                raise RuntimeError('Adapter closed')
            if observation is not None and observation.stamp_ns != self._last_sensor_stamp:
                self.history.append(TimedObservation(observation.stamp_ns, now_ns, self._frame(observation)))
                self._last_sensor_stamp = observation.stamp_ns
            if self._future is not None and self._future.done():
                completed = self._future
                self._future = None
                plan = completed.result()
                if plan.generation == self._generation:
                    self.scheduler.offer(plan)
                    self._latencies.append(plan.sampling_latency_sec)
                    self._latencies = self._latencies[-64:]
            result = self.scheduler.pop(now_ns)
            # P95 measured latency plus margin prevents systematic late starts.
            estimate = (float(np.percentile(self._latencies, 95)) if self._latencies
                        else self.estimated_latency)
            should_start = self.scheduler.should_prefetch(
                now_ns, self.prefetch_remaining, estimate, self.prefetch_margin_sec)
            if self.history.ready and self._future is None and should_start:
                window = self.history.window()
                if window[-1].sensor_stamp_ns != self._last_submitted_stamp:
                    self._last_submitted_stamp = window[-1].sensor_stamp_ns
                    self._future = self._pool.submit(self._sample, window, self._generation)
            return {'action': result.action, 'uncertainty': result.uncertainty,
                    'remaining': result.remaining, 'worker_running': self._future is not None,
                    'sampling_latency_sec': estimate, 'history_ready': self.history.ready,
                    'pending': result.pending, 'handoff': result.handoff,
                    'discarded_prefix': result.discarded_prefix, 'missed': result.missed,
                    'total_discarded': self.scheduler.total_discarded,
                    'blending': result.blending, 'blend_alpha': result.blend_alpha,
                    'handoff_jump_norm': result.jump_norm,
                    'rejected_jumps': self.scheduler.rejected_jumps}

    def reset(self):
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
            for policy, _, _ in self.items:
                policy.reset()

    def close(self):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)
