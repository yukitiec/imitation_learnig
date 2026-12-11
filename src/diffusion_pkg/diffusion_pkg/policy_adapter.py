from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import torch

from act_pkg.observation_buffer import ObservationSnapshot

MODEL_FILENAMES = ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")
POLICY_MODES = ("baseline", "force_conditioned", "force_dreaming")


def resolve_pretrained_model(path: str | Path) -> Path:
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if directory.is_dir() and any((directory / name).is_file() for name in MODEL_FILENAMES):
            return directory
    raise FileNotFoundError(f"No local LeRobot pretrained policy under {candidate}")


@dataclass(frozen=True)
class ChunkResult:
    actions: np.ndarray          # [K, 6]
    uncertainty: np.ndarray      # [K, 6]
    sampling_latency_sec: float
    source_stamp_ns: int
    generation: int


@dataclass(frozen=True)
class TickResult:
    action: np.ndarray | None
    uncertainty: np.ndarray | None
    remaining: int
    worker_running: bool
    sampling_latency_sec: float | None
    handoff_missed: bool
    generation: int


class AsyncDiffusionPolicyAdapter:
    """Double-buffered DP adapter with one CPU action queue and one GPU worker.

    The ROS thread only copies observations, polls a Future, and pops NumPy
    actions. All preprocessing, GPU denoising, postprocessing, and ensemble
    aggregation run in a single dedicated worker. A future chunk is requested
    when ``prefetch_remaining`` actions remain. The completed chunk becomes
    the next full queue at handoff. This intentionally trades a context age of
    roughly prefetch_remaining/control_rate seconds for uninterrupted output.
    """

    def __init__(
        self,
        checkpoints: Iterable[str | Path],
        *,
        policy_mode: str,
        device: str = "cuda",
        prefetch_remaining: int = 3,
    ) -> None:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        if policy_mode not in POLICY_MODES:
            raise ValueError(f"policy_mode must be one of {POLICY_MODES}")
        self.policy_mode = policy_mode
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.items: list[tuple[Any, Any, Any, Path]] = []
        for path in checkpoints:
            checkpoint = resolve_pretrained_model(path)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            pre, post = make_pre_post_processors(policy.config, checkpoint)
            self.items.append((policy, pre, post, checkpoint))
        if not self.items:
            raise ValueError("At least one checkpoint is required")

        dimensions = {self._state_dim(item[0]) for item in self.items}
        action_steps = {int(item[0].config.n_action_steps) for item in self.items}
        obs_steps = {int(item[0].config.n_obs_steps) for item in self.items}
        inference_steps = {int(item[0].config.num_inference_steps) for item in self.items}
        expected = 6 if policy_mode == "baseline" else 12
        if dimensions != {expected}:
            raise ValueError(f"mode={policy_mode} requires state [{expected}], got {dimensions}")
        if len(action_steps) != 1 or len(obs_steps) != 1 or len(inference_steps) != 1:
            raise ValueError("Ensemble checkpoints disagree on DP queue configuration")
        self.n_action_steps = action_steps.pop()
        self.n_obs_steps = obs_steps.pop()
        self.num_inference_steps = inference_steps.pop()
        if not 1 <= prefetch_remaining < self.n_action_steps:
            raise ValueError("prefetch_remaining must be in [1, n_action_steps-1]")
        self.prefetch_remaining = int(prefetch_remaining)

        self._history: deque[dict[str, torch.Tensor]] = deque(maxlen=self.n_obs_steps)
        self._actions: deque[np.ndarray] = deque()
        self._uncertainties: deque[np.ndarray] = deque()
        self._pending: ChunkResult | None = None
        self._future: Future[ChunkResult] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dp-gpu")
        self._lock = RLock()
        self._generation = 0
        self._last_sampling_latency: float | None = None
        self._cuda_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

    @staticmethod
    def _state_dim(policy: Any) -> int:
        feature = policy.config.input_features.get("observation.state")
        if feature is None:
            raise ValueError("Checkpoint lacks observation.state")
        return int(feature.shape[0])

    @property
    def expected_state_dim(self) -> int:
        return self._state_dim(self.items[0][0])

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._history.clear()
            self._actions.clear()
            self._uncertainties.clear()
            self._pending = None
            if self._future is not None:
                self._future.cancel()
            self._future = None
            for policy, _, _, _ in self.items:
                policy.reset()

    def _frame(self, observation: ObservationSnapshot) -> dict[str, torch.Tensor]:
        if observation.state.shape != (self.expected_state_dim,):
            raise RuntimeError(
                f"Observation state {observation.state.shape} does not match ({self.expected_state_dim},)"
            )
        return {
            "observation.state": torch.from_numpy(observation.state.copy()).float().unsqueeze(0),
            "observation.images.left": torch.from_numpy(observation.left_rgb.copy()).permute(2, 0, 1).contiguous().float().div(255).unsqueeze(0),
            "observation.images.right": torch.from_numpy(observation.right_rgb.copy()).permute(2, 0, 1).contiguous().float().div(255).unsqueeze(0),
        }

    def _history_batch(self) -> dict[str, torch.Tensor]:
        frames = list(self._history)
        if not frames:
            raise RuntimeError("Observation history is empty")
        while len(frames) < self.n_obs_steps:
            frames.insert(0, frames[0])
        return {
            key: torch.stack([frame[key] for frame in frames], dim=1)
            for key in frames[0]
        }

    def _sample_worker(
        self,
        batch: dict[str, torch.Tensor],
        source_stamp_ns: int,
        generation: int,
    ) -> ChunkResult:
        started = perf_counter()
        predictions = []
        stream_context = (
            torch.cuda.stream(self._cuda_stream)
            if self._cuda_stream is not None
            else torch.no_grad()
        )
        with torch.inference_mode(), stream_context:
            for policy, preprocessor, postprocessor, _ in self.items:
                local = {key: value.clone() for key, value in batch.items()}
                processed = preprocessor(local)
                processed = {
                    key: value.to(self.device, non_blocking=True) if torch.is_tensor(value) else value
                    for key, value in processed.items()
                }
                # Offline history batch bypasses LeRobot's internal online
                # queues and returns all configured executable actions.
                chunk = policy.predict_action_chunk(processed)
                chunk = postprocessor(chunk)
                array = torch.as_tensor(chunk).squeeze(0).detach().cpu().numpy().astype(np.float64)
                if array.ndim != 2 or array.shape[1] != 6:
                    raise RuntimeError(f"Invalid DP chunk shape: {array.shape}")
                if len(array) < self.n_action_steps:
                    raise RuntimeError(
                        f"DP returned {len(array)} actions, expected at least {self.n_action_steps}"
                    )
                predictions.append(array[: self.n_action_steps])
            if self._cuda_stream is not None:
                self._cuda_stream.synchronize()
        stacked = np.stack(predictions, axis=0)
        mean = stacked.mean(axis=0)
        uncertainty = stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros_like(mean)
        if not np.isfinite(mean).all() or not np.isfinite(uncertainty).all():
            raise RuntimeError("Non-finite DP chunk")
        return ChunkResult(
            actions=mean,
            uncertainty=uncertainty,
            sampling_latency_sec=perf_counter() - started,
            source_stamp_ns=source_stamp_ns,
            generation=generation,
        )

    def _submit_locked(self, source_stamp_ns: int) -> None:
        if self._future is not None or self._pending is not None:
            return
        batch = self._history_batch()
        generation = self._generation
        self._future = self._executor.submit(
            self._sample_worker, batch, source_stamp_ns, generation
        )

    def _poll_locked(self) -> None:
        if self._future is None or not self._future.done():
            return
        future, self._future = self._future, None
        result = future.result()
        if result.generation == self._generation:
            self._pending = result
            self._last_sampling_latency = result.sampling_latency_sec

    def tick(self, observation: ObservationSnapshot) -> TickResult:
        with self._lock:
            self._history.append(self._frame(observation))
            self._poll_locked()

            # Bootstrap: no current queue. Submit sampling and report no action
            # until the initial chunk is ready.
            if not self._actions and self._pending is None:
                self._submit_locked(observation.stamp_ns)
                return TickResult(
                    None, None, 0, self._future is not None,
                    self._last_sampling_latency, True, self._generation,
                )

            # Atomic handoff. Use the complete prefetched chunk. The chunk was
            # conditioned on an observation captured R control ticks earlier;
            # this is the deliberate look-ahead trade-off that preserves six
            # published actions and a repeated R-tick sampling margin.
            if not self._actions and self._pending is not None:
                self._actions.extend(row.copy() for row in self._pending.actions)
                self._uncertainties.extend(
                    row.copy() for row in self._pending.uncertainty
                )
                self._pending = None

            if not self._actions:
                # Worker missed the handoff. Do not replay a stale action; the
                # separate command filter watchdog owns safe fallback behavior.
                return TickResult(
                    None, None, 0, self._future is not None,
                    self._last_sampling_latency, True, self._generation,
                )

            # Threshold semantics: launch when R actions remain BEFORE this
            # tick's pop. For R=3 at 20 Hz, new output is needed 150 ms later.
            if len(self._actions) <= self.prefetch_remaining:
                self._submit_locked(observation.stamp_ns)
            action = self._actions.popleft()
            uncertainty = self._uncertainties.popleft()
            remaining = len(self._actions)
            return TickResult(
                action, uncertainty, remaining, self._future is not None,
                self._last_sampling_latency, False, self._generation,
            )
