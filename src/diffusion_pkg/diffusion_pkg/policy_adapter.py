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

MODEL_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)
POLICY_MODES = ("baseline", "force_conditioned", "force_dreaming")
ACTION_QUEUE_KEY = "action"
ACTION_DIM = 6


def resolve_pretrained_model(path: str | Path) -> Path:
    """Resolve a local LeRobot policy directory without Hub fallback."""
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if directory.is_dir() and any(
            (directory / filename).is_file() for filename in MODEL_FILENAMES
        ):
            return directory
    raise FileNotFoundError(
        f"No local LeRobot pretrained policy under {candidate}; "
        f"expected one of {MODEL_FILENAMES}"
    )


@dataclass(frozen=True)
class ChunkResult:
    actions: np.ndarray
    uncertainty: np.ndarray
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
    """Double-buffered online LeRobot Diffusion Policy adapter.

    The ROS executor stores the newest observation, polls the worker, and pops
    CPU NumPy actions. One worker owns all policy/preprocessor/postprocessor
    calls and CUDA work. It invokes LeRobot's public ``select_action`` entry
    point once per generated chunk. That call appends the current observation,
    maintains ``n_obs_steps``, runs DDIM when the internal action queue is empty,
    and returns the first action. The adapter then drains the already-generated
    remaining actions from LeRobot's internal action deque without adding fake
    duplicate observations.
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

        checkpoint_list = list(checkpoints)
        if not checkpoint_list:
            raise ValueError("At least one checkpoint is required")
        if policy_mode not in POLICY_MODES:
            raise ValueError(f"policy_mode must be one of {POLICY_MODES}")

        self.policy_mode = policy_mode
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")

        self.items: list[tuple[Any, Any, Any, Path]] = []
        for raw_path in checkpoint_list:
            checkpoint = resolve_pretrained_model(raw_path)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config, checkpoint
            )
            policy.reset()
            self.items.append((policy, preprocessor, postprocessor, checkpoint))

        state_dims = {self._state_dim(item[0]) for item in self.items}
        action_dims = {self._action_dim(item[0]) for item in self.items}
        action_steps = {int(item[0].config.n_action_steps) for item in self.items}
        observation_steps = {int(item[0].config.n_obs_steps) for item in self.items}
        inference_steps = {
            int(item[0].config.num_inference_steps) for item in self.items
        }
        image_keys = {
            tuple(str(key) for key in item[0].config.image_features)
            for item in self.items
        }

        expected_state_dim = 6 if policy_mode == "baseline" else 12
        if state_dims != {expected_state_dim}:
            raise ValueError(
                f"mode={policy_mode} requires state [{expected_state_dim}], "
                f"checkpoints use {sorted(state_dims)}"
            )
        if action_dims != {ACTION_DIM}:
            raise ValueError(
                f"UR deployment requires {ACTION_DIM} actions; "
                f"checkpoints use {sorted(action_dims)}"
            )
        for name, values in {
            "n_action_steps": action_steps,
            "n_obs_steps": observation_steps,
            "num_inference_steps": inference_steps,
            "image_features": image_keys,
        }.items():
            if len(values) != 1:
                raise ValueError(
                    f"Ensemble checkpoints disagree on {name}: {sorted(values)}"
                )

        self.n_action_steps = action_steps.pop()
        self.n_obs_steps = observation_steps.pop()
        self.num_inference_steps = inference_steps.pop()
        self.image_keys = image_keys.pop()
        if not 1 <= int(prefetch_remaining) < self.n_action_steps:
            raise ValueError(
                "prefetch_remaining must be in [1, n_action_steps - 1]"
            )
        self.prefetch_remaining = int(prefetch_remaining)

        self._latest_frame: dict[str, torch.Tensor] | None = None
        self._actions: deque[np.ndarray] = deque()
        self._uncertainties: deque[np.ndarray] = deque()
        self._pending: ChunkResult | None = None
        self._future: Future[ChunkResult] | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dp-gpu"
        )
        self._lock = RLock()
        self._generation = 0
        self._last_sampling_latency: float | None = None
        self._closed = False
        self._has_executed_action = False
        self._cuda_stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )

    @staticmethod
    def _feature_dim(policy: Any, collection_name: str, feature_name: str) -> int:
        collection = getattr(policy.config, collection_name)
        feature = collection.get(feature_name)
        if feature is None:
            raise ValueError(f"Checkpoint lacks {feature_name}")
        shape = tuple(int(value) for value in feature.shape)
        if len(shape) != 1:
            raise ValueError(f"{feature_name} must be one-dimensional; got {shape}")
        return shape[0]

    @classmethod
    def _state_dim(cls, policy: Any) -> int:
        return cls._feature_dim(policy, "input_features", "observation.state")

    @classmethod
    def _action_dim(cls, policy: Any) -> int:
        return cls._feature_dim(policy, "output_features", "action")

    @property
    def expected_state_dim(self) -> int:
        return self._state_dim(self.items[0][0])

    @property
    def ensemble_size(self) -> int:
        return len(self.items)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            future = self._future
        if future is not None:
            future.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def reset(self) -> None:
        """Invalidate pending work and clear policy observation/action queues."""
        with self._lock:
            self._generation += 1
            self._latest_frame = None
            self._actions.clear()
            self._uncertainties.clear()
            self._pending = None
            self._has_executed_action = False
            if self._future is not None:
                self._future.cancel()
            self._future = None
            self._last_sampling_latency = None
            for policy, _, _, _ in self.items:
                policy.reset()

    def _frame(self, observation: ObservationSnapshot) -> dict[str, torch.Tensor]:
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.expected_state_dim,) or not np.isfinite(state).all():
            raise RuntimeError(
                f"Observation state {state.shape} does not match "
                f"({self.expected_state_dim},) or contains non-finite values"
            )

        left = np.asarray(observation.left_rgb)
        right = np.asarray(observation.right_rgb)
        for name, image in (("left", left), ("right", right)):
            if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
                raise RuntimeError(f"Invalid {name} RGB image shape: {image.shape}")

        frame = {
            "observation.state": torch.from_numpy(state.copy()).unsqueeze(0),
            "observation.images.left": (
                torch.from_numpy(np.ascontiguousarray(left).copy())
                .permute(2, 0, 1)
                .contiguous()
                .float()
                .div_(255.0)
                .unsqueeze(0)
            ),
            "observation.images.right": (
                torch.from_numpy(np.ascontiguousarray(right).copy())
                .permute(2, 0, 1)
                .contiguous()
                .float()
                .div_(255.0)
                .unsqueeze(0)
            ),
        }
        missing = [key for key in self.image_keys if key not in frame]
        if missing:
            raise RuntimeError(
                f"Checkpoint expects unavailable image features: {missing}; "
                f"adapter provides {sorted(frame)}"
            )
        return frame

    @staticmethod
    def _to_action_vector(action: Any) -> np.ndarray:
        vector = (
            torch.as_tensor(action)
            .reshape(-1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
        if vector.shape != (ACTION_DIM,) or not np.isfinite(vector).all():
            raise RuntimeError(f"Invalid diffusion action: {vector.shape}")
        return vector.copy()

    @staticmethod
    def _drain_member_chunk(
        policy: Any,
        first_action: Any,
        postprocessor: Any,
        n_action_steps: int,
    ) -> np.ndarray:
        actions = [AsyncDiffusionPolicyAdapter._to_action_vector(first_action)]
        queues = getattr(policy, "_queues", None)
        if not isinstance(queues, dict) or ACTION_QUEUE_KEY not in queues:
            raise RuntimeError(
                "Loaded LeRobot DiffusionPolicy does not expose the expected "
                "internal action queue after select_action()"
            )
        action_queue = queues[ACTION_QUEUE_KEY]
        needed = n_action_steps - 1
        if len(action_queue) < needed:
            raise RuntimeError(
                f"LeRobot action queue contains {len(action_queue)} remaining "
                f"actions; expected at least {needed}"
            )
        for _ in range(needed):
            queued_action = action_queue.popleft()
            actions.append(
                AsyncDiffusionPolicyAdapter._to_action_vector(
                    postprocessor(queued_action)
                )
            )
        chunk = np.stack(actions, axis=0)
        if chunk.shape != (n_action_steps, ACTION_DIM):
            raise RuntimeError(f"Invalid member chunk shape: {chunk.shape}")
        return chunk

    def _sample_worker(
        self,
        frame: dict[str, torch.Tensor],
        source_stamp_ns: int,
        generation: int,
    ) -> ChunkResult:
        started = perf_counter()
        member_chunks: list[np.ndarray] = []
        stream_context = (
            torch.cuda.stream(self._cuda_stream)
            if self._cuda_stream is not None
            else torch.no_grad()
        )

        with torch.inference_mode(), stream_context:
            for policy, preprocessor, postprocessor, _ in self.items:
                local = {
                    key: value.clone() if torch.is_tensor(value) else value
                    for key, value in frame.items()
                }
                processed = preprocessor(local)
                processed = {
                    key: (
                        value.to(self.device, non_blocking=True)
                        if torch.is_tensor(value)
                        else value
                    )
                    for key, value in processed.items()
                }

                # This is the supported online entry point. It consolidates
                # camera keys, appends the observation to LeRobot's history,
                # generates a DDIM chunk when the action queue is empty, and
                # returns the first post-normalized action.
                first_raw = policy.select_action(processed)
                first_action = postprocessor(first_raw)
                member_chunks.append(
                    self._drain_member_chunk(
                        policy,
                        first_action,
                        postprocessor,
                        self.n_action_steps,
                    )
                )

            if self._cuda_stream is not None:
                self._cuda_stream.synchronize()

        stacked = np.stack(member_chunks, axis=0)
        mean = stacked.mean(axis=0)
        uncertainty = (
            stacked.std(axis=0, ddof=1)
            if len(member_chunks) > 1
            else np.zeros_like(mean)
        )
        expected_shape = (self.n_action_steps, ACTION_DIM)
        if mean.shape != expected_shape or uncertainty.shape != expected_shape:
            raise RuntimeError(
                f"Invalid ensemble chunk shapes: {mean.shape}, {uncertainty.shape}"
            )
        if not np.isfinite(mean).all() or not np.isfinite(uncertainty).all():
            raise RuntimeError("Non-finite diffusion chunk")
        return ChunkResult(
            actions=mean,
            uncertainty=uncertainty,
            sampling_latency_sec=perf_counter() - started,
            source_stamp_ns=source_stamp_ns,
            generation=generation,
        )

    def _submit_locked(self, source_stamp_ns: int) -> None:
        if self._closed or self._future is not None or self._pending is not None:
            return
        if self._latest_frame is None:
            raise RuntimeError("Cannot submit diffusion sampling without an observation")
        frame = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in self._latest_frame.items()
        }
        generation = self._generation
        self._future = self._executor.submit(
            self._sample_worker, frame, source_stamp_ns, generation
        )

    def _poll_locked(self) -> None:
        if self._future is None or not self._future.done():
            return
        future = self._future
        self._future = None
        result = future.result()
        if result.generation == self._generation:
            self._pending = result
            self._last_sampling_latency = result.sampling_latency_sec

    def tick(self, observation: ObservationSnapshot) -> TickResult:
        with self._lock:
            if self._closed:
                raise RuntimeError("Diffusion adapter is closed")
            self._latest_frame = self._frame(observation)
            self._poll_locked()

            if not self._actions and self._pending is not None:
                self._actions.extend(row.copy() for row in self._pending.actions)
                self._uncertainties.extend(
                    row.copy() for row in self._pending.uncertainty
                )
                self._pending = None

            if not self._actions:
                self._submit_locked(observation.stamp_ns)
                return TickResult(
                    action=None,
                    uncertainty=None,
                    remaining=0,
                    worker_running=self._future is not None,
                    sampling_latency_sec=self._last_sampling_latency,
                    handoff_missed=self._has_executed_action,
                    generation=self._generation,
                )

            if len(self._actions) <= self.prefetch_remaining:
                self._submit_locked(observation.stamp_ns)

            action = self._actions.popleft()
            uncertainty = self._uncertainties.popleft()
            self._has_executed_action = True
            return TickResult(
                action=action,
                uncertainty=uncertainty,
                remaining=len(self._actions),
                worker_running=self._future is not None,
                sampling_latency_sec=self._last_sampling_latency,
                handoff_missed=False,
                generation=self._generation,
            )
