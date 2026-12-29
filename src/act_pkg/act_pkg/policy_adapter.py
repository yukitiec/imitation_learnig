"""Asynchronous LeRobot v0.4.x ACT inference adapter with AsyncDP scheduling.

Architecture contract:
  - A single dedicated worker thread owns all PyTorch/CUDA policy calls.
  - A dummy warmup pass runs once during ``__init__()`` so the first live tick
    does not stall on cuDNN kernel compilation.
  - Saved LeRobot preprocessors and postprocessors are applied **exactly once** per
    checkpoint for both the initial action and every queued chunk step.
  - Temporal ensembling checkpoints are rejected because AsyncDP handles smoothing
    via timestamp-aligned smoothstep transitions.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import RLock
from time import monotonic_ns, perf_counter
from typing import Any

import numpy as np
import torch

from .async_core import ACTION_DOF, ActionPlan, ActionScheduler
from .optflow import VALID_IMAGE_METHODS

WEIGHT_FILENAMES = ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")

IMAGE_FEATURE_TO_ATTR: dict[str, str] = {
    "observation.images.left": "left_rgb",
    "observation.images.right": "right_rgb",
    "observation.images.left_flow": "left_flow",
    "observation.images.right_flow": "right_flow",
}
IMAGE_ATTRS = IMAGE_FEATURE_TO_ATTR

LATENCY_HISTORY_WINDOW = 64


def resolve_checkpoint(value: str | Path) -> Path:
    """Resolve a checkpoint root or ``pretrained_model`` subdirectory."""
    root = Path(value).expanduser().resolve()
    for candidate in (root, root / "pretrained_model"):
        if candidate.is_dir() and any((candidate / name).is_file() for name in WEIGHT_FILENAMES):
            return candidate
    raise FileNotFoundError(f"ACT checkpoint weights not found under: {value}")


def extract_action_tensor(postprocessed: Any) -> torch.Tensor:
    """Unwrap a LeRobot postprocessor output into a raw torch.Tensor."""
    if isinstance(postprocessed, dict):
        if "action" not in postprocessed:
            raise RuntimeError(f"Postprocessor dict missing 'action' key: {list(postprocessed)}")
        postprocessed = postprocessed["action"]
    return torch.as_tensor(postprocessed)


class AsyncACTPolicyAdapter:
    """Single-worker GPU ACT inference coupled with monotonic AsyncDP scheduling."""

    def __init__(
        self,
        checkpoints: Sequence[str | Path],
        *,
        device: str = "cuda",
        prefetch_remaining: int = 0,
        image_processing_method: str = "none",
        action_rate_hz: float = 60.0,
        maximum_plan_age_sec: float = 0.25,
        expected_sampling_latency_sec: float = 0.08,
        prefetch_margin_sec: float = 0.02,
        blend_steps: int = 3,
        max_transition_jump: float = 0.5,
        expected_state_dim: int | None = None,
        warmup_on_init: bool = True,
    ) -> None:
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        if not checkpoints:
            raise ValueError("At least one ACT checkpoint path is required")

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")

        mode = str(image_processing_method).lower()
        if mode not in VALID_IMAGE_METHODS:
            raise ValueError(
                f"image_processing_method must be one of {VALID_IMAGE_METHODS}, got {mode!r}"
            )
        self.image_processing_method = mode

        self.items: list[tuple[Any, Any, Any]] = []
        for path in checkpoints:
            ckpt_dir = resolve_checkpoint(path)
            policy = ACTPolicy.from_pretrained(ckpt_dir).to(self.device).eval()
            if getattr(policy.config, "temporal_ensemble_coeff", None) is not None:
                raise ValueError(
                    f"AsyncACT requires temporal_ensemble_coeff=None (checkpoint: {ckpt_dir})"
                )
            preprocessor, postprocessor = make_pre_post_processors(policy.config, ckpt_dir)
            policy.reset()
            self.items.append((policy, preprocessor, postprocessor))

        primary_cfg = self.items[0][0].config
        self.n_action_steps: int = int(primary_cfg.n_action_steps)
        self.expected_state_dim: int = int(primary_cfg.input_features["observation.state"].shape[0])
        self.image_keys: tuple[str, ...] = tuple(primary_cfg.image_features)
        self.expected_image_shapes: dict[str, tuple[int, int, int]] = {
            key: tuple(int(dim) for dim in primary_cfg.input_features[key].shape)
            for key in self.image_keys
        }

        expected_image_keys = {"observation.images.left", "observation.images.right"}
        if mode == "dis":
            expected_image_keys.update(
                {"observation.images.left_flow", "observation.images.right_flow"}
            )
        if set(self.image_keys) != expected_image_keys:
            raise ValueError(
                f"Checkpoint image features {sorted(self.image_keys)} do not match "
                f"image_processing_method={mode!r} (expected {sorted(expected_image_keys)})"
            )

        if expected_state_dim is not None and self.expected_state_dim != expected_state_dim:
            raise ValueError(
                f"Expected {expected_state_dim}D observation.state, "
                f"but checkpoint expects {self.expected_state_dim}D"
            )

        if not 0 <= int(prefetch_remaining) < self.n_action_steps:
            raise ValueError(
                f"prefetch_remaining ({prefetch_remaining}) must be in [0, {self.n_action_steps})"
            )

        for idx, (policy, _, _) in enumerate(self.items[1:], start=1):
            cfg = policy.config
            if (
                int(cfg.n_action_steps) != self.n_action_steps
                or tuple(cfg.image_features) != self.image_keys
                or int(cfg.input_features["observation.state"].shape[0]) != self.expected_state_dim
            ):
                raise ValueError(f"Ensemble checkpoint #{idx} metadata disagrees with checkpoint #0")

        self.prefetch_remaining = int(prefetch_remaining)
        self.estimated_latency = float(expected_sampling_latency_sec)
        self.prefetch_margin_sec = float(prefetch_margin_sec)
        self.maximum_plan_age_ns = round(float(maximum_plan_age_sec) * 1.0e9)
        self.scheduler = ActionScheduler(
            action_rate_hz,
            maximum_plan_age_sec,
            blend_steps=blend_steps,
            max_transition_jump=max_transition_jump,
        )

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="act-gpu")
        self._lock = RLock()
        self._future: Future[ActionPlan] | None = None
        self._generation: int = 0
        self._latest: tuple[dict[str, torch.Tensor], int, tuple[int, int]] | None = None
        self._last_sensor_key: tuple[int, int] | None = None
        self._last_submitted_key: tuple[int, int] | None = None
        self._latencies: list[float] = []
        self._last_raw_norm: float = 0.0
        self._closed: bool = False

        if warmup_on_init:
            self._run_warmup()

    def _run_warmup(self) -> None:
        """Run one dummy inference pass on the worker thread to warm CUDA/cuDNN kernels."""
        dummy_frame: dict[str, torch.Tensor] = {
            "observation.state": torch.zeros((1, self.expected_state_dim), dtype=torch.float32)
        }
        for key, (c, h, w) in self.expected_image_shapes.items():
            dummy_frame[key] = torch.zeros((1, c, h, w), dtype=torch.float32)

        future = self._pool.submit(self._sample_chunk, dummy_frame, 0, -1)
        future.result()
        for policy, _, _ in self.items:
            policy.reset()

    def _build_model_frame(self, observation: Any) -> dict[str, torch.Tensor]:
        """Convert an ObservationSnapshot into unnormalized CPU tensors matching LeRobot format."""
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.expected_state_dim,) or not np.isfinite(state).all():
            raise ValueError(
                f"Invalid observation.state: expected finite ({self.expected_state_dim},), "
                f"got shape={state.shape}"
            )

        frame: dict[str, torch.Tensor] = {
            "observation.state": torch.from_numpy(state.copy()).unsqueeze(0)
        }

        for key in self.image_keys:
            attr_name = IMAGE_FEATURE_TO_ATTR[key]
            image = getattr(observation, attr_name, None)
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[-1] != 3
            ):
                raise ValueError(f"Missing or invalid uint8 HWC image for feature {key!r}")

            expected_c, expected_h, expected_w = self.expected_image_shapes[key]
            if (image.shape[0], image.shape[1]) != (expected_h, expected_w) or expected_c != 3:
                raise ValueError(
                    f"Image spatial size mismatch for {key!r}: got HxW={image.shape[:2]}, "
                    f"checkpoint expects {(expected_h, expected_w)}"
                )

            frame[key] = (
                torch.from_numpy(np.ascontiguousarray(image).copy())
                .permute(2, 0, 1)
                .to(dtype=torch.float32)
                .div_(255.0)
                .unsqueeze(0)
            )

        return frame

    @staticmethod
    def _to_physical_action(postprocessed: Any) -> np.ndarray:
        """Validate and extract a finite 6D physical joint-velocity vector [rad/s]."""
        tensor = extract_action_tensor(postprocessed)
        vector = tensor.detach().cpu().numpy().reshape(-1).astype(np.float64)
        if vector.shape != (ACTION_DOF,) or not np.isfinite(vector).all():
            raise RuntimeError(
                f"Postprocessed ACT action invalid: shape={vector.shape}, "
                f"finite={np.isfinite(vector).all()}"
            )
        return vector.copy()

    def _sample_chunk(
        self,
        frame: dict[str, torch.Tensor],
        source_ns: int,
        generation: int,
    ) -> ActionPlan:
        """Worker-thread inference: run ensemble forward passes and unnormalize full chunks."""
        started = perf_counter()
        ensemble_chunks: list[np.ndarray] = []
        raw_norms: list[float] = []

        with torch.inference_mode():
            for policy, preprocessor, postprocessor in self.items:
                policy.reset()

                cloned_inputs = {key: tensor.clone() for key, tensor in frame.items()}
                processed = preprocessor(cloned_inputs)
                processed = {
                    key: value.to(self.device) if torch.is_tensor(value) else value
                    for key, value in processed.items()
                }
                for key, value in processed.items():
                    if torch.is_tensor(value) and not torch.isfinite(value).all():
                        raise RuntimeError(f"Non-finite value produced by preprocessor for {key!r}")

                first_raw_action = policy.select_action(processed)
                queue = getattr(policy, "_action_queue", None)
                if not isinstance(queue, deque) or len(queue) != self.n_action_steps - 1:
                    raise RuntimeError(
                        f"Incompatible ACT v0.4.x _action_queue contract: "
                        f"expected {self.n_action_steps - 1} queued actions, "
                        f"found {len(queue) if isinstance(queue, deque) else type(queue)}"
                    )

                raw_norms.append(float(torch.linalg.vector_norm(first_raw_action).item()))

                # Apply saved postprocessor exactly once to every step in the chunk.
                chunk_actions = [self._to_physical_action(postprocessor(first_raw_action))]
                for _ in range(self.n_action_steps - 1):
                    queued_raw_action = queue.popleft()
                    chunk_actions.append(self._to_physical_action(postprocessor(queued_raw_action)))

                ensemble_chunks.append(np.stack(chunk_actions, axis=0))

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        elapsed_sec = perf_counter() - started
        stacked = np.stack(ensemble_chunks, axis=0)
        mean_actions = stacked.mean(axis=0)
        std_actions = (
            stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros_like(mean_actions)
        )
        return ActionPlan(
            source_ns=source_ns,
            actions=mean_actions,
            uncertainty=std_actions,
            sampling_latency_sec=elapsed_sec,
            generation=generation,
            raw_action_l2_norm=float(np.mean(raw_norms)),
        )

    def _current_latency_estimate_sec(self) -> float:
        """Estimate T_inf^95 from recent measurements, or fall back to configured prior."""
        if not self._latencies:
            return self.estimated_latency
        return float(np.percentile(self._latencies, 95))

    def tick(self, observation: Any = None, *, now_ns: int | None = None) -> dict[str, Any]:
        """Advance scheduler by one control tick and manage background inference."""
        explicit_clock = now_ns is not None
        current_ns = monotonic_ns() if now_ns is None else int(now_ns)

        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncACTPolicyAdapter has been closed")

            if observation is not None:
                sensor_key = (
                    int(getattr(observation, "image_stamp_ns", observation.stamp_ns)),
                    int(getattr(observation, "state_stamp_ns", observation.stamp_ns)),
                )
                if sensor_key != self._last_sensor_key:
                    obs_receipt_ns = getattr(observation, "receipt_ns", None)
                    if explicit_clock or obs_receipt_ns is None:
                        anchor_ns = current_ns
                    else:
                        anchor_ns = min(int(obs_receipt_ns), current_ns)
                    self._latest = (
                        self._build_model_frame(observation),
                        anchor_ns,
                        sensor_key,
                    )
                    self._last_sensor_key = sensor_key

            # Collect completed background inference if ready.
            last_latency_sec = self._latencies[-1] if self._latencies else 0.0
            if self._future is not None and self._future.done():
                completed_future = self._future
                self._future = None
                try:
                    plan = completed_future.result()
                except Exception:
                    self._last_submitted_key = None
                    raise
                if plan.generation == self._generation:
                    self.scheduler.offer(plan)
                    self._latencies = (
                        self._latencies + [plan.sampling_latency_sec]
                    )[-LATENCY_HISTORY_WINDOW:]
                    last_latency_sec = plan.sampling_latency_sec
                    self._last_raw_norm = plan.raw_action_l2_norm

            # Publish action for the current control slot.
            result = self.scheduler.pop(current_ns)

            # Dispatch latency-aware asynchronous prefetch when needed.
            latency_p95_sec = self._current_latency_estimate_sec()
            effective_prefetch = self.scheduler.effective_prefetch_threshold(
                self.prefetch_remaining, latency_p95_sec, self.prefetch_margin_sec
            )
            if (
                self._latest is not None
                and self._future is None
                and self.scheduler.should_prefetch(
                    current_ns,
                    self.prefetch_remaining,
                    latency_p95_sec,
                    self.prefetch_margin_sec,
                )
            ):
                frame, anchor_ns, sensor_key = self._latest
                obs_not_expired = (current_ns - anchor_ns) < self.maximum_plan_age_ns
                # Always allow recovery submission if no active plan exists, even before
                # the next camera frame arrives, as long as the cached observation is fresh.
                should_submit = (
                    sensor_key != self._last_submitted_key
                    or (self.scheduler.active is None and obs_not_expired)
                )
                if should_submit and obs_not_expired:
                    self._last_submitted_key = sensor_key
                    self._future = self._pool.submit(
                        self._sample_chunk, frame, anchor_ns, self._generation
                    )

            phys_norm = (
                float(np.linalg.norm(result["action"])) if result["action"] is not None else 0.0
            )
            return {
                **result,
                "worker_running": self._future is not None,
                "sampling_latency_sec": latency_p95_sec,
                "last_sampling_latency_sec": last_latency_sec,
                "effective_prefetch_threshold": effective_prefetch,
                "raw_action_l2_norm": self._last_raw_norm,
                "physical_action_l2_norm": phys_norm,
                "total_discarded": self.scheduler.total_discarded,
                "rejected_jumps": self.scheduler.rejected_jumps,
                "handoffs": self.scheduler.handoffs,
                "generation": self._generation,
            }

    def reset(self) -> None:
        """Drain any active worker job, invalidate stale plans, and reset scheduler/policies."""
        with self._lock:
            if self._future is not None:
                try:
                    self._future.result()
                except Exception:
                    pass
                self._future = None
            self._generation += 1
            self.scheduler.reset()
            self._latest = None
            self._last_sensor_key = None
            self._last_submitted_key = None
            self._latencies.clear()
            self._last_raw_norm = 0.0
            for policy, _, _ in self.items:
                policy.reset()

    def close(self) -> None:
        """Prevent new ticks and cleanly shut down the GPU worker thread."""
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)


ACTPolicyAdapter = AsyncACTPolicyAdapter