"""Asynchronous LeRobot v0.4.x ACT inference adapter (parity with AsyncDP/AsyncFlow).

Architecture contract:
  - Compact ``uint8`` (1, 3, H, W) visual frames are stored in CPU
    ``ObservationHistory`` on the 60 Hz timer thread; ``uint8 -> float32 / 255.0``
    scaling executes on the GPU inside the dedicated worker thread (with automatic
    worker-CPU fallback if a saved preprocessor requires CPU tensors).
  - Saved LeRobot ``preprocessor`` and ``postprocessor`` run strictly in ``float32``
    and are applied **exactly once** per checkpoint (zero double normalization).
  - CUDA AMP accelerates the ResNet18 + Transformer ACT forward pass
    (``bfloat16`` on Ampere+, ``float16`` otherwise), with startup warmup and
    automatic ``float32`` fallback on unsupported ops or non-finite outputs.
  - Switchable full-horizon storage (``plan_action_steps == 0`` stores the full
    ``chunk_size`` prediction via ``predict_action_chunk``) while anchoring
    latency-aware prefetching to ``nominal_action_steps`` via Eq. (7)-(9).
  - Plans exceeding ``maximum_sampling_latency_sec`` are dropped while still
    updating the 64-sample P95 latency estimator.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from math import isfinite
from pathlib import Path
from threading import RLock
from time import monotonic_ns, perf_counter
from typing import Any, Callable

import numpy as np
import torch

from .async_core import ACTION_DOF, ActionPlan, ActionScheduler, ObservationHistory, TimedObservation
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


def resolve_amp_dtype(device: torch.device, amp_dtype: str) -> torch.dtype | None:
    """Resolve AMP dtype string (``auto``, ``bfloat16``, ``float16``) for CUDA."""
    if device.type != "cuda":
        return None
    normalized = str(amp_dtype).strip().lower()
    if normalized == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if normalized in ("bfloat16", "bf16"):
        return torch.bfloat16
    if normalized in ("float16", "fp16"):
        return torch.float16
    raise ValueError(
        f"Unsupported amp_dtype {amp_dtype!r}; expected 'auto', 'bfloat16', or 'float16'"
    )


def extract_action_tensor(postprocessed: Any) -> torch.Tensor:
    """Unwrap a LeRobot postprocessor output into a raw torch.Tensor."""
    if isinstance(postprocessed, dict):
        if "action" not in postprocessed:
            raise RuntimeError(f"Postprocessor dict missing 'action' key: {list(postprocessed)}")
        postprocessed = postprocessed["action"]
    return torch.as_tensor(postprocessed)


class AsyncACTPolicyAdapter:
    """Single-worker GPU ACT inference coupled with AsyncDP/AsyncFlow scheduling."""

    def __init__(
        self,
        checkpoints: Sequence[str | Path],
        *,
        device: str = "cuda",
        prefetch_remaining: int = 2,
        image_processing_method: str = "none",
        action_rate_hz: float = 60.0,
        maximum_plan_age_sec: float = 0.60,
        maximum_sampling_latency_sec: float = 0.15,
        expected_sampling_latency_sec: float = 0.02,
        prefetch_margin_sec: float = 0.02,
        blend_steps: int = 3,
        max_transition_jump: float = 0.5,
        plan_action_steps: int = 0,
        nominal_action_steps: int = 0,
        use_amp: bool = True,
        amp_dtype: str = "auto",
        warmup_iters: int = 3,
        maximum_observation_gap_sec: float | None = None,
        expected_state_dim: int | None = None,
        warmup_on_init: bool | None = None,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        if not checkpoints:
            raise ValueError("At least one ACT checkpoint path is required")

        self._log = logger or (lambda msg: print(f"[AsyncACT] {msg}", flush=True))

        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA device is unavailable")
            torch.backends.cudnn.benchmark = True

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
        self.checkpoint_n_action_steps: int = int(primary_cfg.n_action_steps)
        self.horizon: int = int(getattr(primary_cfg, "chunk_size", self.checkpoint_n_action_steps))
        self.max_plan_action_steps: int = self.horizon
        self.expected_state_dim: int = int(primary_cfg.input_features["observation.state"].shape[0])
        self.image_keys: tuple[str, ...] = tuple(primary_cfg.image_features)
        self.expected_image_shapes: dict[str, tuple[int, int, int]] = {
            key: tuple(int(dim) for dim in primary_cfg.input_features[key].shape)
            for key in self.image_keys
        }

        self._validate_and_configure_contract(
            mode=mode,
            expected_state_dim=expected_state_dim,
            prefetch_remaining=prefetch_remaining,
            plan_action_steps=plan_action_steps,
            nominal_action_steps=nominal_action_steps,
            maximum_sampling_latency_sec=maximum_sampling_latency_sec,
            maximum_plan_age_sec=maximum_plan_age_sec,
            expected_sampling_latency_sec=expected_sampling_latency_sec,
            prefetch_margin_sec=prefetch_margin_sec,
        )

        self._amp_dtype = resolve_amp_dtype(self.device, amp_dtype) if use_amp else None
        self._amp_enabled = bool(use_amp and self._amp_dtype is not None)
        self._gpu_preprocess_inputs = self.device.type == "cuda"
        self._batched_postprocess: bool | None = None

        effective_warmup = 0 if warmup_on_init is False else max(0, int(warmup_iters))
        self.warmup_iters = effective_warmup

        min_gap_sec = 3.5 / float(action_rate_hz)
        obs_gap_sec = (
            max(min_gap_sec, float(maximum_observation_gap_sec))
            if maximum_observation_gap_sec is not None
            else max(min_gap_sec, 0.10)
        )
        self.history = ObservationHistory(steps=1, max_gap_ns=round(obs_gap_sec * 1.0e9))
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
        self._last_sensor_key: tuple[int, int] | None = None
        self._last_submitted_key: tuple[int, int] | None = None
        self._latencies: list[float] = []
        self._dropped_overrun_plans: int = 0
        self._last_sampling_overrun: bool = False
        self._last_raw_norm: float = 0.0
        self._closed: bool = False

        if self.warmup_iters > 0:
            self._warmup()

    def _validate_and_configure_contract(
        self,
        *,
        mode: str,
        expected_state_dim: int | None,
        prefetch_remaining: int,
        plan_action_steps: int,
        nominal_action_steps: int,
        maximum_sampling_latency_sec: float,
        maximum_plan_age_sec: float,
        expected_sampling_latency_sec: float,
        prefetch_margin_sec: float,
    ) -> None:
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

        for idx, (policy, _, _) in enumerate(self.items[1:], start=1):
            cfg = policy.config
            cfg_horizon = int(getattr(cfg, "chunk_size", cfg.n_action_steps))
            if (
                int(cfg.n_action_steps) != self.checkpoint_n_action_steps
                or cfg_horizon != self.horizon
                or tuple(cfg.image_features) != self.image_keys
                or int(cfg.input_features["observation.state"].shape[0]) != self.expected_state_dim
            ):
                raise ValueError(f"Ensemble checkpoint #{idx} metadata disagrees with checkpoint #0")

        req_nominal = int(nominal_action_steps)
        if req_nominal == 0:
            self.nominal_action_steps = self.checkpoint_n_action_steps
        elif 1 <= req_nominal <= self.max_plan_action_steps:
            self.nominal_action_steps = req_nominal
        else:
            raise ValueError(
                f"nominal_action_steps must be 0 (checkpoint={self.checkpoint_n_action_steps}) "
                f"or in [1, {self.max_plan_action_steps}], got {req_nominal}"
            )

        req_plan = int(plan_action_steps)
        if req_plan == 0:
            self.plan_action_steps = self.max_plan_action_steps
        elif self.nominal_action_steps <= req_plan <= self.max_plan_action_steps:
            self.plan_action_steps = req_plan
        else:
            raise ValueError(
                f"plan_action_steps must be 0 (full horizon={self.max_plan_action_steps}) "
                f"or in [{self.nominal_action_steps}, {self.max_plan_action_steps}], "
                f"got {req_plan}"
            )

        # Verify predict_action_chunk availability when requesting beyond checkpoint n_action_steps.
        if self.plan_action_steps > self.checkpoint_n_action_steps:
            for idx, (policy, _, _) in enumerate(self.items):
                if not hasattr(policy, "predict_action_chunk"):
                    raise RuntimeError(
                        f"Checkpoint #{idx} lacks predict_action_chunk(), required when "
                        f"plan_action_steps ({self.plan_action_steps}) > "
                        f"checkpoint n_action_steps ({self.checkpoint_n_action_steps})"
                    )

        # Preserve legacy attribute name for compatibility.
        self.n_action_steps = self.plan_action_steps

        prefetch = int(prefetch_remaining)
        if not (0 <= prefetch < self.nominal_action_steps):
            raise ValueError(
                f"prefetch_remaining ({prefetch}) must be in [0, {self.nominal_action_steps})"
            )
        self.prefetch_remaining = prefetch

        for name, val in (
            ("maximum_sampling_latency_sec", maximum_sampling_latency_sec),
            ("maximum_plan_age_sec", maximum_plan_age_sec),
            ("expected_sampling_latency_sec", expected_sampling_latency_sec),
        ):
            if not isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {val}")
        if not isfinite(prefetch_margin_sec) or prefetch_margin_sec < 0.0:
            raise ValueError(
                f"prefetch_margin_sec must be finite and >= 0, got {prefetch_margin_sec}"
            )

        self.maximum_sampling_latency_sec = float(maximum_sampling_latency_sec)
        self.maximum_plan_age_sec = float(maximum_plan_age_sec)
        self.maximum_plan_age_ns = round(self.maximum_plan_age_sec * 1.0e9)
        self.estimated_latency = float(expected_sampling_latency_sec)
        self.prefetch_margin_sec = float(prefetch_margin_sec)

        if self.maximum_plan_age_sec < self.maximum_sampling_latency_sec:
            self._log(
                f"WARNING: maximum_plan_age_sec ({self.maximum_plan_age_sec:.3f}s) < "
                f"maximum_sampling_latency_sec ({self.maximum_sampling_latency_sec:.3f}s)"
            )

    @property
    def amp_enabled(self) -> bool:
        return self._amp_enabled

    @property
    def amp_dtype_name(self) -> str:
        return str(self._amp_dtype).replace("torch.", "") if self._amp_enabled else "float32"

    def _build_synthetic_frame(self) -> dict[str, torch.Tensor]:
        frame: dict[str, torch.Tensor] = {
            "observation.state": torch.zeros((1, self.expected_state_dim), dtype=torch.float32)
        }
        for key, (c, h, w) in self.expected_image_shapes.items():
            frame[key] = torch.zeros((1, c, h, w), dtype=torch.uint8)
        return frame

    def _run_warmup_passes(self, dummy_frame: dict[str, torch.Tensor]) -> float:
        last_latency_sec = 0.0
        for _ in range(self.warmup_iters):
            plan = self._pool.submit(self._sample_chunk, dummy_frame, 0, -1).result()
            last_latency_sec = plan.sampling_latency_sec
        for policy, _, _ in self.items:
            policy.reset()
        return last_latency_sec

    def _warmup(self) -> None:
        """Warm CUDA/cuDNN kernels on the worker thread and verify GPU scaling & AMP stability."""
        dummy_frame = self._build_synthetic_frame()

        # First verify GPU-side uint8->float32 scaling compatibility with saved LeRobot preprocessors.
        try:
            last_latency = self._run_warmup_passes(dummy_frame)
        except Exception as exc:
            recovered = False
            if self._gpu_preprocess_inputs:
                self._log(
                    f"WARNING: GPU-side input scaling failed with saved preprocessor ({exc}); "
                    "falling back to worker-thread CPU scaling."
                )
                self._gpu_preprocess_inputs = False
                try:
                    last_latency = self._run_warmup_passes(dummy_frame)
                    recovered = True
                except Exception as exc2:
                    exc = exc2

            if not recovered:
                if not self._amp_enabled:
                    raise
                self._log(
                    f"WARNING: AMP ({self.amp_dtype_name}) failed during warmup ({exc}); "
                    "falling back to float32."
                )
                self._amp_enabled = False
                self._amp_dtype = None
                last_latency = self._run_warmup_passes(dummy_frame)

        self._log(
            f"Warmup complete ({self.warmup_iters} iters): "
            f"plan_action_steps={self.plan_action_steps}/{self.max_plan_action_steps} "
            f"(nominal={self.nominal_action_steps}, ckpt_n_action={self.checkpoint_n_action_steps}), "
            f"precision={self.amp_dtype_name}, gpu_img_scale={self._gpu_preprocess_inputs}, "
            f"batched_postprocess={self._batched_postprocess}, "
            f"last_pass={last_latency * 1000.0:.1f} ms"
        )

    def _build_model_frame(self, observation: Any) -> dict[str, torch.Tensor]:
        """Validate one snapshot and store compact CPU tensors (float32 state + uint8 CHW images)."""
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

            # Store compact contiguous uint8 (1, 3, H, W); float/255 scaling runs in GPU worker.
            frame[key] = (
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .clone(memory_format=torch.contiguous_format)
                .unsqueeze(0)
            )

        return frame

    def _prepare_worker_inputs(self, frame: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Convert compact uint8 images to float32 [0, 1] on GPU (or CPU worker fallback)."""
        non_blocking = self.device.type == "cuda"
        prepared: dict[str, torch.Tensor] = {}
        for key, tensor in frame.items():
            if key == "observation.state":
                if self._gpu_preprocess_inputs:
                    prepared[key] = tensor.to(
                        self.device, dtype=torch.float32, non_blocking=non_blocking
                    )
                else:
                    prepared[key] = tensor.clone()
            else:
                if self._gpu_preprocess_inputs:
                    prepared[key] = (
                        tensor.to(self.device, non_blocking=non_blocking)
                        .to(dtype=torch.float32)
                        .div_(255.0)
                    )
                else:
                    prepared[key] = tensor.to(dtype=torch.float32).div_(255.0)
        return prepared

    @staticmethod
    def _to_physical_vector(postprocessed: Any) -> np.ndarray:
        """Validate and extract one finite 6D physical joint-velocity vector [rad/s]."""
        tensor = extract_action_tensor(postprocessed)
        vector = tensor.detach().cpu().numpy().reshape(-1).astype(np.float64)
        if vector.shape != (ACTION_DOF,) or not np.isfinite(vector).all():
            raise RuntimeError(
                f"Postprocessed ACT action invalid: shape={vector.shape}, "
                f"finite={np.isfinite(vector).all()}"
            )
        return vector.copy()

    def _postprocess_chunk(
        self, postprocessor: Any, raw_chunk: torch.Tensor
    ) -> np.ndarray:
        """Apply LeRobot postprocessor exactly once in float32 over (1, N_plan, 6)."""
        raw_chunk_f32 = raw_chunk.to(dtype=torch.float32)

        if self._batched_postprocess is not False:
            try:
                out_tensor = extract_action_tensor(postprocessor(raw_chunk_f32))
                arr = out_tensor.detach().cpu().numpy()
                if arr.ndim == 3 and arr.shape[0] == 1:
                    arr = arr[0]
                if arr.shape == (self.plan_action_steps, ACTION_DOF) and np.isfinite(arr).all():
                    self._batched_postprocess = True
                    return arr.astype(np.float64, copy=True)
            except Exception:
                pass
            self._batched_postprocess = False

        steps = [
            self._to_physical_vector(postprocessor(raw_chunk_f32[:, idx, :]))
            for idx in range(self.plan_action_steps)
        ]
        return np.stack(steps, axis=0)

    def _predict_raw_chunk(
        self, policy: Any, processed: dict[str, Any]
    ) -> torch.Tensor:
        """Run one ACT forward pass (with optional CUDA AMP) returning float32 (1, N_plan, 6)."""
        enable_autocast = bool(
            self._amp_enabled and self._amp_dtype is not None and self.device.type == "cuda"
        )
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=self._amp_dtype)
            if enable_autocast
            else nullcontext()
        )

        if hasattr(policy, "predict_action_chunk"):
            with autocast_ctx:
                full_chunk = policy.predict_action_chunk(processed)
            if full_chunk.ndim != 3 or full_chunk.shape[0] != 1 or full_chunk.shape[2] != ACTION_DOF:
                raise RuntimeError(
                    f"Unexpected predict_action_chunk shape: {tuple(full_chunk.shape)}"
                )
            if full_chunk.shape[1] < self.plan_action_steps:
                raise RuntimeError(
                    f"predict_action_chunk returned {full_chunk.shape[1]} steps, "
                    f"need {self.plan_action_steps}"
                )
            raw_chunk = full_chunk[:, : self.plan_action_steps, :].float()
        else:
            # Legacy fallback when predict_action_chunk is unavailable.
            policy.reset()
            with autocast_ctx:
                first_raw = policy.select_action(processed)
            queue = getattr(policy, "_action_queue", None)
            if not isinstance(queue, deque) or len(queue) < self.plan_action_steps - 1:
                raise RuntimeError(
                    f"Incompatible ACT _action_queue contract: "
                    f"need {self.plan_action_steps - 1} queued actions"
                )
            seq = [first_raw.float()]
            for _ in range(self.plan_action_steps - 1):
                seq.append(queue.popleft().float())
            raw_chunk = torch.stack(seq, dim=1)

        if not bool(torch.isfinite(raw_chunk).all()):
            raise FloatingPointError("Non-finite raw ACT chunk predicted")
        return raw_chunk

    def _sample_chunk(
        self,
        frame: dict[str, torch.Tensor],
        source_ns: int,
        generation: int,
    ) -> ActionPlan:
        """Worker-thread GPU inference producing one physical ActionPlan."""
        started = perf_counter()
        ensemble_chunks: list[np.ndarray] = []
        raw_norms: list[float] = []

        with torch.inference_mode():
            base_inputs = self._prepare_worker_inputs(frame)

            for policy, preprocessor, postprocessor in self.items:
                member_inputs = {key: tensor.clone() for key, tensor in base_inputs.items()}
                processed = preprocessor(member_inputs)
                processed = {
                    key: value.to(self.device, non_blocking=(self.device.type == "cuda"))
                    if torch.is_tensor(value)
                    else value
                    for key, value in processed.items()
                }
                for key, value in processed.items():
                    if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
                        raise RuntimeError(
                            f"Non-finite value produced by preprocessor for {key!r}"
                        )

                raw_chunk = self._predict_raw_chunk(policy, processed)
                raw_norms.append(float(torch.linalg.vector_norm(raw_chunk[0, 0]).item()))
                physical_chunk = self._postprocess_chunk(postprocessor, raw_chunk)
                ensemble_chunks.append(physical_chunk)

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
        """Advance scheduler by one control tick and manage background GPU inference."""
        explicit_clock = now_ns is not None
        current_ns = monotonic_ns() if now_ns is None else int(now_ns)

        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncACTPolicyAdapter has been closed")

            # 1. Ingest new sensor snapshot into 1-step ObservationHistory (compact uint8).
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
                    self.history.append(
                        TimedObservation(
                            sensor_stamp_ns=int(observation.stamp_ns),
                            receipt_ns=anchor_ns,
                            features=self._build_model_frame(observation),
                        )
                    )
                    self._last_sensor_key = sensor_key

            # 2. Collect completed background plan (dropping stale overruns while updating P95).
            self._last_sampling_overrun = False
            if self._future is not None and self._future.done():
                completed_future, self._future = self._future, None
                try:
                    plan = completed_future.result()
                except Exception:
                    self._last_submitted_key = None
                    raise
                if plan.generation == self._generation:
                    self._latencies = (
                        self._latencies + [plan.sampling_latency_sec]
                    )[-LATENCY_HISTORY_WINDOW:]
                    if plan.sampling_latency_sec > self.maximum_sampling_latency_sec:
                        self._dropped_overrun_plans += 1
                        self._last_sampling_overrun = True
                    else:
                        self.scheduler.offer(plan)
                        self._last_raw_norm = plan.raw_action_l2_norm

            # 3. Pop current control slot's (possibly blended) action command.
            result = self.scheduler.pop(current_ns)

            # 4. Anchor latency-aware prefetching to nominal_action_steps [Eq. (7)-(9)].
            latency_p95_sec = self._current_latency_estimate_sec()
            nominal_effective_prefetch = self.scheduler.effective_prefetch_threshold(
                self.prefetch_remaining, latency_p95_sec, self.prefetch_margin_sec
            )
            extra_tail = self.plan_action_steps - self.nominal_action_steps
            scheduler_prefetch_threshold = nominal_effective_prefetch + extra_tail

            if (
                self.history.ready
                and self._future is None
                and self.scheduler.should_prefetch(
                    current_ns,
                    scheduler_prefetch_threshold,
                    latency_p95_sec,
                    self.prefetch_margin_sec,
                )
            ):
                latest = self.history.window()[-1]
                anchor_ns = latest.receipt_ns
                obs_not_expired = (current_ns - anchor_ns) < self.maximum_plan_age_ns
                should_submit = (
                    self._last_sensor_key != self._last_submitted_key
                    or (self.scheduler.active is None and obs_not_expired)
                )
                if should_submit and obs_not_expired:
                    self._last_submitted_key = self._last_sensor_key
                    self._future = self._pool.submit(
                        self._sample_chunk, latest.features, anchor_ns, self._generation
                    )

            phys_norm = (
                float(np.linalg.norm(result["action"])) if result["action"] is not None else 0.0
            )
            return {
                **result,
                "worker_running": self._future is not None,
                "sampling_latency_sec": latency_p95_sec,
                "last_sampling_latency_sec": (
                    self._latencies[-1] if self._latencies else self.estimated_latency
                ),
                "sampling_overrun": self._last_sampling_overrun,
                "dropped_overrun_plans": self._dropped_overrun_plans,
                "effective_prefetch_threshold": scheduler_prefetch_threshold,
                "nominal_effective_prefetch": nominal_effective_prefetch,
                "plan_action_steps": self.plan_action_steps,
                "nominal_action_steps": self.nominal_action_steps,
                "max_plan_action_steps": self.max_plan_action_steps,
                "amp_enabled": self._amp_enabled,
                "amp_dtype": self.amp_dtype_name,
                "history_ready": self.history.ready,
                "raw_action_l2_norm": self._last_raw_norm,
                "physical_action_l2_norm": phys_norm,
                "total_discarded": self.scheduler.total_discarded,
                "rejected_jumps": self.scheduler.rejected_jumps,
                "handoffs": self.scheduler.handoffs,
                "generation": self._generation,
            }

    def reset(self) -> None:
        """Drain any active worker job, invalidate stale plans, and reset history/scheduler."""
        with self._lock:
            if self._future is not None:
                future, self._future = self._future, None
                try:
                    future.result()
                except Exception:
                    pass
            self._generation += 1
            self.history.clear()
            self.scheduler.reset()
            self._last_sensor_key = None
            self._last_submitted_key = None
            self._latencies.clear()
            self._dropped_overrun_plans = 0
            self._last_sampling_overrun = False
            self._last_raw_norm = 0.0
            for policy, _, _ in self.items:
                policy.reset()

    def close(self) -> None:
        """Prevent new ticks and cleanly shut down the GPU worker thread."""
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)


ACTPolicyAdapter = AsyncACTPolicyAdapter