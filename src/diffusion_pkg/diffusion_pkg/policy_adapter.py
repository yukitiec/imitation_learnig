"""Asynchronous Diffusion Policy adapter for real-time ROS 2 control.

Performance & correctness guarantees:
  1. Single-application preprocessing & postprocessing:
     Each observation frame is normalized once via LeRobot's checkpoint
     ``preprocessor`` (cached by timestamp across overlapping N_o windows), and
     each denoised chunk is unnormalized once via its paired ``postprocessor``
     into physical joint velocities [rad/s] in a single vectorized GPU->CPU step.
  2. Low-overhead GPU inference:
     Uses compact uint8 ingestion on the control thread, GPU-side uint8->float32
     conversion (4x smaller PCIe transfer, with automatic CPU fallback), CUDA AMP
     (bfloat16/float16) for denoising, TF32, and cuDNN benchmarking.
  3. Observation-only queue population:
     Filters preprocessed dicts strictly to observation keys so LeRobot pipeline
     placeholders (e.g. ``action: None``) never enter ``policy._queues[ACTION]``.
  4. Full-horizon latency buffer with nominal replanning cadence:
     Retains up to ``horizon - n_obs_steps + 1`` denoised future steps (e.g., 31
     steps = 516.7 ms at 60 Hz for horizon=32, n_obs=2) at zero extra U-Net cost
     while anchoring prefetch triggers to the checkpoint's nominal ``n_action_steps``.
  5. Startup multi-pass warmup:
     Runs multiple discarded warmup passes before the control timer starts so
     cuDNN kernels settle and steady-state latency bootstraps prefetch scheduling.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import RLock
from time import monotonic_ns, perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .async_core import ActionPlan, ActionScheduler, ObservationHistory, TimedObservation
from .observation_buffer import POLICY_MODES

MODEL_FILENAMES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)

IMAGE_KEY_TO_ATTR: tuple[tuple[str, str], ...] = (
    ("observation.images.left", "left_rgb"),
    ("observation.images.right", "right_rgb"),
    ("observation.images.left_flow", "left_flow"),
    ("observation.images.right_flow", "right_flow"),
)

ENV_STATE_KEY = "observation.environment_state"


def resolve_pretrained_model(value: str | Path) -> Path:
    """Resolve a local LeRobot pretrained checkpoint directory without Hub fallback."""
    root = Path(value).expanduser().resolve()
    for candidate in (root, root / "pretrained_model"):
        if candidate.is_dir() and any(
            (candidate / filename).is_file() for filename in MODEL_FILENAMES
        ):
            return candidate
    raise FileNotFoundError(
        f"No local LeRobot pretrained Diffusion Policy found under {root}. "
        f"Expected one of {MODEL_FILENAMES}, optionally inside pretrained_model/."
    )


def _resolve_amp_dtype(
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
) -> torch.dtype | None:
    """Select CUDA autocast dtype (prefers bfloat16 on Ampere+, falls back to float16)."""
    if not use_amp or device.type != "cuda":
        return None
    normalized = str(amp_dtype).strip().lower()
    if normalized in ("none", "off", "false", "fp32", "float32"):
        return None
    if normalized == "auto":
        bf16_ok = bool(
            hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        )
        return torch.bfloat16 if bf16_ok else torch.float16
    if normalized in ("bf16", "bfloat16"):
        return torch.bfloat16
    if normalized in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(
        f"Unsupported amp_dtype {amp_dtype!r}; expected 'auto', 'bfloat16', 'float16', or 'float32'"
    )


class AsyncDiffusionPolicyAdapter:
    """Thread-safe AsyncDP runtime combining an optimized GPU worker with ``ActionScheduler``."""

    def __init__(
        self,
        checkpoints: Sequence[str | Path],
        *,
        policy_mode: str,
        device: str = "cuda",
        prefetch_remaining: int = 1,
        image_processing_method: str = "none",
        action_rate_hz: float = 60.0,
        maximum_plan_age_sec: float = 0.60,
        maximum_sampling_latency_sec: float = 0.25,
        expected_sampling_latency_sec: float = 0.05,
        prefetch_margin_sec: float = 0.02,
        blend_steps: int = 3,
        max_transition_jump: float = 0.5,
        max_observation_gap_sec: float = 0.10,
        plan_action_steps: int = 0,
        num_inference_steps: int = 0,
        use_amp: bool = True,
        amp_dtype: str = "auto",
        warmup_iters: int = 3,
    ) -> None:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        if policy_mode not in POLICY_MODES:
            raise ValueError(
                f"Unknown policy_mode {policy_mode!r}; expected one of {POLICY_MODES}"
            )
        if image_processing_method not in ("none", "dis"):
            raise ValueError(
                f"Unknown image_processing_method {image_processing_method!r}; "
                "expected 'none' or 'dis'"
            )
        if maximum_sampling_latency_sec <= 0.0 or max_observation_gap_sec <= 0.0:
            raise ValueError(
                "maximum_sampling_latency_sec and max_observation_gap_sec must be positive"
            )
        if warmup_iters < 0:
            raise ValueError("warmup_iters must be >= 0")

        self.policy_mode = policy_mode
        self.image_processing_method = image_processing_method
        self.action_rate_hz = float(action_rate_hz)
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA deployment requested, but torch.cuda.is_available() is False"
                )
            # Enable Tensor Cores (TF32) and cuDNN autotuning for fixed 512x512 inputs.
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = True
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = True

        self._amp_dtype = _resolve_amp_dtype(self.device, use_amp, amp_dtype)
        self.amp_fallback_to_fp32 = False

        checkpoint_list = list(checkpoints)
        if not checkpoint_list:
            raise ValueError("At least one diffusion checkpoint is required")

        self.items: list[tuple[Any, Any, Any, Path]] = []
        for raw_path in checkpoint_list:
            checkpoint_dir = resolve_pretrained_model(raw_path)
            policy = DiffusionPolicy.from_pretrained(checkpoint_dir).to(self.device).eval()
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config, checkpoint_dir
            )
            self.items.append((policy, preprocessor, postprocessor, checkpoint_dir))

        self._validate_and_configure_contract(
            policy_mode=policy_mode,
            image_processing_method=image_processing_method,
            prefetch_remaining=prefetch_remaining,
            plan_action_steps=int(plan_action_steps),
            num_inference_steps_override=int(num_inference_steps),
        )

        # Per-checkpoint runtime fast-path flags and preprocessed GPU frame caches.
        self._gpu_preprocess_supported: list[bool] = [
            self.device.type == "cuda" for _ in self.items
        ]
        self._vectorized_postprocess_supported: list[bool] = [True for _ in self.items]
        self._preprocess_cache: list[OrderedDict[tuple[int, int], dict[str, Tensor]]] = [
            OrderedDict() for _ in self.items
        ]
        self._max_cache_entries = max(4, self.n_obs_steps + 2)

        self.prefetch_remaining = int(prefetch_remaining)
        self.estimated_latency_sec = float(expected_sampling_latency_sec)
        self.prefetch_margin_sec = float(prefetch_margin_sec)
        self.maximum_sampling_latency_sec = float(maximum_sampling_latency_sec)
        self.maximum_plan_age_sec = float(maximum_plan_age_sec)

        self.history = ObservationHistory(
            steps=self.n_obs_steps,
            max_gap_ns=round(max_observation_gap_sec * 1e9),
        )
        self.scheduler = ActionScheduler(
            rate_hz=self.action_rate_hz,
            max_plan_age_sec=self.maximum_plan_age_sec,
            blend_steps=blend_steps,
            max_transition_jump=max_transition_jump,
        )

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dp-gpu")
        self._lock = RLock()
        self._future: Future[tuple[ActionPlan, dict[str, float]]] | None = None
        self._future_submitted_ns: int | None = None
        self._generation: int = 0
        self._last_sensor_stamp: int | None = None
        self._last_submitted_stamp: int | None = None
        self._closed: bool = False

        self._latencies: list[float] = []
        self._last_sampling_latency_sec: float | None = None
        self._last_timing_breakdown_ms: dict[str, float] = {}
        self.rejected_late_plans: int = 0
        self.rejected_expired_plans: int = 0

        self.warmup_first_latency_sec: float | None = None
        self.warmup_steady_latency_sec: float | None = None
        self.warmup_breakdown_ms: dict[str, float] = {}

        if warmup_iters > 0:
            try:
                self._run_warmup(warmup_iters)
                # Bootstrap prefetch latency with the measured steady-state GPU speed.
                if self.warmup_steady_latency_sec is not None:
                    self.estimated_latency_sec = self.warmup_steady_latency_sec
            except Exception:
                self.close()
                raise

    @property
    def amp_dtype_name(self) -> str:
        if self._amp_dtype is None:
            return "float32"
        return str(self._amp_dtype).replace("torch.", "")

    @property
    def gpu_preprocess_enabled(self) -> bool:
        return all(self._gpu_preprocess_supported)

    @property
    def plan_duration_sec(self) -> float:
        return self.plan_action_steps / self.action_rate_hz

    def _validate_and_configure_contract(
        self,
        *,
        policy_mode: str,
        image_processing_method: str,
        prefetch_remaining: int,
        plan_action_steps: int,
        num_inference_steps_override: int,
    ) -> None:
        """Verify checkpoint shapes/modes and configure full-horizon plan slicing."""
        primary_cfg = self.items[0][0].config
        self.horizon = int(primary_cfg.horizon)
        self.n_obs_steps = int(primary_cfg.n_obs_steps)
        self.nominal_action_steps = int(primary_cfg.n_action_steps)
        self.n_action_steps = self.nominal_action_steps
        self.max_plan_action_steps = self.horizon - self.n_obs_steps + 1
        self.image_keys = tuple(primary_cfg.image_features)
        self.expected_state_dim = int(
            primary_cfg.input_features["observation.state"].shape[0]
        )
        self.expected_image_shapes: dict[str, tuple[int, int, int]] = {
            key: tuple(int(dim) for dim in primary_cfg.input_features[key].shape)
            for key in self.image_keys
        }

        expected_images = {"observation.images.left", "observation.images.right"}
        if image_processing_method == "dis":
            expected_images |= {
                "observation.images.left_flow",
                "observation.images.right_flow",
            }
        if set(self.image_keys) != expected_images:
            raise ValueError(
                f"image_processing_method={image_processing_method!r} expects image "
                f"keys {sorted(expected_images)}, but checkpoint defines "
                f"{sorted(self.image_keys)}"
            )

        required_state_dim = 6 if policy_mode == "baseline" else 12
        if self.expected_state_dim != required_state_dim:
            raise ValueError(
                f"policy_mode={policy_mode!r} requires {required_state_dim}D state, "
                f"but checkpoint expects {self.expected_state_dim}D"
            )

        if not 0 <= prefetch_remaining <= self.nominal_action_steps:
            raise ValueError(
                f"prefetch_remaining={prefetch_remaining} must be within "
                f"[0, n_action_steps={self.nominal_action_steps}]"
            )

        # Configure how many denoised future steps are kept in each ActionPlan.
        # plan_action_steps=0 keeps the full denoised future horizon (e.g. 31 steps
        # for horizon=32, n_obs_steps=2) at zero extra U-Net cost.
        if plan_action_steps == 0:
            self.plan_action_steps = self.max_plan_action_steps
        else:
            if not self.nominal_action_steps <= plan_action_steps <= self.max_plan_action_steps:
                raise ValueError(
                    f"plan_action_steps={plan_action_steps} must be within "
                    f"[{self.nominal_action_steps}, {self.max_plan_action_steps}]"
                )
            self.plan_action_steps = plan_action_steps

        if num_inference_steps_override < 0:
            raise ValueError("num_inference_steps must be >= 0")

        for policy, _, _, ckpt_dir in self.items[1:]:
            cfg = policy.config
            if (
                int(cfg.n_obs_steps),
                int(cfg.n_action_steps),
                int(cfg.horizon),
                tuple(cfg.image_features),
                int(cfg.input_features["observation.state"].shape[0]),
            ) != (
                self.n_obs_steps,
                self.nominal_action_steps,
                self.horizon,
                self.image_keys,
                self.expected_state_dim,
            ):
                raise ValueError(
                    f"Ensemble checkpoint {ckpt_dir} disagrees with primary checkpoint contract"
                )

        # Apply runtime plan slice length and optional DDIM step override to all members.
        for policy, _, _, _ in self.items:
            policy.config.n_action_steps = self.plan_action_steps
            if num_inference_steps_override > 0:
                policy.config.num_inference_steps = num_inference_steps_override
                if hasattr(policy, "diffusion") and hasattr(
                    policy.diffusion, "num_inference_steps"
                ):
                    policy.diffusion.num_inference_steps = num_inference_steps_override
            policy.reset()

        self.num_inference_steps = int(self.items[0][0].config.num_inference_steps)

    def _run_warmup(self, warmup_iters: int) -> None:
        """Run discarded passes to compile cuDNN kernels and measure steady latency."""
        dummy_features: dict[str, np.ndarray] = {
            "observation.state": np.zeros((self.expected_state_dim,), dtype=np.float32)
        }
        for key, (channels, height, width) in self.expected_image_shapes.items():
            dummy_features[key] = np.zeros((height, width, channels), dtype=np.uint8)

        def _execute_passes() -> tuple[float, float, dict[str, float]]:
            first_sec = 0.0
            steady_sec = 0.0
            last_breakdown: dict[str, float] = {}
            for run_idx in range(warmup_iters):
                # Distinct timestamps ensure warmup exercises uncached preprocessing too.
                base_ts = (run_idx + 1) * 100
                dummy_window = tuple(
                    TimedObservation(
                        sensor_stamp_ns=base_ts + idx,
                        receipt_ns=base_ts + idx,
                        features=dummy_features,
                    )
                    for idx in range(self.n_obs_steps)
                )
                plan, breakdown = self._sample(dummy_window, generation=-1)
                if run_idx == 0:
                    first_sec = plan.sampling_latency_sec
                steady_sec = plan.sampling_latency_sec
                last_breakdown = breakdown
            return first_sec, steady_sec, last_breakdown

        try:
            first_sec, steady_sec, breakdown = _execute_passes()
        except Exception:
            if self._amp_dtype is None:
                raise
            # If AMP triggered an unsupported op or non-finite output, fall back to FP32.
            self._amp_dtype = None
            self.amp_fallback_to_fp32 = True
            self._clear_caches_and_policies()
            first_sec, steady_sec, breakdown = _execute_passes()

        self._clear_caches_and_policies()
        self.warmup_first_latency_sec = first_sec
        self.warmup_steady_latency_sec = steady_sec
        self.warmup_breakdown_ms = breakdown

    def _clear_caches_and_policies(self) -> None:
        for cache in self._preprocess_cache:
            cache.clear()
        for policy, _, _, _ in self.items:
            policy.reset()

    def _extract_compact_features(self, observation: Any) -> dict[str, np.ndarray]:
        """Validate ROS observation and keep lightweight uint8 images off the GPU path."""
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.expected_state_dim,) or not np.isfinite(state).all():
            raise ValueError(
                f"Invalid observation.state: shape={state.shape}, "
                f"expected=({self.expected_state_dim},)"
            )

        features: dict[str, np.ndarray] = {"observation.state": state.copy()}
        for key, attr_name in IMAGE_KEY_TO_ATTR:
            if key not in self.image_keys:
                continue
            image = getattr(observation, attr_name, None)
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[-1] != 3
            ):
                raise ValueError(
                    f"Missing or invalid uint8 HxWx3 image for {key} (attr={attr_name})"
                )

            expected_c, expected_h, expected_w = self.expected_image_shapes[key]
            if (image.shape[2], image.shape[0], image.shape[1]) != (
                expected_c,
                expected_h,
                expected_w,
            ):
                raise ValueError(
                    f"Image shape mismatch for {key}: got HxWxC={image.shape}, "
                    f"checkpoint expects CxHxW=({expected_c}, {expected_h}, {expected_w})"
                )

            # Copy compact uint8 array (3 MB vs 12 MB float32); cast on GPU in worker.
            features[key] = np.ascontiguousarray(image).copy()
        return features

    def _preprocess_frame_cached(
        self,
        ckpt_idx: int,
        policy: Any,
        preprocessor: Any,
        frame: TimedObservation,
        required: list[str],
    ) -> dict[str, Tensor]:
        """Normalize one frame once via LeRobot preprocessor and cache on device."""
        from lerobot.utils.constants import OBS_IMAGES

        cache = self._preprocess_cache[ckpt_idx]
        cache_key = (frame.sensor_stamp_ns, frame.receipt_ns)
        cached = cache.get(cache_key)
        if cached is not None:
            cache.move_to_end(cache_key)
            return cached

        def _build_raw(*, on_gpu: bool) -> dict[str, Tensor]:
            state_t = torch.from_numpy(frame.features["observation.state"])
            if on_gpu:
                state_t = state_t.to(self.device, non_blocking=True)
            raw_dict: dict[str, Tensor] = {"observation.state": state_t.unsqueeze(0)}
            for key in self.image_keys:
                img_u8 = torch.from_numpy(frame.features[key])
                if on_gpu:
                    img_u8 = img_u8.to(self.device, non_blocking=True)
                raw_dict[key] = (
                    img_u8.permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
                )
            return raw_dict

        # Prefer GPU-first uint8 upload + float conversion; fall back automatically
        # if a custom checkpoint preprocessor has CPU-resident buffers.
        if self._gpu_preprocess_supported[ckpt_idx]:
            try:
                processed = preprocessor(_build_raw(on_gpu=True))
            except RuntimeError:
                self._gpu_preprocess_supported[ckpt_idx] = False
                processed = preprocessor(_build_raw(on_gpu=False))
        else:
            processed = preprocessor(_build_raw(on_gpu=False))

        processed = {
            key: (
                value.to(self.device, non_blocking=True)
                if torch.is_tensor(value) and value.device != self.device
                else value
            )
            for key, value in processed.items()
        }

        if policy.config.image_features:
            # Match DiffusionPolicy.select_action(): stack cameras along dim=-4.
            processed = dict(processed)
            processed[OBS_IMAGES] = torch.stack(
                [processed[key] for key in policy.config.image_features], dim=-4
            )

        required_set = set(required)
        missing = required_set - set(processed)
        if missing:
            raise RuntimeError(
                f"Missing preprocessed observation keys: {sorted(missing)}"
            )

        # Keep strictly observation tensors; never allow ACTION placeholders into queues.
        obs_payload: dict[str, Tensor] = {}
        for key in required:
            tensor = processed[key]
            if not torch.is_tensor(tensor) or not torch.isfinite(tensor).all():
                raise RuntimeError(
                    f"Preprocessed observation '{key}' is not a finite tensor"
                )
            obs_payload[key] = tensor

        cache[cache_key] = obs_payload
        while len(cache) > self._max_cache_entries:
            cache.popitem(last=False)
        return obs_payload

    def _postprocess_chunk(
        self,
        ckpt_idx: int,
        postprocessor: Any,
        normalized_chunk: Tensor,
    ) -> np.ndarray:
        """Unnormalize ``(1, N_plan, 6)`` to physical float64 ``(N_plan, 6)`` [rad/s]."""
        expected_shape = (self.plan_action_steps, 6)

        if self._vectorized_postprocess_supported[ckpt_idx]:
            try:
                raw_out = postprocessor(normalized_chunk[0])
                if isinstance(raw_out, dict) and "action" in raw_out:
                    raw_out = raw_out["action"]
                arr = (
                    torch.as_tensor(raw_out)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64, copy=False)
                )
                if arr.shape == expected_shape and np.isfinite(arr).all():
                    return arr.copy()
                self._vectorized_postprocess_supported[ckpt_idx] = False
            except Exception:
                self._vectorized_postprocess_supported[ckpt_idx] = False

        # Safe fallback: per-step postprocess on GPU, single GPU->CPU sync at the end.
        step_tensors: list[Tensor] = []
        for step_idx in range(self.plan_action_steps):
            out = postprocessor(normalized_chunk[:, step_idx])
            if isinstance(out, dict) and "action" in out:
                out = out["action"]
            step_tensors.append(torch.as_tensor(out).reshape(6))

        arr = (
            torch.stack(step_tensors, dim=0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
        if arr.shape != expected_shape or not np.isfinite(arr).all():
            raise RuntimeError(
                f"Invalid postprocessed action chunk: shape={arr.shape}, expected={expected_shape}"
            )
        return arr.copy()

    def _run_member(
        self,
        ckpt_idx: int,
        policy: Any,
        preprocessor: Any,
        postprocessor: Any,
        window: tuple[TimedObservation, ...],
    ) -> tuple[np.ndarray, float, float, float]:
        """Run one ensemble member and return ``(actions, pre_ms, ddim_ms, post_ms)``."""
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

        required: list[str] = [OBS_STATE]
        if policy.config.image_features:
            required.append(OBS_IMAGES)
        if getattr(policy.config, "env_state_feature", None) is not None:
            required.append(ENV_STATE_KEY)

        t0 = perf_counter()
        policy.reset()
        last_obs_payload: dict[str, Tensor] = {}
        for frame in window:
            obs_payload = self._preprocess_frame_cached(
                ckpt_idx, policy, preprocessor, frame, required
            )
            policy._queues = populate_queues(policy._queues, obs_payload)
            last_obs_payload = obs_payload

        n_obs = int(policy.config.n_obs_steps)
        for key in required:
            if len(policy._queues[key]) != n_obs:
                raise RuntimeError(
                    f"Incomplete observation queue for '{key}': "
                    f"{len(policy._queues[key])} != {n_obs}"
                )
        if len(policy._queues[ACTION]) != 0:
            raise RuntimeError(
                f"Action queue unexpectedly non-empty before DDIM pass "
                f"(len={len(policy._queues[ACTION])})"
            )
        t1 = perf_counter()

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=self._amp_dtype)
            if (self.device.type == "cuda" and self._amp_dtype is not None)
            else nullcontext()
        )
        with amp_ctx:
            chunk = policy.predict_action_chunk(dict(last_obs_payload))
        chunk = chunk.float()

        expected_shape = (1, self.plan_action_steps, 6)
        if tuple(chunk.shape) != expected_shape or not torch.isfinite(chunk).all():
            raise RuntimeError(
                f"Invalid normalized action chunk: shape={tuple(chunk.shape)}, "
                f"expected={expected_shape}"
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t2 = perf_counter()

        physical_actions = self._postprocess_chunk(ckpt_idx, postprocessor, chunk)
        t3 = perf_counter()

        return (
            physical_actions,
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
        )

    def _sample(
        self,
        window: tuple[TimedObservation, ...],
        generation: int,
    ) -> tuple[ActionPlan, dict[str, float]]:
        """Execute one denoised action-chunk generation across all ensemble checkpoints."""
        started = perf_counter()
        member_chunks: list[np.ndarray] = []
        total_pre_ms = 0.0
        total_ddim_ms = 0.0
        total_post_ms = 0.0

        with torch.inference_mode():
            for ckpt_idx, (policy, preprocessor, postprocessor, _) in enumerate(
                self.items
            ):
                actions, pre_ms, ddim_ms, post_ms = self._run_member(
                    ckpt_idx, policy, preprocessor, postprocessor, window
                )
                member_chunks.append(actions)
                total_pre_ms += pre_ms
                total_ddim_ms += ddim_ms
                total_post_ms += post_ms

        elapsed_sec = perf_counter() - started
        stacked = np.stack(member_chunks, axis=0)  # (E, N_plan, 6)
        mean_actions = stacked.mean(axis=0)
        if len(stacked) > 1:
            uncertainty = stacked.std(axis=0, ddof=1)
        else:
            uncertainty = np.zeros_like(mean_actions)

        plan = ActionPlan(
            source_ns=window[-1].receipt_ns,
            actions=mean_actions,
            uncertainty=uncertainty,
            sampling_latency_sec=elapsed_sec,
            generation=generation,
        )
        breakdown_ms = {
            "pre_ms": round(total_pre_ms, 2),
            "ddim_ms": round(total_ddim_ms, 2),
            "post_ms": round(total_post_ms, 2),
        }
        return plan, breakdown_ms

    def _latency_estimate_p95(self) -> float:
        """Return rolling 95th-percentile sampling latency (or steady warmup bootstrap)."""
        if not self._latencies:
            return self.estimated_latency_sec
        return float(np.percentile(self._latencies, 95))

    def _ingest_observation(self, observation: Any | None, now_ns: int) -> None:
        """Append a fresh sensor observation into O_t, recovering cleanly across restarts."""
        if observation is None:
            return

        sensor_stamp_ns = int(observation.stamp_ns)
        if self._last_sensor_stamp is not None:
            if sensor_stamp_ns == self._last_sensor_stamp:
                return
            if sensor_stamp_ns < self._last_sensor_stamp:
                self.history.clear()
                self._last_sensor_stamp = None
                self._last_submitted_stamp = None

        frame = TimedObservation(
            sensor_stamp_ns=sensor_stamp_ns,
            receipt_ns=now_ns,
            features=self._extract_compact_features(observation),
        )
        self.history.append(frame)
        self._last_sensor_stamp = sensor_stamp_ns

    def tick(
        self,
        observation: Any | None = None,
        *,
        now_ns: int | None = None,
    ) -> dict[str, Any]:
        """Advance observation history, harvest completed plans, pop action, and prefetch."""
        now_ns = monotonic_ns() if now_ns is None else int(now_ns)

        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncDiffusionPolicyAdapter is closed")

            # 1. Ingest fresh sensory observation into O_t if timestamp advanced.
            self._ingest_observation(observation, now_ns)

            # 2. Harvest finished GPU worker result and validate latency + horizon budget.
            late_plan_rejected = False
            expired_plan_rejected = False
            if self._future is not None and self._future.done():
                completed = self._future
                self._future = None
                self._future_submitted_ns = None
                plan, breakdown_ms = completed.result()
                if plan.generation == self._generation:
                    self._last_sampling_latency_sec = plan.sampling_latency_sec
                    self._last_timing_breakdown_ms = breakdown_ms
                    self._latencies.append(plan.sampling_latency_sec)
                    self._latencies = self._latencies[-64:]

                    k_stale_on_arrival = max(
                        0, (now_ns - plan.source_ns) // self.scheduler.period_ns
                    )
                    age_on_arrival_sec = (now_ns - plan.source_ns) * 1e-9

                    if plan.sampling_latency_sec > self.maximum_sampling_latency_sec:
                        self.rejected_late_plans += 1
                        late_plan_rejected = True
                    elif (
                        k_stale_on_arrival >= len(plan.actions)
                        or age_on_arrival_sec >= self.maximum_plan_age_sec
                    ):
                        self.rejected_expired_plans += 1
                        expired_plan_rejected = True
                    else:
                        self.scheduler.offer(plan)

            # 3. Pop timestamp-aligned (and optionally smoothstep-blended) action.
            result = self.scheduler.pop(now_ns)

            # 4. Trigger adaptive P95-latency-aware prefetch anchored to nominal horizon.
            # Adding extra_tail = (plan_action_steps - nominal_action_steps) keeps fast
            # replanning identical to n_action_steps while preserving the extra denoised
            # steps as a latency cushion against GPU spikes.
            p95_latency = self._latency_estimate_p95()
            nominal_effective_prefetch = self.scheduler.effective_prefetch_threshold(
                self.prefetch_remaining,
                p95_latency,
                self.prefetch_margin_sec,
            )
            extra_tail = self.plan_action_steps - self.nominal_action_steps
            scheduler_prefetch_threshold = nominal_effective_prefetch + extra_tail
            should_start = self.scheduler.should_prefetch(
                now_ns,
                scheduler_prefetch_threshold,
                0.0,
                0.0,
            )

            if self.history.ready and self._future is None and should_start:
                window = self.history.window()
                if window[-1].sensor_stamp_ns != self._last_submitted_stamp:
                    self._last_submitted_stamp = window[-1].sensor_stamp_ns
                    self._future_submitted_ns = now_ns
                    self._future = self._pool.submit(
                        self._sample, window, self._generation
                    )

            worker_elapsed_sec = (
                (now_ns - self._future_submitted_ns) * 1e-9
                if self._future is not None and self._future_submitted_ns is not None
                else 0.0
            )
            return {
                "action": result.action,
                "uncertainty": result.uncertainty,
                "remaining": result.remaining,
                "plan_action_steps": self.plan_action_steps,
                "effective_prefetch_remaining": nominal_effective_prefetch,
                "worker_running": self._future is not None,
                "worker_elapsed_sec": worker_elapsed_sec,
                "sampling_latency_sec": p95_latency,
                "last_sampling_latency_sec": self._last_sampling_latency_sec,
                "timing_breakdown_ms": self._last_timing_breakdown_ms,
                "late_plan_rejected": late_plan_rejected,
                "rejected_late_plans": self.rejected_late_plans,
                "expired_plan_rejected": expired_plan_rejected,
                "rejected_expired_plans": self.rejected_expired_plans,
                "history_ready": self.history.ready,
                "pending": result.pending,
                "handoff": result.handoff,
                "discarded_prefix": result.discarded_prefix,
                "missed": result.missed,
                "total_discarded": self.scheduler.total_discarded,
                "blending": result.blending,
                "blend_alpha": result.blend_alpha,
                "handoff_jump_norm": result.jump_norm,
                "rejected_jumps": self.scheduler.rejected_jumps,
            }

    def reset(self) -> None:
        """Invalidate in-flight plans, clear observation history/caches, and reset policies."""
        with self._lock:
            self._generation += 1
            if self._future is not None:
                try:
                    self._future.result()
                except Exception:
                    pass
                finally:
                    self._future = None
                    self._future_submitted_ns = None

            self.history.clear()
            self.scheduler.reset()
            self._clear_caches_and_policies()
            self._last_sensor_stamp = None
            self._last_submitted_stamp = None
            self._latencies.clear()
            self._last_sampling_latency_sec = None
            self._last_timing_breakdown_ms = {}
            self.rejected_late_plans = 0
            self.rejected_expired_plans = 0

    def close(self) -> None:
        """Stop accepting ticks and shut down the dedicated GPU worker thread."""
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)