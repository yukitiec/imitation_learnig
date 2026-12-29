"""Asynchronous Flow Matching policy adapter with AMP and switchable full-horizon plans.

Normalization contract:
  - ``FlowPolicy`` owns its fitted ``MeanStdNormalizer`` (MIN_MAX for state & action).
    Never apply external LeRobot preprocessors/postprocessors.
  - Raw uint8 RGB/DIS images are stored compactly in ``ObservationHistory`` and
    converted to ``[0, 1]`` float32 on the inference device inside the worker thread.
  - When CUDA AMP is enabled, only the ResNet18 vision encoder and 1D temporal U-Net
    velocity network run under autocast; state normalization, Euler ODE accumulation,
    and action denormalization always execute in float32.

Action-chunk storage contract (parity with AsyncDP):
  - ``plan_action_steps == 0`` stores the full denoised future horizon
    (``horizon - n_obs_steps + 1``, e.g., 31 steps = 516.7 ms at 60 Hz).
  - ``plan_action_steps == nominal_action_steps`` matches standard checkpoint execution.
  - Prefetch triggering is always anchored to the nominal ``n_action_steps`` window so
    fresh plans still replace older plans smoothly before the safety tail is reached.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from math import isfinite
from pathlib import Path
from threading import RLock
from time import monotonic_ns, perf_counter
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .async_core import ActionPlan, ActionScheduler, ObservationHistory, TimedObservation
from .model import FlowPolicy

POLICY_MODES: tuple[str, ...] = ("baseline", "force_conditioned", "force_dreaming")
_LATENCY_WINDOW_SIZE = 64


def resolve_checkpoint(path: str | Path) -> Path:
    """Resolve a local FlowPolicy checkpoint containing ``model.pt`` and ``config.json``."""
    resolved = Path(path).expanduser().resolve()
    for candidate in (resolved, resolved / "pretrained_model"):
        if (candidate / "model.pt").is_file() and (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"Flow checkpoint missing model.pt/config.json: {resolved}"
    )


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


def _sample_single_model(
    model: FlowPolicy,
    batch: dict[str, torch.Tensor],
    *,
    ode_steps: int,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Run one Flow Matching Euler ODE rollout with float32 integration and optional AMP."""
    model.normalizer.require_fitted()
    state = batch["state"]
    norm_state = model.normalizer.normalize_state(state)

    enable_autocast = bool(use_amp and amp_dtype is not None and state.device.type == "cuda")
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        if enable_autocast
        else nullcontext()
    )

    with autocast_ctx:
        condition = model.encode(
            norm_state,
            batch["left"],
            batch["right"],
            left_flow=batch.get("left_flow"),
            right_flow=batch.get("right_flow"),
        )

    batch_size = state.shape[0]
    traj_shape = (batch_size, int(model.config.horizon), int(model.config.action_dim))
    x = torch.randn(traj_shape, dtype=torch.float32, device=state.device)
    inv_steps = 1.0 / float(ode_steps)

    t = torch.empty((batch_size,), dtype=torch.float32, device=state.device)
    for step_idx in range(ode_steps):
        t.fill_(step_idx * inv_steps)
        with autocast_ctx:
            vel = model.velocity(x, t, condition)
        # Accumulate ODE steps in float32 to prevent 16-bit integration drift.
        x = x + vel.float() * inv_steps

    return model.normalizer.denormalize_action(x)


class AsyncFlowPolicyAdapter:
    """Asynchronous GPU inference manager for Flow Matching policies."""

    def __init__(
        self,
        checkpoints: Sequence[str | Path],
        *,
        policy_mode: str,
        device: str = "cuda",
        prefetch_remaining: int = 4,
        image_processing_method: str = "none",
        action_rate_hz: float = 60.0,
        maximum_plan_age_sec: float = 0.60,
        maximum_sampling_latency_sec: float = 0.45,
        expected_sampling_latency_sec: float = 0.08,
        prefetch_margin_sec: float = 0.02,
        blend_steps: int = 3,
        max_transition_jump: float = 0.5,
        plan_action_steps: int = 0,
        num_inference_steps: int = 0,
        use_amp: bool = True,
        amp_dtype: str = "auto",
        warmup_iters: int = 3,
        maximum_observation_gap_sec: float | None = None,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        if policy_mode not in POLICY_MODES:
            raise ValueError(f"Invalid policy_mode: {policy_mode!r}")

        self.policy_mode = policy_mode
        self._log = logger or (lambda msg: print(f"[AsyncFlow] {msg}", flush=True))

        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested for Flow inference, but CUDA is unavailable")
            torch.backends.cudnn.benchmark = True

        self.items: list[FlowPolicy] = [
            FlowPolicy.load(resolve_checkpoint(path), self.device).eval()
            for path in checkpoints
        ]
        if not self.items:
            raise ValueError("At least one Flow checkpoint is required")

        self.config = self.items[0].config
        if any(model.config != self.config for model in self.items):
            raise ValueError("Ensemble checkpoints have mismatched FlowConfig settings")

        self._validate_and_configure_contract(
            policy_mode=policy_mode,
            image_processing_method=image_processing_method,
            prefetch_remaining=prefetch_remaining,
            plan_action_steps=plan_action_steps,
            num_inference_steps=num_inference_steps,
            maximum_sampling_latency_sec=maximum_sampling_latency_sec,
            maximum_plan_age_sec=maximum_plan_age_sec,
            expected_sampling_latency_sec=expected_sampling_latency_sec,
            prefetch_margin_sec=prefetch_margin_sec,
        )

        self._amp_dtype = resolve_amp_dtype(self.device, amp_dtype) if use_amp else None
        self._amp_enabled = bool(use_amp and self._amp_dtype is not None)
        self.warmup_iters = max(0, int(warmup_iters))

        # Allow brief camera frame jitter without wiping ObservationHistory.
        min_gap_sec = 3.5 / float(action_rate_hz)
        obs_gap_sec = (
            max(min_gap_sec, float(maximum_observation_gap_sec))
            if maximum_observation_gap_sec is not None
            else max(min_gap_sec, 0.10)
        )
        self.history = ObservationHistory(
            int(self.config.n_obs_steps),
            round(obs_gap_sec * 1e9),
        )
        self.scheduler = ActionScheduler(
            action_rate_hz,
            maximum_plan_age_sec,
            blend_steps=blend_steps,
            max_transition_jump=max_transition_jump,
        )

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flow-gpu")
        self._lock = RLock()
        self._future: Future[ActionPlan] | None = None
        self._generation = 0
        self._last_sensor_stamp: int | None = None
        self._last_submitted_stamp: int | None = None
        self._latencies: list[float] = []
        self._dropped_overrun_plans = 0
        self._last_sampling_overrun = False
        self._closed = False

        if self.warmup_iters > 0:
            self._warmup()

    def _validate_and_configure_contract(
        self,
        *,
        policy_mode: str,
        image_processing_method: str,
        prefetch_remaining: int,
        plan_action_steps: int,
        num_inference_steps: int,
        maximum_sampling_latency_sec: float,
        maximum_plan_age_sec: float,
        expected_sampling_latency_sec: float,
        prefetch_margin_sec: float,
    ) -> None:
        expected_state_dim = 6 if policy_mode == "baseline" else 12
        if int(self.config.state_dim) != expected_state_dim:
            raise ValueError(
                f"{policy_mode!r} requires {expected_state_dim}D state, "
                f"checkpoint has {self.config.state_dim}D"
            )
        if bool(self.config.force_dreaming) != (policy_mode == "force_dreaming"):
            raise ValueError(
                f"policy_mode={policy_mode!r} disagrees with checkpoint "
                f"force_dreaming={self.config.force_dreaming}"
            )
        if str(image_processing_method).lower() != str(self.config.image_processing_method).lower():
            raise ValueError(
                f"image_processing_method={image_processing_method!r} does not match "
                f"checkpoint {self.config.image_processing_method!r}"
            )

        self.action_start = int(self.config.n_obs_steps) - 1
        self.horizon = int(self.config.horizon)
        self.nominal_action_steps = int(self.config.n_action_steps)
        self.max_plan_action_steps = self.horizon - self.action_start
        if self.action_start < 0 or self.max_plan_action_steps < self.nominal_action_steps:
            raise ValueError(
                f"Invalid horizon geometry: horizon={self.horizon}, "
                f"n_obs_steps={self.config.n_obs_steps}, n_action_steps={self.nominal_action_steps}"
            )

        requested_plan_steps = int(plan_action_steps)
        if requested_plan_steps == 0:
            self.plan_action_steps = self.max_plan_action_steps
        elif self.nominal_action_steps <= requested_plan_steps <= self.max_plan_action_steps:
            self.plan_action_steps = requested_plan_steps
        else:
            raise ValueError(
                f"plan_action_steps must be 0 (full horizon={self.max_plan_action_steps}) "
                f"or in [{self.nominal_action_steps}, {self.max_plan_action_steps}], "
                f"got {requested_plan_steps}"
            )
        # Preserve legacy attribute name for compatibility.
        self.n_action_steps = self.plan_action_steps

        requested_ode_steps = int(num_inference_steps)
        if requested_ode_steps < 0:
            raise ValueError(f"num_inference_steps must be >= 0, got {requested_ode_steps}")
        self.num_inference_steps = (
            int(self.config.ode_steps) if requested_ode_steps == 0 else requested_ode_steps
        )

        prefetch = int(prefetch_remaining)
        if not (0 <= prefetch < self.nominal_action_steps):
            raise ValueError(
                f"prefetch_remaining must be in [0, {self.nominal_action_steps}), got {prefetch}"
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
            raise ValueError(f"prefetch_margin_sec must be finite and >= 0, got {prefetch_margin_sec}")

        self.maximum_sampling_latency_sec = float(maximum_sampling_latency_sec)
        self.maximum_plan_age_sec = float(maximum_plan_age_sec)
        self.estimated_latency = float(expected_sampling_latency_sec)
        self.prefetch_margin_sec = float(prefetch_margin_sec)
        self._expected_hw = (int(self.config.image_size[0]), int(self.config.image_size[1]))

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

    def _build_synthetic_batch(self) -> dict[str, torch.Tensor]:
        n_obs = int(self.config.n_obs_steps)
        height, width = self._expected_hw
        batch: dict[str, torch.Tensor] = {
            "state": torch.zeros(
                (1, n_obs, int(self.config.state_dim)),
                dtype=torch.float32,
                device=self.device,
            ),
            "left": torch.zeros((1, n_obs, 3, height, width), dtype=torch.float32, device=self.device),
            "right": torch.zeros((1, n_obs, 3, height, width), dtype=torch.float32, device=self.device),
        }
        if self.config.image_processing_method == "dis":
            batch["left_flow"] = torch.zeros(
                (1, n_obs, 3, height, width), dtype=torch.float32, device=self.device
            )
            batch["right_flow"] = torch.zeros(
                (1, n_obs, 3, height, width), dtype=torch.float32, device=self.device
            )
        return batch

    def _run_warmup_passes(self, batch: dict[str, torch.Tensor]) -> float:
        last_latency_sec = 0.0
        with torch.inference_mode():
            for _ in range(self.warmup_iters):
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                t0 = perf_counter()
                for model in self.items:
                    out = _sample_single_model(
                        model,
                        batch,
                        ode_steps=self.num_inference_steps,
                        use_amp=self._amp_enabled,
                        amp_dtype=self._amp_dtype,
                    )
                    if not bool(torch.isfinite(out).all()):
                        raise FloatingPointError("Non-finite actions produced during warmup")
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                last_latency_sec = perf_counter() - t0
        return last_latency_sec

    def _warmup(self) -> None:
        """Settle cuDNN/CUDA kernels and verify AMP numerical stability before 60 Hz ticks."""
        batch = self._build_synthetic_batch()
        try:
            last_latency = self._run_warmup_passes(batch)
        except Exception as exc:
            if not self._amp_enabled:
                raise
            self._log(
                f"WARNING: AMP ({self.amp_dtype_name}) failed during warmup ({exc}); "
                "falling back to float32."
            )
            self._amp_enabled = False
            self._amp_dtype = None
            last_latency = self._run_warmup_passes(batch)

        self._log(
            f"Warmup complete ({self.warmup_iters} iters): mode={self.policy_mode}, "
            f"plan_action_steps={self.plan_action_steps}/{self.max_plan_action_steps} "
            f"(nominal={self.nominal_action_steps}), ode_steps={self.num_inference_steps}, "
            f"precision={self.amp_dtype_name}, last_pass={last_latency * 1000.0:.1f} ms"
        )

    def _frame(self, observation: Any) -> dict[str, torch.Tensor]:
        """Validate one observation and copy compact CPU tensors for ObservationHistory."""
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (int(self.config.state_dim),) or not np.isfinite(state).all():
            raise ValueError(
                f"Invalid observation state: shape={state.shape}, expected=({self.config.state_dim},)"
            )
        features: dict[str, torch.Tensor] = {"state": torch.from_numpy(state.copy())}

        image_keys = [("left", "left_rgb"), ("right", "right_rgb")]
        if self.config.image_processing_method == "dis":
            image_keys.extend([("left_flow", "left_flow"), ("right_flow", "right_flow")])

        for feat_key, attr_name in image_keys:
            image = getattr(observation, attr_name, None)
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[-1] != 3
                or tuple(image.shape[:2]) != self._expected_hw
            ):
                raise ValueError(
                    f"Invalid or missing {attr_name}: expected uint8 {self._expected_hw + (3,)}"
                )
            # Store compact contiguous uint8 (3, H, W); float/255 scaling runs on GPU.
            img_chw = (
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .clone(memory_format=torch.contiguous_format)
            )
            features[feat_key] = img_chw

        return features

    def _sample(self, window: tuple[TimedObservation, ...], generation: int) -> ActionPlan:
        """Worker-thread GPU inference producing one physical ActionPlan."""
        started = perf_counter()
        keys = tuple(window[-1].features.keys())
        non_blocking = self.device.type == "cuda"

        batch: dict[str, torch.Tensor] = {}
        for key in keys:
            stacked = torch.stack([frame.features[key] for frame in window], dim=0).unsqueeze(0)
            if key == "state":
                batch[key] = stacked.to(
                    self.device, dtype=torch.float32, non_blocking=non_blocking
                )
            else:
                # Normalize uint8 [0, 255] -> float32 [0.0, 1.0] on GPU.
                batch[key] = (
                    stacked.to(self.device, non_blocking=non_blocking)
                    .to(dtype=torch.float32)
                    .div_(255.0)
                )

        members: list[np.ndarray] = []
        action_end = self.action_start + self.plan_action_steps

        with torch.inference_mode():
            for model in self.items:
                full_actions = _sample_single_model(
                    model,
                    batch,
                    ode_steps=self.num_inference_steps,
                    use_amp=self._amp_enabled,
                    amp_dtype=self._amp_dtype,
                )
                chunk = full_actions[0, self.action_start:action_end].detach().cpu().numpy()
                if chunk.shape != (self.plan_action_steps, 6) or not np.isfinite(chunk).all():
                    raise RuntimeError(
                        f"Invalid physical Flow action chunk: shape={chunk.shape}"
                    )
                members.append(chunk.astype(np.float64, copy=False))

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        stacked_members = np.stack(members, axis=0)
        mean_actions = stacked_members.mean(axis=0)
        std_actions = (
            stacked_members.std(axis=0, ddof=1)
            if len(members) > 1
            else np.zeros_like(mean_actions)
        )

        return ActionPlan(
            source_ns=window[-1].receipt_ns,
            actions=mean_actions,
            uncertainty=std_actions,
            sampling_latency_sec=perf_counter() - started,
            generation=generation,
        )

    def tick(
        self,
        observation: Any = None,
        *,
        now_ns: int | None = None,
    ) -> dict[str, Any]:
        """Advance one control cycle: ingest observation, collect plan, pop, prefetch."""
        now_ns = monotonic_ns() if now_ns is None else int(now_ns)

        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncFlowPolicyAdapter is closed")

            # 1. Ingest new sensor observation if timestamp advanced.
            if observation is not None and observation.stamp_ns != self._last_sensor_stamp:
                self.history.append(
                    TimedObservation(
                        sensor_stamp_ns=int(observation.stamp_ns),
                        receipt_ns=now_ns,
                        features=self._frame(observation),
                    )
                )
                self._last_sensor_stamp = int(observation.stamp_ns)

            # 2. Collect finished GPU plan (dropping stale overruns while tracking latency).
            self._last_sampling_overrun = False
            if self._future is not None and self._future.done():
                future, self._future = self._future, None
                plan = future.result()
                if plan.generation == self._generation:
                    self._latencies = (
                        self._latencies + [plan.sampling_latency_sec]
                    )[-_LATENCY_WINDOW_SIZE:]
                    if plan.sampling_latency_sec > self.maximum_sampling_latency_sec:
                        self._dropped_overrun_plans += 1
                        self._last_sampling_overrun = True
                    else:
                        self.scheduler.offer(plan)

            # 3. Pop current control slot's (possibly blended) action command.
            result = self.scheduler.pop(now_ns)

            # 4. Anchor latency-aware prefetching to the nominal n_action_steps cadence.
            p95_latency = (
                float(np.percentile(self._latencies, 95))
                if self._latencies
                else self.estimated_latency
            )
            nominal_effective_prefetch = self.scheduler.effective_prefetch_threshold(
                self.prefetch_remaining,
                p95_latency,
                self.prefetch_margin_sec,
            )
            extra_tail = self.plan_action_steps - self.nominal_action_steps
            scheduler_prefetch_threshold = nominal_effective_prefetch + extra_tail

            if (
                self.history.ready
                and self._future is None
                and self.scheduler.should_prefetch(
                    now_ns,
                    scheduler_prefetch_threshold,
                    p95_latency,
                    self.prefetch_margin_sec,
                )
            ):
                window = self.history.window()
                if window[-1].sensor_stamp_ns != self._last_submitted_stamp:
                    self._last_submitted_stamp = window[-1].sensor_stamp_ns
                    self._future = self._pool.submit(self._sample, window, self._generation)

            return {
                **result,
                "worker_running": self._future is not None,
                "sampling_latency_sec": p95_latency,
                "last_sampling_latency_sec": (
                    self._latencies[-1] if self._latencies else self.estimated_latency
                ),
                "sampling_overrun": self._last_sampling_overrun,
                "dropped_overrun_plans": self._dropped_overrun_plans,
                "effective_prefetch_threshold": scheduler_prefetch_threshold,
                "nominal_effective_prefetch": nominal_effective_prefetch,
                "plan_action_steps": self.plan_action_steps,
                "nominal_action_steps": self.nominal_action_steps,
                "ode_steps": self.num_inference_steps,
                "amp_enabled": self._amp_enabled,
                "amp_dtype": self.amp_dtype_name,
                "history_ready": self.history.ready,
                "total_discarded": self.scheduler.total_discarded,
                "rejected_jumps": self.scheduler.rejected_jumps,
                "handoffs": self.scheduler.handoffs,
            }

    def reset(self) -> None:
        """Drain any in-flight GPU task and reset history, scheduler, and latency stats."""
        with self._lock:
            if self._future is not None:
                future, self._future = self._future, None
                try:
                    future.result()
                except Exception:
                    # Ignore errors from a cancelled/stale pre-reset job.
                    pass
            self._generation += 1
            self.history.clear()
            self.scheduler.reset()
            self._last_sensor_stamp = None
            self._last_submitted_stamp = None
            self._latencies.clear()
            self._dropped_overrun_plans = 0
            self._last_sampling_overrun = False

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)