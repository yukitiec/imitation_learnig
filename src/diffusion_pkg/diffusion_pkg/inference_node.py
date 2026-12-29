"""ROS 2 AsyncDP inference node for Baseline, Force-Conditioned, and Force-Dreaming.

Concurrency design:
  - Sensor subscriptions (cameras, joint states, F/T wrench) run in a
    ``ReentrantCallbackGroup``.
  - The 60 Hz scheduler/publisher timer runs in its own ``MutuallyExclusiveCallbackGroup``.
  - Diffusion denoising runs asynchronously in ``AsyncDiffusionPolicyAdapter``'s
    dedicated GPU worker thread so control publication never blocks on DDIM sampling.
  - PyTorch CPU threads are bounded (``torch_num_threads``) so OpenMP never starves
    OpenCV DIS optical flow or 500 Hz ``/ur_ft`` and ``/joint_states`` callbacks.

Safety boundary:
  - This node publishes raw predicted joint velocities on ``/learned_qdot_raw`` only.
  - Arming, velocity/acceleration clamping, software stop, and command watchdog remain
    owned by ``act_runner filter`` and ``ur_driver_node``.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Any

import numpy as np
import rclpy
import torch
from rclpy.callback_groups import (
    MutuallyExclusiveCallbackGroup,
    ReentrantCallbackGroup,
)
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from act_pkg.optflow import DISConfig
from touch_pkg.observation_buffer import ForceCalibrationConfig

from .observation_buffer import inspect_ft_calibration, make_observation_buffer
from .policy_adapter import AsyncDiffusionPolicyAdapter

LOG_THROTTLE_SEC = 1.0


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated ROS 2 parameters for ``DiffusionInferenceNode``."""

    checkpoints: list[str]
    policy_mode: str
    device: str
    executor_threads: int
    torch_num_threads: int
    rate_hz: float
    prefetch_remaining: int
    expected_latency_sec: float
    prefetch_margin_sec: float
    blend_steps: int
    max_transition_jump: float
    max_sampling_latency_sec: float
    max_plan_age_sec: float
    plan_action_steps: int
    num_inference_steps: int
    use_amp: bool
    amp_dtype: str
    warmup_iters: int
    image_age_sec: float
    state_age_sec: float
    physically_disabled: bool
    image_size: tuple[int, int]
    image_mode: str
    dis_config: DISConfig
    calibration: ForceCalibrationConfig
    wrench_topic: str


class DiffusionInferenceNode(Node):
    """ROS 2 node hosting AsyncDP inference and raw velocity publication."""

    def __init__(self) -> None:
        super().__init__("diffusion_inference_node")
        self._sensor_group = ReentrantCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._lock = Lock()
        self._last_warn_time = 0.0

        self.adapter: AsyncDiffusionPolicyAdapter | None = None
        self.buffer: Any = None
        self.timer: Any = None

        cfg = self._load_parameters()
        self.policy_mode = cfg.policy_mode
        self.image_mode = cfg.image_mode
        self.executor_threads = cfg.executor_threads
        self.physically_disabled = cfg.physically_disabled

        # Bound PyTorch CPU threads before loading weights so OpenMP does not compete
        # with OpenCV DIS optical flow and high-rate ROS 2 sensor callbacks.
        torch.set_num_threads(cfg.torch_num_threads)

        # Allow 30 Hz or 60 Hz camera streams without resetting ObservationHistory on
        # nominal inter-frame gaps, while still resetting across real sensor dropouts.
        max_obs_gap_sec = max(cfg.image_age_sec, 3.0 / cfg.rate_hz)

        # Load checkpoint(s), verify I/O contract, and run multi-pass CUDA warmup.
        self.adapter = AsyncDiffusionPolicyAdapter(
            cfg.checkpoints,
            policy_mode=cfg.policy_mode,
            device=cfg.device,
            prefetch_remaining=cfg.prefetch_remaining,
            image_processing_method=cfg.image_mode,
            action_rate_hz=cfg.rate_hz,
            maximum_plan_age_sec=cfg.max_plan_age_sec,
            maximum_sampling_latency_sec=cfg.max_sampling_latency_sec,
            expected_sampling_latency_sec=cfg.expected_latency_sec,
            prefetch_margin_sec=cfg.prefetch_margin_sec,
            blend_steps=cfg.blend_steps,
            max_transition_jump=cfg.max_transition_jump,
            max_observation_gap_sec=max_obs_gap_sec,
            plan_action_steps=cfg.plan_action_steps,
            num_inference_steps=cfg.num_inference_steps,
            use_amp=cfg.use_amp,
            amp_dtype=cfg.amp_dtype,
            warmup_iters=cfg.warmup_iters,
        )

        # Clean up the GPU worker pool if any ROS setup step raises during __init__.
        try:
            self.buffer = make_observation_buffer(
                self,
                state_mode=cfg.policy_mode,
                image_size=cfg.image_size,
                maximum_image_age_sec=cfg.image_age_sec,
                maximum_state_age_sec=cfg.state_age_sec,
                wrench_topic=cfg.wrench_topic,
                calibration=cfg.calibration,
                image_processing_method=cfg.image_mode,
                dis_config=cfg.dis_config,
                callback_group=self._sensor_group,
            )

            self.raw_pub = self.create_publisher(
                Float64MultiArray, "/learned_qdot_raw", 10
            )
            self.uncertainty_pub = self.create_publisher(
                Float64MultiArray, "/learning_uncertainty", 10
            )
            self.status_pub = self.create_publisher(
                String, "/learning_controller/status", 10
            )
            self.reset_srv = self.create_service(
                Trigger,
                "/diffusion_policy/reset",
                self._handle_reset,
                callback_group=self._service_group,
            )
            self.timer = self.create_timer(
                1.0 / cfg.rate_hz,
                self._infer_tick,
                callback_group=self._timer_group,
            )
        except Exception:
            self.adapter.close()
            self.adapter = None
            raise

        self._log_startup_summary(cfg)

    def _log_startup_summary(self, cfg: RuntimeConfig) -> None:
        assert self.adapter is not None
        first_ms = (
            self.adapter.warmup_first_latency_sec * 1000.0
            if self.adapter.warmup_first_latency_sec is not None
            else 0.0
        )
        steady_ms = (
            self.adapter.warmup_steady_latency_sec * 1000.0
            if self.adapter.warmup_steady_latency_sec is not None
            else 0.0
        )
        bd = self.adapter.warmup_breakdown_ms
        plan_span_ms = self.adapter.plan_duration_sec * 1000.0

        self.get_logger().info(
            f"AsyncDP ready | mode={self.policy_mode} | state_dim={self.adapter.expected_state_dim} | "
            f"images={self.image_mode} ({len(self.adapter.image_keys)}) | "
            f"n_obs={self.adapter.n_obs_steps} | horizon={self.adapter.horizon} | "
            f"plan_steps={self.adapter.plan_action_steps} (nominal={self.adapter.nominal_action_steps}, "
            f"span={plan_span_ms:.1f}ms) | ddim_steps={self.adapter.num_inference_steps} | "
            f"amp={self.adapter.amp_dtype_name} | gpu_preproc={self.adapter.gpu_preprocess_enabled} | "
            f"rate={cfg.rate_hz:.1f}Hz | prefetch={cfg.prefetch_remaining} | blend={cfg.blend_steps} | "
            f"warmup_first={first_ms:.1f}ms | warmup_steady={steady_ms:.1f}ms "
            f"(pre={bd.get('pre_ms', 0.0):.1f}, ddim={bd.get('ddim_ms', 0.0):.1f}, "
            f"post={bd.get('post_ms', 0.0):.1f}) | physically_disabled={self.physically_disabled}"
        )

        if self.adapter.amp_fallback_to_fp32:
            self.get_logger().warning(
                "AMP warmup failed or produced non-finite actions; fell back to FP32."
            )

        usable_span_ms = min(plan_span_ms, cfg.max_plan_age_sec * 1000.0)
        if steady_ms > 0.0 and steady_ms >= usable_span_ms:
            self.get_logger().warning(
                f"Steady warmup latency ({steady_ms:.1f}ms) >= usable plan span "
                f"({usable_span_ms:.1f}ms)! Increase maximum_plan_age_sec / plan_action_steps "
                "or reduce num_inference_steps."
            )

        self.get_logger().warning(
            "AsyncDP publishes raw velocities only; keep command filter disarmed until ready."
        )

    def _load_parameters(self) -> RuntimeConfig:
        """Declare and validate all ROS 2 deployment parameters."""
        checkpoints = list(
            self.declare_parameter("checkpoints", Parameter.Type.STRING_ARRAY).value
        )
        if not checkpoints:
            raise ValueError("At least one checkpoint path is required in 'checkpoints'")

        policy_mode = str(self.declare_parameter("policy_mode", "baseline").value)
        device = str(self.declare_parameter("device", "cuda").value)
        executor_threads = int(self.declare_parameter("executor_threads", 4).value)
        torch_num_threads = int(self.declare_parameter("torch_num_threads", 2).value)
        rate_hz = float(self.declare_parameter("inference_rate_hz", 60.0).value)

        prefetch_remaining = int(self.declare_parameter("prefetch_remaining", 1).value)
        expected_latency_sec = float(
            self.declare_parameter("expected_sampling_latency_sec", 0.05).value
        )
        prefetch_margin_sec = float(
            self.declare_parameter("prefetch_margin_sec", 0.02).value
        )
        blend_steps = int(self.declare_parameter("blend_steps", 3).value)
        max_transition_jump = float(
            self.declare_parameter("max_transition_jump", 0.5).value
        )
        max_sampling_latency_sec = float(
            self.declare_parameter("maximum_sampling_latency_sec", 0.25).value
        )
        max_plan_age_sec = float(
            self.declare_parameter("maximum_plan_age_sec", 0.60).value
        )

        # 0 = auto-use full denoised horizon (horizon - n_obs_steps + 1, e.g. 31 steps).
        plan_action_steps = int(self.declare_parameter("plan_action_steps", 0).value)
        # 0 = keep checkpoint default DDIM inference steps.
        num_inference_steps = int(
            self.declare_parameter("num_inference_steps", 0).value
        )
        use_amp = bool(self.declare_parameter("use_amp", True).value)
        amp_dtype = str(self.declare_parameter("amp_dtype", "auto").value)
        warmup_iters = int(self.declare_parameter("warmup_iters", 3).value)

        image_age_sec = float(
            self.declare_parameter("maximum_image_age_sec", 0.10).value
        )
        state_age_sec = float(
            self.declare_parameter("maximum_state_age_sec", 0.05).value
        )
        physically_disabled = bool(
            self.declare_parameter("physically_disabled", True).value
        )

        raw_size = list(self.declare_parameter("image_size", [512, 512]).value)
        if len(raw_size) != 2:
            raise ValueError(f"image_size must have 2 elements [H, W], got {raw_size}")
        image_size = (int(raw_size[0]), int(raw_size[1]))

        image_mode = str(
            self.declare_parameter("image_processing_method", "none").value
        ).lower()
        dis_config = DISConfig(
            enabled=(image_mode == "dis"),
            baseline_frames=int(
                self.declare_parameter("dis_baseline_frames", 3).value
            ),
            preset=str(self.declare_parameter("dis_preset", "ULTRAFAST").value),
            max_visual_motion_px=float(
                self.declare_parameter("dis_max_visual_motion_px", 40.0).value
            ),
        )

        if (
            executor_threads < 2
            or torch_num_threads < 1
            or rate_hz <= 0.0
            or max_sampling_latency_sec <= 0.0
            or max_plan_age_sec <= 0.0
        ):
            raise ValueError(
                "Invalid runtime limits: require executor_threads >= 2, "
                "torch_num_threads >= 1, inference_rate_hz > 0, "
                "maximum_sampling_latency_sec > 0, maximum_plan_age_sec > 0"
            )

        calibration = ForceCalibrationConfig(
            samples=int(self.declare_parameter("ft_calibration_samples", 60).value),
            clip_force_newton=float(
                self.declare_parameter("clip_force_newton", 200.0).value
            ),
            clip_torque_newton_meter=float(
                self.declare_parameter("clip_torque_newton_meter", 20.0).value
            ),
            maximum_std_force_newton=float(
                self.declare_parameter("calibration_max_force_std", 0.5).value
            ),
            maximum_std_torque_newton_meter=float(
                self.declare_parameter("calibration_max_torque_std", 0.05).value
            ),
        )
        wrench_topic = str(self.declare_parameter("wrench_topic", "/ur_ft").value)

        return RuntimeConfig(
            checkpoints=checkpoints,
            policy_mode=policy_mode,
            device=device,
            executor_threads=executor_threads,
            torch_num_threads=torch_num_threads,
            rate_hz=rate_hz,
            prefetch_remaining=prefetch_remaining,
            expected_latency_sec=expected_latency_sec,
            prefetch_margin_sec=prefetch_margin_sec,
            blend_steps=blend_steps,
            max_transition_jump=max_transition_jump,
            max_sampling_latency_sec=max_sampling_latency_sec,
            max_plan_age_sec=max_plan_age_sec,
            plan_action_steps=plan_action_steps,
            num_inference_steps=num_inference_steps,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            warmup_iters=warmup_iters,
            image_age_sec=image_age_sec,
            state_age_sec=state_age_sec,
            physically_disabled=physically_disabled,
            image_size=image_size,
            image_mode=image_mode,
            dis_config=dis_config,
            calibration=calibration,
            wrench_topic=wrench_topic,
        )

    def _publish_status(self, state: str, **fields: Any) -> None:
        payload = {
            "state": state,
            "policy_mode": self.policy_mode,
            "image_processing_method": self.image_mode,
            **fields,
        }
        msg = String()
        msg.data = json.dumps(payload, allow_nan=False)
        self.status_pub.publish(msg)

    def _warn_throttled(self, message: str) -> None:
        now = monotonic()
        if now - self._last_warn_time >= LOG_THROTTLE_SEC:
            self._last_warn_time = now
            self.get_logger().warning(message)

    def _handle_reset(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        del request
        with self._lock:
            if self.adapter is not None:
                self.adapter.reset()
            if hasattr(self.buffer, "reset_calibration"):
                self.buffer.reset_calibration()

        ft_info = inspect_ft_calibration(
            self.buffer, self.policy_mode, snapshot_ok=False
        )
        response.success = True
        response.message = "AsyncDP plans, history, and F/T calibration reset"
        self._publish_status("RESET", **ft_info)
        self.get_logger().info(response.message)
        return response

    def _infer_tick(self) -> None:
        if self.adapter is None:
            return
        try:
            # Continue executing scheduled actions even if no fresh camera/state
            # frame arrived on this tick; never feed stale observations into O_t.
            sensor_status = "OK"
            try:
                observation = self.buffer.snapshot()
            except RuntimeError as sensor_err:
                observation = None
                sensor_status = str(sensor_err)

            ft_info = inspect_ft_calibration(
                self.buffer,
                self.policy_mode,
                snapshot_ok=(observation is not None),
            )

            with self._lock:
                result = self.adapter.tick(observation)

            telemetry = {
                key: value
                for key, value in result.items()
                if key not in ("action", "uncertainty")
            }
            telemetry.update(ft_info)
            telemetry["sensor_status"] = sensor_status

            if result.get("late_plan_rejected"):
                self._warn_throttled(
                    f"Rejected over-budget DDIM plan: "
                    f"latency={result['last_sampling_latency_sec']:.3f}s > "
                    f"max={self.adapter.maximum_sampling_latency_sec:.3f}s | "
                    f"breakdown={result['timing_breakdown_ms']}"
                )
            elif result.get("expired_plan_rejected"):
                self._warn_throttled(
                    f"Rejected expired-on-arrival DDIM plan: "
                    f"latency={result['last_sampling_latency_sec']:.3f}s vs "
                    f"plan_span={self.adapter.plan_duration_sec:.3f}s / "
                    f"max_age={self.adapter.maximum_plan_age_sec:.3f}s | "
                    f"breakdown={result['timing_breakdown_ms']}"
                )

            action = result["action"]
            if action is None:
                self._publish_status("PREFILLING_OR_HANDOFF_MISSED", **telemetry)
                return

            for publisher, raw_vec in (
                (self.raw_pub, action),
                (self.uncertainty_pub, result["uncertainty"]),
            ):
                vector = np.asarray(raw_vec, dtype=np.float64)
                if vector.shape != (6,) or not np.isfinite(vector).all():
                    raise ValueError(
                        f"Invalid action or uncertainty vector: shape={vector.shape}"
                    )
                msg = Float64MultiArray()
                msg.data = vector.tolist()
                publisher.publish(msg)

            status_state = (
                "INFERENCE_OK_DISABLED"
                if self.physically_disabled
                else "INFERENCE_OK_RAW_ONLY"
            )
            self._publish_status(status_state, **telemetry)

        except Exception as error:
            ft_info = inspect_ft_calibration(
                self.buffer, self.policy_mode, snapshot_ok=False
            )
            self._publish_status("INFERENCE_BLOCKED", reason=str(error), **ft_info)
            self._warn_throttled(f"Inference blocked: {error}")

    def destroy_node(self) -> bool:
        if self.timer is not None:
            self.timer.cancel()
        with self._lock:
            if self.adapter is not None:
                self.adapter.close()
                self.adapter = None
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: DiffusionInferenceNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        node = DiffusionInferenceNode()
        executor = MultiThreadedExecutor(num_threads=node.executor_threads)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=5.0)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()