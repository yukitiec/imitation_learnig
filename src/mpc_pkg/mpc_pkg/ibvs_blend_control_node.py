"""Unified IBVS + Imitation Learning blend controller, online RLS Jacobian adapter, and safety filter.

This node replaces standalone ``act_command_filter_node`` and ``ibvs_hit_control_node``
during hybrid dynamic ball-hitting experiments on a 6-DOF UR5e manipulator.

Control State Machine
---------------------
1. ``IDLE``:
   Controller inactive; no commands published. Waits for ``/ibvs_blend/set_pre_enable``.
2. ``PRE_ENABLE``:
   Publishes a 100 Hz zero-velocity heartbeat on ``/robot_qdot_cmd`` and asserts
   ``/learning_controller/armed = True`` so ``ur_driver_node`` satisfies both
   ``cmd_fresh=1`` and ``filter_ok=1`` before enabling ``VELOCITY`` mode.
3. ``ARMED``:
   No confirmed ball intercept target is active. ``/ibvs_qdot_raw`` is NOT published.
   Fresh ``/learned_qdot_raw`` commands pass through the safety filter (``IL_ONLY``);
   if IL is stale or absent, commands smoothly ramp to zero (``HOLD_ZERO``).
4. ``ACTIVE``:
   Entered once the configured camera requirement (``both``, ``either``, ``cam1``,
   ``cam2``) confirms ``hit_arm_valid_frames`` consecutive accepted trajectory
   predictions within ``(time_min, time_max]``. Publishes ``/ibvs_qdot_raw`` and blends
   ``qdot_ibvs`` with fresh ``/learned_qdot_raw`` using task-space motion similarity
   and remaining arrival-time urgency (strictly prioritizing IBVS). Returns promptly to
   ``ARMED`` once ``arrival_time + hit_target_hold_margin_sec`` elapses.
5. ``STOPPING``:
   Entered on emergency faults or explicit deactivation. Publishes zero velocity and
   asynchronously requests ``/ur_driver/set_enabled(false)`` until the driver confirms
   ``DISABLED``, then transitions back to ``IDLE``.

Online Jacobian Adaptation (RLS)
--------------------------------
* When ``online_jacobian_update.update_only_in_il_only`` is ``false``, updates each
  camera's 2x6 image Jacobian block independently across both ``ARMED`` and ``ACTIVE``
  whenever valid racket pixel motion and sufficient joint displacement accumulate.
* Protected by timestamp interpolation against ``/q_robot``, bounded covariance,
  step/residual outlier rejection, and per-camera rank-collapse rollback.

ROS 2 Services
--------------
* ``/ibvs_blend/set_pre_enable`` (SetBool): ``IDLE -> PRE_ENABLE`` (zero heartbeat)
* ``/ibvs_blend/set_active``     (SetBool): ``PRE_ENABLE -> ARMED`` (enables IL + IBVS)
* ``/ibvs_blend/reset_stop``     (Trigger): Clears a latched emergency stop while ``IDLE``
* ``/ibvs_blend/save_jacobian``  (Trigger): Saves the online-refined Jacobian YAML
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from time import monotonic, monotonic_ns, perf_counter
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger
import yaml

from mpc_pkg.ibvs.adaptive_camera import (
    parse_points,
    parse_targets,
    required_cameras,
    rows,
    vector,
)
from mpc_pkg.ibvs.ibvs_controller import IBVSController
from mpc_pkg.ibvs.motion_blending import (
    BlendConfig,
    BlendDecision,
    DOF,
    FirstOrderLowPass,
    MotionBlender,
)
from mpc_pkg.ibvs.online_jacobian_estimator import JOINTS, OnlineJacobianEstimator

CAMERAS = ("cam1", "cam2")
VALID_CAMERA_MODES = ("both", "either", "cam1", "cam2")

# UR driver modes during which the driver owns joint-space positioning (e.g., moveJ).
# The blend controller yields to IDLE without aborting the driver's positioning motion.
DRIVER_POSITIONING_MODES = (
    "INITIALIZING",
    "INITIAL_STOPPING",
    "WARMUP",
    "WARMUP_STOPPING",
)

ZERO_VELOCITY = np.zeros(DOF, dtype=float)
NS_PER_SEC = 1_000_000_000
DRIVER_FRESHNESS_SEC = 1.0
DISABLE_RETRY_INTERVAL_SEC = 0.5
DISABLE_WARN_INTERVAL_SEC = 2.0


class Phase(str, Enum):
    """Top-level lifecycle states of the hybrid blend controller."""

    IDLE = "IDLE"
    PRE_ENABLE = "PRE_ENABLE"
    ARMED = "ARMED"
    ACTIVE = "ACTIVE"
    STOPPING = "STOPPING"


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy/Enum objects into strict JSON-serializable Python values."""
    if isinstance(value, Enum):
        return json_safe(value.value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


# -----------------------------------------------------------------------------
# Configuration Dataclasses (Immutable After Startup)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineJacobianConfig:
    """Hyperparameters and safety guards for continuous per-camera RLS updates."""

    enabled: bool
    update_only_in_il_only: bool
    forgetting: float
    initial_covariance_after_load: float
    min_covariance: float
    max_covariance: float | None
    process_noise: float
    min_il_command_norm_rad_s: float
    max_pair_gap_sec: float
    max_joint_sync_gap_sec: float
    max_joint_step_rad: float
    max_pixel_step_px: float
    max_residual_px: float
    autosave_on_shutdown: bool


@dataclass(frozen=True)
class SafetyConfig:
    """Unified command-conditioning limits matching act_pkg/filter_node.py."""

    control_hz: float
    status_publish_hz: float
    action_lowpass_hz: float
    velocity_limit: np.ndarray
    acceleration_limit: np.ndarray


@dataclass(frozen=True)
class LearningInputConfig:
    """Subscription and staleness policy for upstream imitation learning commands."""

    topic: str
    command_timeout_sec: float
    latch_stop_on_invalid_payload: bool


@dataclass(frozen=True)
class TimingConfig:
    """Freshness windows, tracking grace periods, and prediction acceptance gates."""

    motion_image_age_sec: float
    motion_joint_age_sec: float
    tracking_loss_grace_sec: float
    valid_recovery_frames: int
    prediction_max_age_sec: float
    prediction_tracking_lag_sec: float
    time_min_sec: float
    time_max_sec: float
    required_prediction_frames: int
    target_hold_margin_sec: float


# -----------------------------------------------------------------------------
# Runtime State Dataclasses (Mutable Per-Tick / Per-Callback State)
# -----------------------------------------------------------------------------


@dataclass
class CameraJacobianAnchor:
    """Per-camera baseline sample used to accumulate (dq, ds) pairs across frames."""

    stamp_ns: int
    q: np.ndarray
    pixel_uv: np.ndarray


@dataclass
class CameraPredictionState:
    """Per-camera adaptive trajectory prediction and target-commitment state."""

    valid_frames: int = 0
    accepted: bool = False
    reason: str = "NO_PREDICTION"
    target_pixels: np.ndarray | None = None
    arrival_sec: float | None = None
    arrival_stamp_mono: float | None = None
    last_pred_mono: float | None = None
    commit_deadline_mono: float | None = None

    def reset(self) -> None:
        self.valid_frames = 0
        self.accepted = False
        self.reason = "NO_PREDICTION"
        self.target_pixels = None
        self.arrival_sec = None
        self.arrival_stamp_mono = None
        self.last_pred_mono = None
        self.commit_deadline_mono = None

    def clear_uncommitted(self, reason: str) -> None:
        """Reset arming progress unless this camera currently holds a committed target."""
        self.accepted = False
        self.reason = reason
        if self.commit_deadline_mono is None:
            self.valid_frames = 0
            self.target_pixels = None
            self.arrival_sec = None
            self.arrival_stamp_mono = None

    def is_prediction_fresh(self, now_mono: float, max_age_sec: float) -> bool:
        return self.last_pred_mono is not None and (now_mono - self.last_pred_mono) <= max_age_sec

    def is_committed(self, now_mono: float) -> bool:
        return (
            self.target_pixels is not None
            and self.commit_deadline_mono is not None
            and now_mono <= self.commit_deadline_mono
        )

    def remaining_arrival_sec(self, now_mono: float) -> float | None:
        """Continuously count down estimated arrival time between prediction frames."""
        if self.arrival_sec is None or self.arrival_stamp_mono is None:
            return None
        elapsed = max(0.0, now_mono - self.arrival_stamp_mono)
        return max(0.0, self.arrival_sec - elapsed)


@dataclass
class DriverState:
    """Latest UR driver status and joint-state buffer."""

    enabled: bool = False
    mode: str | None = None
    last_enabled_ns: int | None = None
    last_mode_ns: int | None = None
    last_joint_ns: int | None = None
    latest_q: np.ndarray | None = None
    latest_qd: np.ndarray | None = None
    # Timestamped ring buffer enabling linear interpolation of q(t) at image stamps.
    joint_history: deque[tuple[int, np.ndarray]] = field(
        default_factory=lambda: deque(maxlen=512)
    )


@dataclass
class TrackingState:
    """Latest stereo racket visual tracking state and loss/recovery timers."""

    last_image_ns: int | None = None
    last_stamp_ns: int | None = None
    latest_racket_pixels: np.ndarray | None = None
    valid_cameras: tuple[str, ...] = ()
    valid: bool = False
    invalid_since_mono: float | None = None
    hold_since_mono: float | None = None
    hold_reason: str | None = None
    consecutive_valid: int = 0
    last_error: str | None = None
    detection_failures: int = 0
    parse_failures: int = 0
    last_processing_ms: float | None = None


@dataclass
class OnlineJacobianState:
    """Per-camera RLS anchors and online adaptation diagnostics."""

    anchors: dict[str, CameraJacobianAnchor | None] = field(
        default_factory=lambda: {cam: None for cam in CAMERAS}
    )
    updates: int = 0
    rejected: int = 0
    last_residual_px: float | None = None

    def reset_anchors(self, camera: str | None = None) -> None:
        if camera is None:
            for cam in CAMERAS:
                self.anchors[cam] = None
        elif camera in self.anchors:
            self.anchors[camera] = None


@dataclass
class StopState:
    """Bookkeeping for asynchronous UR driver shutdown during STOPPING."""

    started_mono: float | None = None
    disable_future: Any = None
    last_request_mono: float = -1e9
    accepted: bool = False
    error: str | None = None


# -----------------------------------------------------------------------------
# Main ROS 2 Node
# -----------------------------------------------------------------------------


class IBVSBlendControlNode(Node):
    """Hybrid IBVS + Imitation Learning controller with online Jacobian updates & LPF."""

    def __init__(self) -> None:
        super().__init__("ibvs_blend_control_node")

        config_path = Path(
            self.declare_parameter(
                "config_path", "/workspace/src/mpc_pkg/config/ibvs_blend.yaml"
            ).value
        )
        grace_override = float(
            self.declare_parameter("tracking_loss_grace_sec", -1.0).value
        )

        # 1. Load and validate YAML configuration.
        raw_config = self._load_yaml_config(config_path)
        self._init_config(raw_config, grace_override)

        # 2. Construct core algorithmic components (RLS estimator, IBVS law, blender, LPF).
        self._init_controllers()

        # 3. Initialize mutable state containers.
        self._init_runtime_state()

        # 4. Set up ROS 2 publishers, subscriptions, services, and timers.
        self._init_ros_interfaces(tracking_topic=raw_config["runtime"]["tracking_topic"])

        # 5. Load calibrated Jacobian YAML (if available) and start periodic timers.
        self._load_calibration()
        self.control_timer = self.create_timer(1.0 / self.safety_cfg.control_hz, self.control_tick)
        self.diagnostic_timer = self.create_timer(
            1.0 / self.safety_cfg.status_publish_hz, self.publish_status
        )

        self.get_logger().info(
            f"IBVS+IL Blend Controller ready in IDLE | rate={self.safety_cfg.control_hz:.1f}Hz | "
            f"status={self.safety_cfg.status_publish_hz:.1f}Hz | "
            f"required_cam={self.required_cam_ibvs} | "
            f"calibrated={self._calibrated_cameras()} | "
            f"hold_margin={self.timing_cfg.target_hold_margin_sec:.2f}s | "
            f"sim_space={self.blend_config.similarity_space} | "
            f"lpf={self.safety_cfg.action_lowpass_hz:.1f}Hz | "
            f"online_jac_update={self.jac_cfg.enabled} "
            f"(il_only={self.jac_cfg.update_only_in_il_only}, rho={self.jac_cfg.forgetting})"
        )

    # -------------------------------------------------------------------------
    # Initialization Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _load_yaml_config(config_path: Path) -> dict[str, Any]:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"Expected root mapping in {config_path}")
        return config

    @staticmethod
    def _parse_joint_limits(values: Any) -> np.ndarray:
        limits = np.asarray(values, dtype=float)
        if limits.shape != (DOF,) or not np.isfinite(limits).all() or np.any(limits <= 0.0):
            raise ValueError(f"{DOF} positive finite joint limits are required")
        return limits

    def _init_config(self, config: dict[str, Any], grace_override: float) -> None:
        self.cfg = config["ibvs_control"]
        adaptive_cfg = config.get("adaptive_target", {})
        safety_raw = config.get("safety_filter", {})
        warmup_cfg = config.get("warmup", {})
        il_raw = config.get("learning_input", {})
        blend_raw = config.get("blending", {})
        jac_raw = config.get("online_jacobian_update", {})

        self.required_cam_ibvs = str(self.cfg.get("required_cam_ibvs", "either")).strip().lower()
        if self.required_cam_ibvs not in VALID_CAMERA_MODES:
            raise ValueError(f"Invalid required_cam_ibvs: {self.required_cam_ibvs}")

        self.calibration_path = Path(
            warmup_cfg.get(
                "jacobian_file",
                "/workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml",
            )
        )
        self.require_calibrated_on_pre_enable = bool(
            self.cfg.get("require_calibrated_jacobian_on_pre_enable", True)
        )

        # Online RLS Jacobian adaptation configuration.
        max_pair_gap = float(
            jac_raw.get("max_pair_gap_sec", self.cfg.get("max_pair_gap_sec", 0.10))
        )
        raw_max_cov = jac_raw.get("max_covariance", 25.0)
        self.jac_cfg = OnlineJacobianConfig(
            enabled=bool(jac_raw.get("enabled", True)),
            update_only_in_il_only=bool(jac_raw.get("update_only_in_il_only", False)),
            forgetting=float(jac_raw.get("forgetting", self.cfg["forgetting"])),
            initial_covariance_after_load=float(
                jac_raw.get("initial_covariance_after_load", 1.0)
            ),
            min_covariance=float(jac_raw.get("min_covariance", 0.01)),
            max_covariance=None if raw_max_cov is None else float(raw_max_cov),
            process_noise=float(jac_raw.get("process_noise", 0.001)),
            min_il_command_norm_rad_s=float(jac_raw.get("min_il_command_norm_rad_s", 0.02)),
            max_pair_gap_sec=max_pair_gap,
            max_joint_sync_gap_sec=float(
                jac_raw.get("max_joint_sync_gap_sec", min(0.05, max_pair_gap))
            ),
            max_joint_step_rad=float(jac_raw.get("max_joint_step_rad", 0.314)),
            max_pixel_step_px=float(jac_raw.get("max_pixel_step_px", 80.0)),
            max_residual_px=float(jac_raw.get("max_residual_px", 35.0)),
            autosave_on_shutdown=bool(jac_raw.get("autosave_on_shutdown", False)),
        )

        # Safety filter configuration (matching act_pkg/filter_node.py).
        self.safety_cfg = SafetyConfig(
            control_hz=float(self.cfg.get("control_hz", 100.0)),
            status_publish_hz=float(self.cfg.get("status_publish_hz", 10.0)),
            action_lowpass_hz=float(
                safety_raw.get(
                    "action_lowpass_hz",
                    self.cfg.get("joint_velocity_lowpass_hz", 10.0),
                )
            ),
            velocity_limit=self._parse_joint_limits(
                safety_raw.get("maximum_joint_velocity", [3.14] * DOF)
            ),
            acceleration_limit=self._parse_joint_limits(
                safety_raw.get("maximum_joint_acceleration", [4.71] * DOF)
            ),
        )

        # Upstream imitation learning input configuration.
        self.il_cfg = LearningInputConfig(
            topic=str(il_raw.get("topic", "/learned_qdot_raw")),
            command_timeout_sec=float(il_raw.get("command_timeout_sec", 0.50)),
            latch_stop_on_invalid_payload=bool(
                il_raw.get("latch_stop_on_invalid_payload", True)
            ),
        )

        # Motion blending configuration.
        tool_offset = tuple(float(v) for v in blend_raw.get("tool_offset_m", [0.0, 0.0, 0.0]))
        if len(tool_offset) != 3:
            raise ValueError("blending.tool_offset_m must have 3 elements [x, y, z]")
        self.blend_config = BlendConfig(
            similarity_space=str(blend_raw.get("similarity_space", "ee_3d")).strip().lower(),
            tool_offset_m=tool_offset,
            arrival_near_sec=float(blend_raw.get("arrival_near_sec", 0.30)),
            arrival_far_sec=float(blend_raw.get("arrival_far_sec", 1.20)),
            time_weight_min=float(blend_raw.get("time_weight_min", 0.55)),
            il_max_weight=float(blend_raw.get("il_max_weight", 0.45)),
            min_cosine_similarity=float(blend_raw.get("min_cosine_similarity", 0.0)),
            magnitude_weight=float(blend_raw.get("magnitude_weight", 0.30)),
            min_ibvs_speed=float(blend_raw.get("min_ibvs_speed", 1e-3)),
            min_il_speed=float(blend_raw.get("min_il_speed", 1e-3)),
            weight_lowpass_hz=float(blend_raw.get("weight_lowpass_hz", 15.0)),
            hold_zero_on_target_reached=bool(
                blend_raw.get("hold_zero_on_target_reached", True)
            ),
            il_weight_when_target_reached=float(
                blend_raw.get("il_weight_when_target_reached", 0.0)
            ),
        )
        self.fallback_to_il_on_tracking_loss = bool(
            blend_raw.get("fallback_to_il_on_tracking_loss", False)
        )

        # Sensor freshness, grace periods, and prediction windows.
        max_data_age = float(self.cfg["max_data_age_sec"])
        motion_image_age = min(max_data_age, 0.35)
        motion_joint_age = min(max_data_age, 0.25)
        raw_grace = (
            float(self.cfg.get("tracking_loss_grace_sec", 0.05))
            if grace_override < 0.0
            else grace_override
        )
        default_pred_age = max(0.35, float(adaptive_cfg.get("max_tracking_age_sec", 0.15)))
        pred_max_age = min(
            float(adaptive_cfg.get("hit_prediction_max_age_sec", default_pred_age)),
            0.50,
        )
        self.timing_cfg = TimingConfig(
            motion_image_age_sec=motion_image_age,
            motion_joint_age_sec=motion_joint_age,
            tracking_loss_grace_sec=min(raw_grace, motion_image_age),
            valid_recovery_frames=max(2, int(self.cfg.get("valid_recovery_frames", 2))),
            prediction_max_age_sec=pred_max_age,
            prediction_tracking_lag_sec=max(pred_max_age, 0.25),
            time_min_sec=float(adaptive_cfg.get("time_min_to_target", 0.001)),
            time_max_sec=float(adaptive_cfg.get("time_max_to_target", 2.0)),
            required_prediction_frames=max(
                2, int(adaptive_cfg.get("hit_arm_valid_frames", 2))
            ),
            # Short post-arrival hold (0.25 s default) so control returns quickly to IL.
            target_hold_margin_sec=float(
                adaptive_cfg.get("hit_target_hold_margin_sec", 0.25)
            ),
        )
        self._validate_timing(raw_grace)

    def _validate_timing(self, raw_grace: float) -> None:
        """Fail fast on invalid rates, Nyquist violations, or inverted timing windows."""
        strictly_positive = (
            self.safety_cfg.control_hz,
            self.safety_cfg.status_publish_hz,
            self.safety_cfg.action_lowpass_hz,
            self.il_cfg.command_timeout_sec,
            self.timing_cfg.motion_image_age_sec,
            self.timing_cfg.motion_joint_age_sec,
            self.timing_cfg.prediction_max_age_sec,
            self.timing_cfg.time_min_sec,
            self.timing_cfg.time_max_sec,
            self.timing_cfg.target_hold_margin_sec,
            self.jac_cfg.initial_covariance_after_load,
            self.jac_cfg.max_pair_gap_sec,
            self.jac_cfg.max_joint_sync_gap_sec,
            self.jac_cfg.max_joint_step_rad,
            self.jac_cfg.max_pixel_step_px,
            self.jac_cfg.max_residual_px,
        )
        if (
            any(not math.isfinite(v) or v <= 0.0 for v in strictly_positive)
            or self.timing_cfg.time_min_sec >= self.timing_cfg.time_max_sec
        ):
            raise ValueError("Invalid control, filter, prediction, or Jacobian timing parameters")
        if self.safety_cfg.action_lowpass_hz >= 0.5 * self.safety_cfg.control_hz:
            raise ValueError(
                f"action_lowpass_hz ({self.safety_cfg.action_lowpass_hz}) must be strictly "
                f"below Nyquist ({0.5 * self.safety_cfg.control_hz} Hz)"
            )
        if not math.isfinite(raw_grace) or raw_grace < 0.0:
            raise ValueError("tracking_loss_grace_sec must be finite and non-negative")

    def _init_controllers(self) -> None:
        self.estimator = OnlineJacobianEstimator(
            forgetting=self.jac_cfg.forgetting,
            covariance=self.cfg["covariance"],
            min_motion=self.cfg["min_joint_motion_rad"],
            min_covariance=self.jac_cfg.min_covariance,
            max_covariance=self.jac_cfg.max_covariance,
            process_noise=self.jac_cfg.process_noise,
        )
        self.controller = IBVSController(
            self.cfg["gain"],
            self.cfg["damping"],
            self.cfg["max_joint_velocity_rad_s"],
            self.cfg["tolerance_px"],
        )
        self.blender = MotionBlender(self.blend_config)
        self.command_lpf = FirstOrderLowPass(
            self.safety_cfg.action_lowpass_hz, ZERO_VELOCITY.copy()
        )

    def _init_runtime_state(self) -> None:
        # Lifecycle state machine.
        self.phase = Phase.IDLE
        self.control_mode = "IDLE"
        self.reason = "STARTUP"
        self.stop_latched = False
        self.loaded_calibration = False
        self.hit_cycle_count = 0
        self.target_reached_in_cycle = False
        self.armed_since_mono: float | None = None

        # Grouped sensor and subsystem states.
        self.driver = DriverState()
        self.tracking = TrackingState()
        self.jac_state = OnlineJacobianState()
        self.stop_state = StopState()

        # Latest raw IL velocity command.
        self.latest_il_raw: np.ndarray | None = None
        self.latest_il_mono_ns: int | None = None

        # Adaptive ball-trajectory prediction state.
        self.camera_state: dict[str, CameraPredictionState] = {
            cam: CameraPredictionState() for cam in CAMERAS
        }
        self.manual_target_pixels: np.ndarray | None = None
        self.active_cameras: tuple[str, ...] = ()
        self.prediction_stamp_ns: int | None = None
        self.prediction_received_mono: float | None = None
        self.prediction_enabled = False
        self.prediction_reason = "NO_PREDICTION"
        self.accepted_target_updates = 0
        self.holding_committed_target = False

        # Command execution and telemetry state.
        self.last_command = ZERO_VELOCITY.copy()
        self.last_control_mono_ns: int = monotonic_ns()
        self.last_error_px: float | None = None
        self.last_control_processing_ms: float | None = None
        self.last_publish_mono: float | None = None
        self.max_publish_gap_ms = 0.0
        self.last_armed_log_mono = 0.0
        self.last_disabled_pred_warn_mono = 0.0

        self.last_ibvs_qdot: np.ndarray | None = None
        self.last_decision: BlendDecision | None = None
        self.last_arrival_sec: float | None = None
        self.last_filter_clipped = False

    def _init_ros_interfaces(self, tracking_topic: str) -> None:
        # Publishers.
        self.cmd_pub = self.create_publisher(Float64MultiArray, "/robot_qdot_cmd", 10)
        # Published ONLY while a valid IBVS target is active (phase == ACTIVE).
        self.ibvs_raw_pub = self.create_publisher(Float64MultiArray, "/ibvs_qdot_raw", 10)
        self.status_pub = self.create_publisher(String, "/ibvs_blend/control_status", 10)
        # Compatibility publishers required by ur_driver_node and learning monitors.
        self.armed_pub = self.create_publisher(Bool, "/learning_controller/armed", 10)
        self.filter_status_pub = self.create_publisher(
            String, "/learning_controller/filter_status", 10
        )

        # Subscriptions.
        self.joint_sub = self.create_subscription(
            JointState, "/q_robot", self.on_joint, qos_profile_sensor_data
        )
        self.il_raw_sub = self.create_subscription(
            Float64MultiArray, self.il_cfg.topic, self.on_learned_qdot, 10
        )
        self.tracking_sub = self.create_subscription(
            String, tracking_topic, self.on_tracking, qos_profile_sensor_data
        )
        self.manual_target_sub = self.create_subscription(
            String, "/ibvs/manual_target", self.on_manual_target, 10
        )
        self.prediction_sub = self.create_subscription(
            String, "/ibvs/adaptive_prediction", self.on_prediction, 10
        )
        self.driver_enabled_sub = self.create_subscription(
            Bool, "/ur_driver/enabled", self.on_driver_enabled, 10
        )
        self.driver_mode_sub = self.create_subscription(
            String, "/ur_driver/motion_mode", self.on_driver_mode, 10
        )

        # Service client & servers.
        self.disable_client = self.create_client(SetBool, "/ur_driver/set_enabled")
        self.set_pre_enable_srv = self.create_service(
            SetBool, "/ibvs_blend/set_pre_enable", self.on_set_pre_enable
        )
        self.set_active_srv = self.create_service(
            SetBool, "/ibvs_blend/set_active", self.on_set_active
        )
        self.reset_stop_srv = self.create_service(
            Trigger, "/ibvs_blend/reset_stop", self.on_reset_stop
        )
        self.save_jacobian_srv = self.create_service(
            Trigger, "/ibvs_blend/save_jacobian", self.on_save_calibration
        )

    def _load_calibration(self) -> None:
        """Load offline-calibrated image Jacobian and conservatively warm-start RLS P."""
        if not self.calibration_path.is_file():
            self.get_logger().warning(
                f"Calibrated Jacobian file not found: {self.calibration_path}. "
                "IBVS will remain inactive until a calibrated Jacobian is available."
            )
            return

        try:
            self.estimator.load_yaml(self.calibration_path)
            self.loaded_calibration = bool(self.estimator.loaded_cameras)

            # Warm-start covariance conservatively inside configured eigenvalue bounds so
            # online RLS smoothly adapts to J(q) drift without initial overshoot.
            init_cov = max(
                self.jac_cfg.initial_covariance_after_load,
                self.jac_cfg.min_covariance,
            )
            if self.jac_cfg.max_covariance is not None:
                init_cov = min(init_cov, self.jac_cfg.max_covariance)
            self.estimator.P = np.stack([np.eye(DOF) * init_cov for _ in CAMERAS])

            self.get_logger().info(
                f"Loaded Jacobian from {self.calibration_path}: "
                f"loaded={sorted(self.estimator.loaded_cameras)} "
                f"samples={self.estimator.camera_samples.tolist()} "
                f"ranks={self.estimator.camera_ranks} "
                f"(warm_start_P={init_cov}, "
                f"bounds=[{self.jac_cfg.min_covariance}, {self.jac_cfg.max_covariance}])"
            )
        except Exception as exc:
            self.get_logger().error(f"Failed to load calibration {self.calibration_path}: {exc}")

    def _reset_prediction_state(self) -> None:
        for state in self.camera_state.values():
            state.reset()
        self.holding_committed_target = False
        self.prediction_reason = "NO_PREDICTION"

    # -------------------------------------------------------------------------
    # Time, Camera Selection & Readiness Helpers
    # -------------------------------------------------------------------------

    def _now_ns(self) -> int:
        return self.get_clock().now().nanoseconds

    @staticmethod
    def _is_recent(
        stamp_ns: int | None,
        now_ns: int,
        max_age_sec: float,
        max_future_skew_sec: float = 0.02,
    ) -> bool:
        if stamp_ns is None:
            return False
        age_sec = (now_ns - stamp_ns) / NS_PER_SEC
        return -max_future_skew_sec <= age_sec <= max_age_sec

    def _is_driver_fresh(self, now_ns: int) -> bool:
        return self._is_recent(self.driver.last_enabled_ns, now_ns, DRIVER_FRESHNESS_SEC)

    def _il_age_sec(self, now_mono_ns: int | None = None) -> float | None:
        if self.latest_il_mono_ns is None:
            return None
        current_ns = monotonic_ns() if now_mono_ns is None else now_mono_ns
        return (current_ns - self.latest_il_mono_ns) * 1.0e-9

    def _get_fresh_il_command(self, now_mono_ns: int) -> tuple[np.ndarray | None, float | None]:
        """Return a copy of the latest IL qdot command if within the freshness timeout."""
        age_sec = self._il_age_sec(now_mono_ns)
        if (
            self.latest_il_raw is None
            or age_sec is None
            or not math.isfinite(age_sec)
            or age_sec < 0.0
            or age_sec > self.il_cfg.command_timeout_sec
        ):
            return None, age_sec
        return self.latest_il_raw.copy(), age_sec

    def _is_camera_calibrated(self, camera: str) -> bool:
        return self.estimator.ready(
            (camera,),
            self.cfg["min_samples"],
            self.cfg["min_excitation_rank"],
            loaded=self.loaded_calibration,
        )

    def _calibrated_cameras(self) -> tuple[str, ...]:
        return tuple(cam for cam in CAMERAS if self._is_camera_calibrated(cam))

    def _is_jacobian_ready(self) -> bool:
        return bool(self._select_cameras_for_mode(self._calibrated_cameras()))

    def _select_cameras_for_mode(self, available: tuple[str, ...]) -> tuple[str, ...]:
        """Filter available cameras against the configured `required_cam_ibvs` policy."""
        ordered = tuple(cam for cam in CAMERAS if cam in available)
        if self.required_cam_ibvs == "both":
            return CAMERAS if len(ordered) == 2 else ()
        if self.required_cam_ibvs == "either":
            return ordered
        return (self.required_cam_ibvs,) if self.required_cam_ibvs in ordered else ()

    def _is_stamp_aligned_with_tracking(self, pred_stamp_ns: int) -> bool:
        if self.tracking.last_stamp_ns is None:
            return False
        lag_sec = abs(self.tracking.last_stamp_ns - pred_stamp_ns) / NS_PER_SEC
        return lag_sec <= self.timing_cfg.prediction_tracking_lag_sec

    def _compute_commit_deadline(self, arrival_sec: float) -> float:
        """Compute monotonic deadline until which a confirmed intercept target is held."""
        hold_duration = min(
            max(
                arrival_sec + self.timing_cfg.target_hold_margin_sec,
                self.timing_cfg.prediction_max_age_sec,
            ),
            self.timing_cfg.time_max_sec + self.timing_cfg.target_hold_margin_sec,
        )
        return monotonic() + hold_duration

    def _ready_arm_cameras(self, now_mono: float) -> tuple[str, ...]:
        """Cameras that are calibrated, tracking, and have enough valid prediction frames."""
        ready = [
            cam
            for cam in CAMERAS
            if (
                self._is_camera_calibrated(cam)
                and cam in self.tracking.valid_cameras
                and self.camera_state[cam].target_pixels is not None
                and self.camera_state[cam].arrival_sec is not None
                and self.camera_state[cam].is_prediction_fresh(
                    now_mono, self.timing_cfg.prediction_max_age_sec
                )
                and self.camera_state[cam].valid_frames
                >= self.timing_cfg.required_prediction_frames
            )
        ]
        return self._select_cameras_for_mode(tuple(ready))

    def _committed_cameras(self, now_mono: float) -> tuple[str, ...]:
        committed = tuple(
            cam
            for cam in CAMERAS
            if self._is_camera_calibrated(cam) and self.camera_state[cam].is_committed(now_mono)
        )
        return self._select_cameras_for_mode(committed)

    def _target_cameras(self, now_mono: float) -> tuple[str, ...]:
        if self.phase == Phase.ACTIVE:
            return self._committed_cameras(now_mono)
        return tuple(
            cam
            for cam in CAMERAS
            if self.camera_state[cam].target_pixels is not None
            and self.camera_state[cam].is_prediction_fresh(
                now_mono, self.timing_cfg.prediction_max_age_sec
            )
        )

    def _assembled_target_vector(self) -> np.ndarray | None:
        """Pack available camera pixel targets into a 4-vector [u1, v1, u2, v2] (NaN if absent)."""
        if all(self.camera_state[cam].target_pixels is None for cam in CAMERAS):
            return None
        target_vec = np.full(4, np.nan, dtype=float)
        for cam in CAMERAS:
            pt = self.camera_state[cam].target_pixels
            if pt is not None:
                target_vec[rows((cam,))] = pt
        return target_vec

    def _joint_position_at(self, target_stamp_ns: int) -> np.ndarray | None:
        """Linearly interpolate (or nearest-match) 6-DOF joint state at an image timestamp."""
        if not self.driver.joint_history:
            return None

        newer_sample: tuple[int, np.ndarray] | None = None
        for stamp_ns, q in reversed(self.driver.joint_history):
            if stamp_ns == target_stamp_ns:
                return q.copy()
            if stamp_ns < target_stamp_ns:
                # Interpolate between bracketing samples when gap is small enough.
                if newer_sample is not None:
                    t_newer, q_newer = newer_sample
                    gap_sec = (t_newer - stamp_ns) / NS_PER_SEC
                    if 0.0 < gap_sec <= self.jac_cfg.max_pair_gap_sec:
                        alpha = (target_stamp_ns - stamp_ns) / float(t_newer - stamp_ns)
                        return ((1.0 - alpha) * q + alpha * q_newer).copy()
                # Otherwise accept nearest older sample within sync tolerance.
                if (target_stamp_ns - stamp_ns) / NS_PER_SEC <= self.jac_cfg.max_joint_sync_gap_sec:
                    return q.copy()
                return None
            newer_sample = (stamp_ns, q)

        oldest_stamp, oldest_q = self.driver.joint_history[0]
        if abs(oldest_stamp - target_stamp_ns) / NS_PER_SEC <= self.jac_cfg.max_joint_sync_gap_sec:
            return oldest_q.copy()
        return None

    # -------------------------------------------------------------------------
    # Continuous Per-Camera Online RLS Jacobian Adaptation
    # -------------------------------------------------------------------------

    def _can_update_jacobian_online(self) -> bool:
        """Check whether current robot and controller state permit online RLS updates."""
        if not self.jac_cfg.enabled:
            return False
        if not self.driver.enabled or self.driver.mode != "VELOCITY":
            return False
        if self.jac_cfg.update_only_in_il_only:
            return self.phase == Phase.ARMED and self.control_mode == "IL_ONLY"
        # Continuous adaptation across ARMED and ACTIVE (IL_ONLY, BLENDED, IBVS_ONLY).
        return self.phase in (Phase.ARMED, Phase.ACTIVE)

    def _maybe_update_jacobian_online(
        self, stamp_ns: int, points: dict[str, np.ndarray]
    ) -> None:
        """Feed valid per-camera (dq, ds) pairs into independent 2x6 RLS blocks."""
        if not self._can_update_jacobian_online():
            self.jac_state.reset_anchors()
            return

        q_curr = self._joint_position_at(stamp_ns)
        if q_curr is None:
            return

        cmd_norm = float(np.linalg.norm(self.last_command))
        for cam_idx, cam in enumerate(CAMERAS):
            if cam in points:
                self._update_camera_jacobian(cam_idx, cam, stamp_ns, q_curr, points[cam], cmd_norm)

    def _update_camera_jacobian(
        self,
        cam_idx: int,
        cam: str,
        stamp_ns: int,
        q_curr: np.ndarray,
        raw_point: np.ndarray,
        cmd_norm: float,
    ) -> None:
        """Accumulate motion for one camera and perform a guarded RLS update when excited."""
        pt = np.asarray(raw_point, dtype=float)
        if pt.shape != (2,) or not np.isfinite(pt).all():
            return

        anchor = self.jac_state.anchors[cam]
        if anchor is None:
            self.jac_state.anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())
            return

        dt_sec = (stamp_ns - anchor.stamp_ns) / NS_PER_SEC
        if dt_sec <= 0.0:
            return
        if dt_sec > self.jac_cfg.max_pair_gap_sec:
            # Anchor expired before enough motion accumulated; re-anchor at current sample.
            self.jac_state.anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())
            return

        dq = q_curr - anchor.q
        dq_norm = float(np.linalg.norm(dq))
        if not np.isfinite(dq).all() or dq_norm > self.jac_cfg.max_joint_step_rad:
            self.jac_state.anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())
            self.jac_state.rejected += 1
            return

        # Keep anchor fixed until cumulative joint motion exceeds the excitation threshold.
        if dq_norm < self.estimator.min_motion:
            return

        # In IL-only mode, ignore small stationary drift when the policy is idle.
        if self.jac_cfg.update_only_in_il_only and cmd_norm < self.jac_cfg.min_il_command_norm_rad_s:
            self.jac_state.anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())
            return

        # Step is ready to evaluate; advance anchor regardless of whether outlier guards pass.
        ds_cam = pt - anchor.pixel_uv
        self.jac_state.anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())

        if not np.isfinite(ds_cam).all() or float(np.linalg.norm(ds_cam)) > self.jac_cfg.max_pixel_step_px:
            self.jac_state.rejected += 1
            return

        row_slice = slice(2 * cam_idx, 2 * cam_idx + 2)

        # Reject gross visual outliers (e.g., marker swaps) once this camera is calibrated.
        residual: float | None = None
        if self._is_camera_calibrated(cam):
            pred_ds = self.estimator.J[row_slice] @ dq
            residual = float(np.linalg.norm(ds_cam - pred_ds))
            if not math.isfinite(residual) or residual > self.jac_cfg.max_residual_px:
                self.jac_state.rejected += 1
                return

        ds_full = np.zeros(4, dtype=float)
        ds_full[row_slice] = ds_cam
        camera_mask = (cam_idx == 0, cam_idx == 1)

        # Snapshot only this camera's state so a rank-collapse rollback never affects the other.
        j_backup = self.estimator.J[row_slice].copy()
        p_backup = self.estimator.P[cam_idx].copy()
        info_backup = self.estimator.information[cam_idx].copy()
        samples_backup = int(self.estimator.camera_samples[cam_idx])

        if not self.estimator.update(dq, ds_full, camera_mask):
            return

        updated_block = self.estimator.J[row_slice]
        if not np.isfinite(updated_block).all() or np.linalg.matrix_rank(updated_block) < 2:
            self.estimator.J[row_slice] = j_backup
            self.estimator.P[cam_idx] = p_backup
            self.estimator.information[cam_idx] = info_backup
            self.estimator.camera_samples[cam_idx] = samples_backup
            self.jac_state.rejected += 1
            return

        self.jac_state.updates += 1
        if residual is not None:
            self.jac_state.last_residual_px = residual

    # -------------------------------------------------------------------------
    # ROS 2 Subscriptions
    # -------------------------------------------------------------------------

    def on_driver_enabled(self, msg: Bool) -> None:
        self.driver.enabled = bool(msg.data)
        self.driver.last_enabled_ns = self._now_ns()
        if not self.driver.enabled and self.phase in (Phase.ARMED, Phase.ACTIVE):
            self._begin_stop("DRIVER_DISABLED", latch=False)

    def on_driver_mode(self, msg: String) -> None:
        self.driver.mode = msg.data
        self.driver.last_mode_ns = self._now_ns()
        if msg.data in DRIVER_POSITIONING_MODES and self.phase in (
            Phase.PRE_ENABLE,
            Phase.ARMED,
            Phase.ACTIVE,
        ):
            self.get_logger().warning(
                f"UR driver entered {msg.data}; returning blend controller to IDLE "
                "without aborting moveJ."
            )
            self._yield_to_driver_positioning()

    def on_joint(self, msg: JointState) -> None:
        if len(msg.position) != DOF:
            return
        if msg.name:
            if any(name not in msg.name for name in JOINTS):
                return
            indices = [msg.name.index(name) for name in JOINTS]
        else:
            indices = list(range(DOF))

        q = np.asarray([msg.position[i] for i in indices], dtype=float)
        if not np.isfinite(q).all():
            return

        now_ns = self._now_ns()
        stamp_ns = int(msg.header.stamp.sec) * NS_PER_SEC + int(msg.header.stamp.nanosec)
        if stamp_ns <= 0:
            stamp_ns = now_ns

        self.driver.latest_q = q
        if len(msg.velocity) == DOF:
            qd = np.asarray([msg.velocity[i] for i in indices], dtype=float)
            if np.isfinite(qd).all():
                self.driver.latest_qd = qd
        self.driver.last_joint_ns = now_ns

        if not self.driver.joint_history or stamp_ns > self.driver.joint_history[-1][0]:
            self.driver.joint_history.append((stamp_ns, q.copy()))

    def on_learned_qdot(self, message: Float64MultiArray) -> None:
        vector_in = np.asarray(message.data, dtype=float)
        if vector_in.shape != (DOF,) or not np.all(np.isfinite(vector_in)):
            if self.il_cfg.latch_stop_on_invalid_payload and self.phase in (
                Phase.ARMED,
                Phase.ACTIVE,
            ):
                self._begin_stop("INVALID_LEARNED_QDOT_PAYLOAD", latch=True)
            else:
                self.get_logger().warning("Ignoring non-finite or malformed /learned_qdot_raw")
            return
        self.latest_il_raw = vector_in.copy()
        self.latest_il_mono_ns = monotonic_ns()

    def _invalidate_tracking(self, reason: str, *, reset_jacobian: bool = True) -> None:
        self.tracking.valid = False
        self.tracking.consecutive_valid = 0
        self.tracking.valid_cameras = ()
        self.tracking.last_error = reason
        if reset_jacobian:
            self.jac_state.reset_anchors()
        if self.tracking.invalid_since_mono is None:
            self.tracking.invalid_since_mono = monotonic()

    def on_tracking(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            stamp_ns = int(data["stamp_ns"])
            if stamp_ns <= 0 or (
                self.tracking.last_stamp_ns is not None
                and stamp_ns <= self.tracking.last_stamp_ns
            ):
                return

            now_ns = self._now_ns()
            self.tracking.last_stamp_ns = stamp_ns
            if not self._is_recent(stamp_ns, now_ns, self.timing_cfg.motion_image_age_sec):
                self._invalidate_tracking("TRACKING_STAMP_STALE", reset_jacobian=True)
                return

            points = parse_points(data, "racket")
            self.tracking.valid_cameras = tuple(cam for cam in CAMERAS if cam in points)

            # Update each visible camera's RLS block independently, even if
            # required_cam_ibvs == "both" and the other camera momentarily dropped out.
            if points:
                self._maybe_update_jacobian_online(stamp_ns, points)

            if not required_cameras(self.required_cam_ibvs, self.tracking.valid_cameras):
                self.tracking.detection_failures += 1
                self._invalidate_tracking("REQUIRED_CAMERA_MISSING", reset_jacobian=False)
                return

            self.tracking.latest_racket_pixels = vector(points)
            self.tracking.last_image_ns = now_ns
            self.tracking.valid = True
            self.tracking.invalid_since_mono = None
            self.tracking.consecutive_valid += 1
            self.tracking.last_error = None
            self.tracking.last_processing_ms = max(
                float(data.get(cam, {}).get("processing_ms", 0.0)) for cam in CAMERAS
            )
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            self.tracking.parse_failures += 1
            self._invalidate_tracking(f"INVALID_TRACKING: {exc}", reset_jacobian=True)

    def on_manual_target(self, msg: String) -> None:
        try:
            self.manual_target_pixels = vector(parse_targets(json.loads(msg.data)))
        except (ValueError, KeyError, TypeError, IndexError):
            pass

    def on_prediction(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            stamp_ns = int(data["stamp_ns"])
            if stamp_ns <= 0 or (
                self.prediction_stamp_ns is not None and stamp_ns <= self.prediction_stamp_ns
            ):
                return

            received_mono = monotonic()
            self.prediction_stamp_ns = stamp_ns
            self.prediction_received_mono = received_mono
            self.prediction_enabled = bool(data.get("enabled", False))

            if not self.prediction_enabled:
                if received_mono - self.last_disabled_pred_warn_mono > 5.0:
                    self.last_disabled_pred_warn_mono = received_mono
                    self.get_logger().info(
                        "Adaptive prediction disabled (IBVS standby; IL-only filter active)."
                    )
                self._reject_all_cameras("PREDICTION_DISABLED", rearm_if_active=True)
                return

            now_ns = self._now_ns()
            if not self._is_recent(stamp_ns, now_ns, self.timing_cfg.prediction_max_age_sec):
                age_ms = (now_ns - stamp_ns) / 1e6
                limit_ms = self.timing_cfg.prediction_max_age_sec * 1000.0
                self._reject_all_cameras(
                    f"PREDICTION_STALE ({age_ms:.0f}ms > {limit_ms:.0f}ms)",
                    rearm_if_active=False,
                )
                return

            if not self._is_stamp_aligned_with_tracking(stamp_ns):
                self._reject_all_cameras("PREDICTION_TRACKING_MISMATCH", rearm_if_active=False)
                return

            # Ignore predictions received before entering ARMED to prevent stale triggers.
            if self.phase in (Phase.ARMED, Phase.ACTIVE) and (
                self.armed_since_mono is None or received_mono <= self.armed_since_mono
            ):
                self._reject_all_cameras("PREDICTION_BEFORE_ARMING", rearm_if_active=False)
                return

            cameras_payload = data.get("cameras", {})
            accepted_this_frame = [
                cam
                for cam in CAMERAS
                if self._evaluate_camera_prediction(
                    cam, cameras_payload.get(cam, {}), received_mono
                )
            ]

            if self._select_cameras_for_mode(tuple(accepted_this_frame)):
                self.prediction_reason = "ACCEPTED"
                self.accepted_target_updates += 1
                if self.phase == Phase.ACTIVE:
                    self.holding_committed_target = False
            else:
                self.prediction_reason = (
                    f"cam1={self.camera_state['cam1'].reason}, "
                    f"cam2={self.camera_state['cam2'].reason}"
                )
                if self.phase == Phase.ACTIVE:
                    self.holding_committed_target = True

        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            self._reject_all_cameras(f"PARSE_ERROR: {exc}", rearm_if_active=False)

    def _evaluate_camera_prediction(
        self, camera: str, item: dict[str, Any], received_mono: float
    ) -> bool:
        """Validate one camera's predicted intercept pixel and arrival time."""
        st = self.camera_state[camera]

        if not self._is_camera_calibrated(camera):
            st.clear_uncommitted("UNCALIBRATED_CAMERA")
            return False

        if not item.get("target_accepted"):
            upstream_reason = str(item.get("rejection_reason") or "TARGET_NOT_ACCEPTED")
            st.clear_uncommitted(upstream_reason)
            return False

        arrival = float(item["time_to_target_sec"])
        point = np.asarray(item["target"], dtype=float)
        if not math.isfinite(arrival) or not (
            self.timing_cfg.time_min_sec < arrival <= self.timing_cfg.time_max_sec
        ):
            st.clear_uncommitted("ARRIVAL_OUTSIDE_WINDOW")
            return False

        if point.shape != (2,) or not np.isfinite(point).all():
            st.clear_uncommitted("INVALID_TARGET_COORDS")
            return False

        st.accepted = True
        st.reason = "ACCEPTED"
        st.target_pixels = point.copy()
        st.arrival_sec = arrival
        st.arrival_stamp_mono = received_mono
        st.last_pred_mono = received_mono
        st.valid_frames += 1

        # Refresh commitment deadline while ACTIVE so continuous trajectory updates extend
        # or tighten the intercept window cleanly.
        if self.phase == Phase.ACTIVE and (
            st.commit_deadline_mono is not None
            or st.valid_frames >= self.timing_cfg.required_prediction_frames
        ):
            st.commit_deadline_mono = self._compute_commit_deadline(arrival)

        return True

    def _reject_all_cameras(self, reason: str, *, rearm_if_active: bool) -> None:
        for state in self.camera_state.values():
            state.clear_uncommitted(reason)

        if self.phase == Phase.ACTIVE:
            if rearm_if_active:
                self._return_to_armed(f"PREDICTION_REARM: {reason}")
            else:
                self.holding_committed_target = True

        self.prediction_reason = reason

    # -------------------------------------------------------------------------
    # Safety & Readiness Gates
    # -------------------------------------------------------------------------

    def _pre_enable_failure(self, now_ns: int) -> str | None:
        """Conditions that must pass before transitioning IDLE -> PRE_ENABLE."""
        if self.stop_latched:
            return "STOP_LATCHED_CALL_RESET_STOP"
        if self.phase != Phase.IDLE:
            return f"PHASE_{self.phase.value}"
        if self.driver.mode in DRIVER_POSITIONING_MODES:
            return "DRIVER_POSITIONING"
        if self.driver.enabled or self.driver.mode != "DISABLED":
            return "DRIVER_NOT_DISABLED"
        if not self._is_driver_fresh(now_ns) or not self._is_recent(
            self.driver.last_mode_ns, now_ns, DRIVER_FRESHNESS_SEC
        ):
            return "DRIVER_STATUS_STALE"
        if self.require_calibrated_on_pre_enable and not self._is_jacobian_ready():
            return "CALIBRATION_NOT_READY"
        if not self._is_recent(
            self.driver.last_joint_ns, now_ns, self.timing_cfg.motion_joint_age_sec
        ):
            return "JOINT_STATE_STALE"
        return None

    def _emergency_motion_failure(self, now_ns: int) -> str | None:
        """Hard faults that immediately halt velocity commands and disable the UR driver."""
        if not self.driver.enabled:
            return "DRIVER_DISABLED"
        if not self._is_driver_fresh(now_ns):
            return "DRIVER_HEARTBEAT_TIMEOUT"
        if self.driver.mode != "VELOCITY" or not self._is_recent(
            self.driver.last_mode_ns, now_ns, DRIVER_FRESHNESS_SEC
        ):
            return "DRIVER_NOT_IN_VELOCITY_MODE"
        if not self._is_recent(
            self.driver.last_joint_ns, now_ns, self.timing_cfg.motion_joint_age_sec
        ):
            return "JOINT_STATE_STALE"
        return None

    def _tracking_failure(self, now_ns: int) -> str | None:
        if not self.tracking.valid or self.tracking.latest_racket_pixels is None:
            return "TRACKING_LOST"
        if not self._is_recent(
            self.tracking.last_image_ns, now_ns, self.timing_cfg.motion_image_age_sec
        ):
            return "TRACKING_STALE"
        return None

    def _prediction_arming_failure(self, now_mono: float) -> str | None:
        if not self._is_jacobian_ready():
            return "JACOBIAN_NOT_READY"
        if self.prediction_received_mono is None:
            return "PREDICTION_MISSING"
        if now_mono - self.prediction_received_mono > self.timing_cfg.prediction_max_age_sec:
            return "PREDICTION_EXPIRED"
        if not self.prediction_enabled:
            return "PREDICTION_DISABLED"
        if self.prediction_stamp_ns is None or not self._is_stamp_aligned_with_tracking(
            self.prediction_stamp_ns
        ):
            return "PREDICTION_NOT_CURRENT"
        if not self._ready_arm_cameras(now_mono):
            return f"WAITING_FOR_CAMERA_CONFIRMATION ({self.prediction_reason})"
        return None

    # -------------------------------------------------------------------------
    # ROS 2 Service Handlers
    # -------------------------------------------------------------------------

    def on_set_pre_enable(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        if not request.data:
            if self.phase != Phase.IDLE:
                self._begin_stop("PRE_ENABLE_CANCELED", latch=False)
            response.success = True
            response.message = self.phase.value
            return response

        failure = self._pre_enable_failure(self._now_ns())
        response.success = failure is None
        if response.success:
            self.phase = Phase.PRE_ENABLE
            self.control_mode = "HOLD_ZERO"
            self.reason = "PRE_ENABLE_REQUESTED"
            self._reset_filter_and_blender()
            self.jac_state.reset_anchors()
            self.last_control_mono_ns = monotonic_ns()
            response.message = "PRE_ENABLE: publishing zero velocity heartbeat"
            self.get_logger().info("Transitioned IDLE -> PRE_ENABLE (zero qdot heartbeat).")
        else:
            response.message = f"Rejected: {failure}"
            self.get_logger().warning(f"set_pre_enable rejected: {failure}")
        return response

    def on_set_active(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        if not request.data:
            if self.phase != Phase.IDLE:
                self._begin_stop("MANUAL_DEACTIVATION", latch=False)
            response.success = True
            response.message = self.phase.value
            return response

        failure = self._emergency_motion_failure(self._now_ns())
        if self.stop_latched:
            failure = "STOP_LATCHED_CALL_RESET_STOP"
        elif self.phase != Phase.PRE_ENABLE:
            failure = f"PHASE_{self.phase.value}"

        response.success = failure is None
        if response.success:
            self.hit_cycle_count = 0
            self._reset_filter_and_blender()
            self.jac_state.reset_anchors()
            self.last_control_mono_ns = monotonic_ns()
            self._enter_armed("ARMED_IL_AND_IBVS_READY", reset_jacobian=True)
            response.message = (
                "ARMED: IBVS standby (prioritized on valid flight), "
                "IL safety filter & online Jacobian updates active."
            )
            self.get_logger().info(
                f"Transitioned PRE_ENABLE -> ARMED (pred_enabled={self.prediction_enabled}, "
                f"jacobian_ready={self._is_jacobian_ready()})."
            )
        else:
            response.message = f"Rejected: {failure}"
            self.get_logger().warning(f"set_active rejected: {failure}")
        return response

    def on_reset_stop(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        if self.phase != Phase.IDLE:
            response.success = False
            response.message = (
                f"Cannot reset stop while in phase={self.phase.value}; wait for IDLE."
            )
            return response
        self.stop_latched = False
        self.reason = "STOP_RESET_IDLE"
        response.success = True
        response.message = "Blend controller latched stop cleared (remains IDLE)."
        self.get_logger().info("Blend controller latched stop cleared.")
        return response

    def on_save_calibration(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        try:
            self.estimator.save_yaml(
                self.calibration_path,
                metadata={
                    "source": "ibvs_blend_control_node",
                    "online_updates": self.jac_state.updates,
                },
            )
            response.success = True
            response.message = (
                f"Saved online-refined Jacobian ({self.jac_state.updates} updates) "
                f"to {self.calibration_path}"
            )
            self.get_logger().info(response.message)
        except Exception as exc:
            response.success = False
            response.message = f"Failed to save Jacobian: {exc}"
            self.get_logger().error(response.message)
        return response

    # -------------------------------------------------------------------------
    # Safety Conditioning, Command Publishing & State Transitions
    # -------------------------------------------------------------------------

    def _reset_filter_and_blender(self) -> None:
        self.command_lpf.reset()
        self.blender.reset(0.0)
        self.last_command[:] = 0.0

    def _apply_safety_filter(self, raw_cmd: np.ndarray, dt: float) -> np.ndarray:
        """Apply finite check, 1st-order LPF, velocity clamp, and acceleration slew clamp."""
        vec = np.asarray(raw_cmd, dtype=float)
        if vec.shape != (DOF,) or not np.all(np.isfinite(vec)):
            raise ValueError("Non-finite raw velocity command before safety filter")

        filtered = self.command_lpf.update(vec, dt)
        vel_clamped = np.clip(
            filtered, -self.safety_cfg.velocity_limit, self.safety_cfg.velocity_limit
        )
        max_delta = self.safety_cfg.acceleration_limit * dt
        slew_clamped = np.clip(
            vel_clamped,
            self.last_command - max_delta,
            self.last_command + max_delta,
        )
        command = np.clip(
            slew_clamped, -self.safety_cfg.velocity_limit, self.safety_cfg.velocity_limit
        )

        if not np.all(np.isfinite(command)):
            raise ValueError("Non-finite filtered velocity command")

        self.last_filter_clipped = bool(np.any(np.abs(vec) > self.safety_cfg.velocity_limit))
        self.last_command = command.copy()
        return command

    def _publish_command(self, command: np.ndarray) -> None:
        cmd = np.asarray(command, dtype=float)
        if cmd.shape != (DOF,) or not np.isfinite(cmd).all():
            raise ValueError("Invalid /robot_qdot_cmd vector")
        self.cmd_pub.publish(Float64MultiArray(data=cmd.tolist()))

        now_mono = monotonic()
        if self.last_publish_mono is not None:
            gap_ms = (now_mono - self.last_publish_mono) * 1000.0
            self.max_publish_gap_ms = max(self.max_publish_gap_ms, gap_ms)
        self.last_publish_mono = now_mono

    def _publish_ibvs_raw(self, qdot_ibvs: np.ndarray) -> None:
        vec = np.asarray(qdot_ibvs, dtype=float)
        if vec.shape == (DOF,) and np.isfinite(vec).all():
            self.ibvs_raw_pub.publish(Float64MultiArray(data=vec.tolist()))

    def _publish_armed_flag(self) -> None:
        """Publish filter readiness to /learning_controller/armed at 100 Hz.

        PRE_ENABLE is included so ur_driver_node sees filter_ok=1 alongside the zero
        velocity heartbeat (cmd_fresh=1), preventing a chicken-and-egg deadlock when
        enabling the driver before calling /ibvs_blend/set_active.
        """
        armed_flag = (
            self.phase in (Phase.PRE_ENABLE, Phase.ARMED, Phase.ACTIVE)
            and not self.stop_latched
        )
        self.armed_pub.publish(Bool(data=armed_flag))

    def _hold_zero_immediate(self) -> None:
        self.command_lpf.reset()
        self.last_command[:] = 0.0
        self._publish_command(ZERO_VELOCITY)

    def _yield_to_driver_positioning(self) -> None:
        """Return to IDLE cleanly without sending a disable request during moveJ."""
        self.phase = Phase.IDLE
        self.control_mode = "IDLE"
        self.reason = "DRIVER_POSITIONING_OWNS_MOTION"
        self.active_cameras = ()
        self._reset_prediction_state()
        self.jac_state.reset_anchors()
        self._reset_filter_and_blender()

    def _enter_armed(self, reason: str, *, reset_jacobian: bool = False) -> None:
        self.phase = Phase.ARMED
        self.reason = reason
        self.armed_since_mono = monotonic()
        self.active_cameras = ()
        self.target_reached_in_cycle = False
        self.tracking.hold_since_mono = None
        self.tracking.hold_reason = None
        self.last_ibvs_qdot = None
        self.last_arrival_sec = None
        self._reset_prediction_state()
        if reset_jacobian or self.jac_cfg.update_only_in_il_only:
            self.jac_state.reset_anchors()

    def _return_to_armed(self, reason: str) -> None:
        """Exit ACTIVE smoothly while preserving LPF state (and continuous RLS anchors)."""
        previous_phase = self.phase.value
        self._enter_armed(reason, reset_jacobian=False)
        self.get_logger().info(
            f"Transitioned {previous_phase} -> ARMED ({reason}) | "
            f"IL filter & online Jacobian updates active (cycles={self.hit_cycle_count})."
        )

    def _begin_stop(self, reason: str, *, latch: bool) -> None:
        if self.phase == Phase.STOPPING:
            return
        self.reason = reason
        self.phase = Phase.STOPPING
        self.control_mode = "STOPPING"
        if latch:
            self.stop_latched = True

        self.active_cameras = ()
        self.target_reached_in_cycle = False
        self.last_ibvs_qdot = None
        self.last_arrival_sec = None
        self._reset_prediction_state()
        self.jac_state.reset_anchors()
        self._reset_filter_and_blender()

        self.stop_state.started_mono = monotonic()
        self.stop_state.accepted = False
        self.stop_state.error = None
        self.get_logger().warning(
            f"Blend controller STOPPING (latch={latch}, disabling driver): {reason}"
        )
        self._request_driver_disable()

    def _request_driver_disable(self) -> None:
        if self.phase != Phase.STOPPING or not self.disable_client.service_is_ready():
            return
        if self.stop_state.disable_future is not None and not self.stop_state.disable_future.done():
            return
        if monotonic() - self.stop_state.last_request_mono < DISABLE_RETRY_INTERVAL_SEC:
            return

        self.stop_state.last_request_mono = monotonic()
        self.stop_state.disable_future = self.disable_client.call_async(
            SetBool.Request(data=False)
        )
        self.stop_state.disable_future.add_done_callback(self._on_disable_done)

    def _on_disable_done(self, future: Any) -> None:
        try:
            response = future.result()
            self.stop_state.accepted = bool(response.success)
            if not response.success:
                self.stop_state.error = response.message
        except Exception as exc:
            self.stop_state.error = str(exc)

    # -------------------------------------------------------------------------
    # Main Control Loop (100 Hz)
    # -------------------------------------------------------------------------

    def control_tick(self) -> None:
        """Top-level 100 Hz control dispatch."""
        started = perf_counter()
        now_ns = self._now_ns()
        now_mono_ns = monotonic_ns()
        nominal_dt = 1.0 / self.safety_cfg.control_hz
        dt = float(
            np.clip(
                (now_mono_ns - self.last_control_mono_ns) * 1.0e-9,
                0.25 * nominal_dt,
                2.0 * nominal_dt,
            )
        )
        self.last_control_mono_ns = now_mono_ns
        self.last_error_px = None

        try:
            if self.phase == Phase.PRE_ENABLE:
                self._tick_pre_enable()
            elif self.phase == Phase.ARMED:
                self._tick_armed(now_ns, now_mono_ns, dt)
            elif self.phase == Phase.ACTIVE:
                self._tick_active(now_ns, now_mono_ns, dt)

            # Handle STOPPING in the same tick if a fault was raised above.
            if self.phase == Phase.STOPPING:
                self._tick_stopping(now_ns)

            self._publish_armed_flag()
        except Exception as exc:
            self.get_logger().error(f"Blend control tick error: {exc}")
            if self.phase in (Phase.PRE_ENABLE, Phase.ARMED, Phase.ACTIVE):
                self._begin_stop(f"CONTROL_ERROR: {exc}", latch=True)
                self._tick_stopping(now_ns)
            self._publish_armed_flag()
        finally:
            self.last_control_processing_ms = (perf_counter() - started) * 1000.0

    def _tick_pre_enable(self) -> None:
        if self.driver.mode in DRIVER_POSITIONING_MODES:
            self._yield_to_driver_positioning()
            return
        self.control_mode = "HOLD_ZERO"
        self._hold_zero_immediate()

    def _tick_stopping(self, now_ns: int) -> None:
        self._publish_command(ZERO_VELOCITY)
        driver_confirmed_disabled = (
            self.driver.mode == "DISABLED"
            and not self.driver.enabled
            and self._is_driver_fresh(now_ns)
            and self._is_recent(self.driver.last_mode_ns, now_ns, DRIVER_FRESHNESS_SEC)
        )
        if driver_confirmed_disabled:
            self.phase = Phase.IDLE
            self.control_mode = "IDLE"
            self.get_logger().info(f"Blend controller stopped cleanly -> IDLE ({self.reason}).")
            return

        self._request_driver_disable()
        if (
            self.stop_state.started_mono is not None
            and monotonic() - self.stop_state.started_mono > DISABLE_WARN_INTERVAL_SEC
        ):
            self.get_logger().error(
                "UR driver disable unconfirmed; retrying /ur_driver/set_enabled(false)."
            )
            self.stop_state.started_mono = monotonic()

    def _tick_armed(self, now_ns: int, now_mono_ns: int, dt: float) -> None:
        emergency = self._emergency_motion_failure(now_ns)
        if emergency:
            self._begin_stop(emergency, latch=True)
            return

        now_mono = monotonic()
        ready_cams = self._ready_arm_cameras(now_mono)
        gate_failure = (
            self._tracking_failure(now_ns)
            or (
                "TRACKING_RECOVERY_PENDING"
                if self.tracking.consecutive_valid < self.timing_cfg.valid_recovery_frames
                else None
            )
            or self._prediction_arming_failure(now_mono)
            or ("NO_READY_CONTROL_CAMERA" if not ready_cams else None)
        )

        # Enter ACTIVE immediately when a valid ball trajectory is confirmed.
        if gate_failure is None:
            self._activate_hit_cycle(ready_cams)
            self._tick_active(now_ns, now_mono_ns, dt)
            return

        # Standby mode: suppress /ibvs_qdot_raw and safety-filter fresh IL commands.
        self.last_ibvs_qdot = None
        self.last_arrival_sec = None
        qdot_il, _il_age = self._get_fresh_il_command(now_mono_ns)

        decision = self.blender.blend(
            qdot_ibvs=None,
            qdot_il=qdot_il,
            arrival_sec=None,
            target_reached=False,
            q_robot=self.driver.latest_q,
            image_jacobian=None,
            dt=dt,
        )
        self.last_decision = decision
        self.control_mode = decision.mode
        self.reason = (
            "IL_ONLY_SAFETY_FILTERED" if qdot_il is not None else "NO_MOTION_HOLDING_ZERO"
        )
        self._publish_command(self._apply_safety_filter(decision.command, dt))

        if now_mono - self.last_armed_log_mono > 3.0:
            self.last_armed_log_mono = now_mono
            self.get_logger().info(
                f"ARMED ({self.control_mode}) | il_fresh={qdot_il is not None} | "
                f"ibvs_gate={gate_failure} | jac_updates={self.jac_state.updates} | "
                f"cycles={self.hit_cycle_count}"
            )

    def _activate_hit_cycle(self, ready_cams: tuple[str, ...]) -> None:
        """Commit confirmed camera targets and transition ARMED -> ACTIVE."""
        self.hit_cycle_count += 1
        self.active_cameras = ready_cams
        self.target_reached_in_cycle = False
        self.holding_committed_target = False
        self.tracking.hold_since_mono = None
        self.tracking.hold_reason = None
        if self.jac_cfg.update_only_in_il_only:
            self.jac_state.reset_anchors()

        for cam in ready_cams:
            st = self.camera_state[cam]
            assert st.arrival_sec is not None
            st.commit_deadline_mono = self._compute_commit_deadline(st.arrival_sec)

        self.phase = Phase.ACTIVE
        self.reason = "VALID_FLIGHT_CONFIRMED"
        arrivals = {
            cam: round(self.camera_state[cam].arrival_sec, 3)
            for cam in ready_cams
            if self.camera_state[cam].arrival_sec is not None
        }
        self.get_logger().info(
            f"Ball #{self.hit_cycle_count} confirmed: ARMED -> ACTIVE | "
            f"cameras={self.active_cameras} | arrival={arrivals} | "
            f"hold_margin={self.timing_cfg.target_hold_margin_sec:.2f}s"
        )

    def _tick_active(self, now_ns: int, now_mono_ns: int, dt: float) -> None:
        emergency = self._emergency_motion_failure(now_ns)
        if emergency:
            self._begin_stop(emergency, latch=True)
            return

        now_mono = monotonic()
        qdot_il, _il_age = self._get_fresh_il_command(now_mono_ns)

        # 1. Expire committed camera targets once arrival + hold margin has elapsed.
        for state in self.camera_state.values():
            if state.commit_deadline_mono is not None and now_mono > state.commit_deadline_mono:
                state.commit_deadline_mono = None

        committed_cams = self._committed_cameras(now_mono)
        if not committed_cams:
            # Prediction state is cleared inside _return_to_armed, so calling _tick_armed
            # immediately resumes IL without risking re-entering ACTIVE on the same tick.
            self._return_to_armed("TARGET_HOLD_EXPIRED")
            self._tick_armed(now_ns, now_mono_ns, dt)
            return

        # 2. Verify live racket tracking on committed cameras, applying grace/recovery logic.
        tracking_failure = self._tracking_failure(now_ns)
        usable_cams = (
            self._select_cameras_for_mode(
                tuple(cam for cam in committed_cams if cam in self.tracking.valid_cameras)
            )
            if tracking_failure is None
            else ()
        )
        if self._handle_active_tracking_loss(
            tracking_failure, usable_cams, qdot_il, now_ns, now_mono, now_mono_ns, dt
        ):
            return

        if usable_cams != self.active_cameras:
            self.get_logger().info(
                f"Active IBVS cameras updated: {self.active_cameras} -> {usable_cams}"
            )
            self.active_cameras = usable_cams

        target_vec = self._assembled_target_vector()
        if target_vec is None or self.tracking.latest_racket_pixels is None:
            self._return_to_armed("TARGET_MISSING_REARM")
            self._tick_armed(now_ns, now_mono_ns, dt)
            return

        # 3. Compute IBVS command, blend with IL, safety-filter, and publish.
        self._compute_ibvs_and_blend(target_vec, qdot_il, now_mono, dt)

    def _handle_active_tracking_loss(
        self,
        tracking_failure: str | None,
        usable_cams: tuple[str, ...],
        qdot_il: np.ndarray | None,
        now_ns: int,
        now_mono: float,
        now_mono_ns: int,
        dt: float,
    ) -> bool:
        """Manage brief tracking-loss grace and recovery windows during ACTIVE.

        Returns True if this tick was fully handled (either holding, recovering, or
        transitioned back to ARMED) and normal IBVS computation should be skipped.
        """
        if tracking_failure is not None or not usable_cams:
            hold_reason = tracking_failure or "ACTIVE_CAMERA_RACKET_MISSING"
            if self.tracking.hold_since_mono is None:
                self.tracking.hold_since_mono = now_mono
                self.tracking.hold_reason = hold_reason

            if now_mono - self.tracking.hold_since_mono >= self.timing_cfg.tracking_loss_grace_sec:
                self._return_to_armed(f"TRACKING_LOSS_REARM: {self.tracking.hold_reason}")
                self._tick_armed(now_ns, now_mono_ns, dt)
                return True

            fallback_il = qdot_il if self.fallback_to_il_on_tracking_loss else None
            decision = self.blender.blend(
                qdot_ibvs=None,
                qdot_il=fallback_il,
                arrival_sec=None,
                target_reached=False,
                q_robot=self.driver.latest_q,
                image_jacobian=None,
                dt=dt,
            )
            self.last_decision = decision
            self.last_ibvs_qdot = None
            self.control_mode = decision.mode
            self.reason = f"TRACKING_GRACE_{hold_reason}"
            self._publish_command(self._apply_safety_filter(decision.command, dt))
            return True

        # Wait for consecutive valid frames before resuming IBVS after a brief dropout.
        if self.tracking.hold_since_mono is not None:
            if self.tracking.consecutive_valid >= self.timing_cfg.valid_recovery_frames:
                self.tracking.hold_since_mono = None
                self.tracking.hold_reason = None
                return False

            if now_mono - self.tracking.hold_since_mono >= self.timing_cfg.tracking_loss_grace_sec:
                self._return_to_armed("TRACKING_RECOVERY_REARM")
                self._tick_armed(now_ns, now_mono_ns, dt)
                return True

            self.control_mode = "HOLD_ZERO"
            self.reason = "TRACKING_RECOVERING"
            self._publish_command(self._apply_safety_filter(ZERO_VELOCITY, dt))
            return True

        return False

    def _compute_ibvs_and_blend(
        self,
        target_vec: np.ndarray,
        qdot_il: np.ndarray | None,
        now_mono: float,
        dt: float,
    ) -> None:
        """Compute damped-pseudoinverse IBVS qdot, blend with IL, and publish safe command."""
        assert self.tracking.latest_racket_pixels is not None
        selected_rows = rows(self.active_cameras)
        j_sub = self.estimator.J[selected_rows, :]

        qdot_ibvs, error_px, reached = self.controller.compute(
            self.tracking.latest_racket_pixels[selected_rows],
            target_vec[selected_rows],
            j_sub,
        )
        self.last_error_px = float(error_px) if error_px is not None else None
        qdot_ibvs = np.asarray(qdot_ibvs, dtype=float)
        if qdot_ibvs.shape != (DOF,) or not np.isfinite(qdot_ibvs).all():
            raise ValueError("Invalid IBVS command output")

        if reached:
            qdot_ibvs = ZERO_VELOCITY.copy()
            if not self.target_reached_in_cycle:
                self.target_reached_in_cycle = True
                self.get_logger().info(
                    f"Ball #{self.hit_cycle_count} target reached "
                    f"(error={self.last_error_px:.2f} px); holding until short deadline."
                )

        # Publish /ibvs_qdot_raw strictly while ACTIVE.
        self.last_ibvs_qdot = qdot_ibvs.copy()
        self._publish_ibvs_raw(qdot_ibvs)

        # Use the shortest remaining arrival estimate across active cameras for urgency.
        remaining_arrivals = [
            rem
            for cam in self.active_cameras
            if (rem := self.camera_state[cam].remaining_arrival_sec(now_mono)) is not None
        ]
        arrival_sec = min(remaining_arrivals) if remaining_arrivals else None
        self.last_arrival_sec = arrival_sec

        decision = self.blender.blend(
            qdot_ibvs=qdot_ibvs,
            qdot_il=qdot_il,
            arrival_sec=arrival_sec,
            target_reached=reached,
            q_robot=self.driver.latest_q,
            image_jacobian=j_sub,
            dt=dt,
        )
        self.last_decision = decision
        self.control_mode = decision.mode
        self.reason = "TARGET_REACHED_HOLDING" if reached else f"ACTIVE_{decision.mode}"

        safe_cmd = self._apply_safety_filter(decision.command, dt)
        self._publish_command(safe_cmd)

    # -------------------------------------------------------------------------
    # Diagnostics & Telemetry Publishers
    # -------------------------------------------------------------------------

    def _build_status_report(
        self, now_ns: int, now_mono: float, now_mono_ns: int
    ) -> dict[str, Any]:
        """Assemble the full JSON status payload consumed by display_blend_node.py."""
        il_cmd, il_age = self._get_fresh_il_command(now_mono_ns)
        hold_age_ms = (
            (now_mono - self.tracking.hold_since_mono) * 1000.0
            if self.tracking.hold_since_mono is not None
            else None
        )
        remaining_deadlines = [
            max(0.0, (st.commit_deadline_mono - now_mono) * 1000.0)
            for st in self.camera_state.values()
            if st.commit_deadline_mono is not None and now_mono <= st.commit_deadline_mono
        ]
        commit_remaining_ms = max(remaining_deadlines) if remaining_deadlines else None

        accepted_cams = tuple(cam for cam in CAMERAS if self.camera_state[cam].accepted)
        pred_times = {
            cam: self.camera_state[cam].remaining_arrival_sec(now_mono)
            for cam in CAMERAS
            if self.camera_state[cam].arrival_sec is not None
        }

        dec = self.last_decision
        ibvs_norm = (
            float(np.linalg.norm(self.last_ibvs_qdot))
            if self.last_ibvs_qdot is not None
            else 0.0
        )
        il_norm = float(np.linalg.norm(il_cmd)) if il_cmd is not None else 0.0
        blend_norm = float(np.linalg.norm(dec.command)) if dec is not None else 0.0
        cmd_norm = float(np.linalg.norm(self.last_command))

        return {
            "phase": self.phase.value,
            "control_mode": self.control_mode,
            "reason": self.reason,
            "stop_latched": self.stop_latched,
            "hit_cycle_count": self.hit_cycle_count,
            "target_reached_in_cycle": self.target_reached_in_cycle,
            "driver_mode": self.driver.mode,
            "driver_enabled": self.driver.enabled,
            "driver_fresh": self._is_driver_fresh(now_ns),
            "pre_enable_failure": (
                self._pre_enable_failure(now_ns) if self.phase == Phase.IDLE else None
            ),
            "loaded_calibration": self.loaded_calibration,
            "jacobian_ready": self._is_jacobian_ready(),
            "camera_samples": self.estimator.camera_samples,
            "camera_ranks": self.estimator.camera_ranks,
            "online_jacobian_updates": self.jac_state.updates,
            "online_jacobian_rejected": self.jac_state.rejected,
            "online_jacobian_residual_px": self.jac_state.last_residual_px,
            "required_cam_ibvs": self.required_cam_ibvs,
            "valid_cameras": self.tracking.valid_cameras,
            "target_cameras": self._target_cameras(now_mono),
            "active_cameras": self.active_cameras,
            "tracking_valid": self.tracking.valid,
            "tracking_error": self.tracking.last_error,
            "tracking_hold_active": self.tracking.hold_since_mono is not None,
            "tracking_hold_reason": self.tracking.hold_reason,
            "tracking_hold_age_ms": hold_age_ms,
            "consecutive_valid": self.tracking.consecutive_valid,
            "image_age_ms": (
                (now_ns - self.tracking.last_image_ns) / 1e6
                if self.tracking.last_image_ns is not None
                else None
            ),
            "prediction_enabled": self.prediction_enabled,
            "prediction_accepted": bool(self._select_cameras_for_mode(accepted_cams)),
            "prediction_reason": self.prediction_reason,
            "prediction_gate_failure": self._prediction_arming_failure(now_mono),
            "prediction_time_to_target_sec": pred_times,
            "arrival_time_sec": self.last_arrival_sec,
            "holding_committed_target": self.holding_committed_target,
            "target_commit_remaining_ms": commit_remaining_ms,
            "error_px": self.last_error_px,
            "racket_pixels": self.tracking.latest_racket_pixels,
            "target_pixels": self._assembled_target_vector(),
            # Blending & Imitation Learning telemetry.
            "il_fresh": il_cmd is not None,
            "il_age_ms": None if il_age is None else round(il_age * 1000.0, 2),
            "similarity_space": self.blend_config.similarity_space,
            "w_ibvs": dec.w_ibvs if dec is not None else 0.0,
            "w_il": dec.w_il if dec is not None else 0.0,
            "w_ibvs_raw": dec.w_ibvs_raw if dec is not None else 0.0,
            "w_time": dec.w_time if dec is not None else 0.0,
            "motion_similarity": dec.motion_similarity if dec is not None else 0.0,
            "direction_cos": dec.direction_cos if dec is not None else None,
            "magnitude_sim": dec.magnitude_sim if dec is not None else None,
            "ibvs_qdot_norm": round(ibvs_norm, 4),
            "il_qdot_norm": round(il_norm, 4),
            "blend_qdot_norm": round(blend_norm, 4),
            "cmd_qdot_norm": round(cmd_norm, 4),
            "filter_clipped": self.last_filter_clipped,
            "control_processing_ms": self.last_control_processing_ms,
            "max_publish_gap_ms": self.max_publish_gap_ms,
        }

    def _build_filter_summary(self, report: dict[str, Any]) -> dict[str, Any]:
        """Lightweight status summary matching /learning_controller/filter_status parity."""
        return {
            "state": f"{self.phase.value}:{self.control_mode}",
            "reason": self.reason,
            "w_ibvs": round(report["w_ibvs"], 3),
            "w_il": round(report["w_il"], 3),
            "il_fresh": report["il_fresh"],
            "il_age_ms": report["il_age_ms"],
            "cmd_norm": report["cmd_qdot_norm"],
            "raw_clipped": self.last_filter_clipped,
        }

    def publish_status(self) -> None:
        report = self._build_status_report(self._now_ns(), monotonic(), monotonic_ns())
        filter_summary = self._build_filter_summary(report)
        try:
            self.status_pub.publish(
                String(data=json.dumps(json_safe(report), allow_nan=False))
            )
            self.filter_status_pub.publish(
                String(data=json.dumps(json_safe(filter_summary), allow_nan=False))
            )
        except (TypeError, ValueError, OverflowError) as exc:
            self.get_logger().error(f"Diagnostic serialization error: {exc}")

    # -------------------------------------------------------------------------
    # Shutdown
    # -------------------------------------------------------------------------

    def destroy_node(self) -> bool:
        if self.jac_cfg.autosave_on_shutdown and self.jac_state.updates > 0:
            try:
                self.estimator.save_yaml(
                    self.calibration_path,
                    metadata={
                        "source": "ibvs_blend_control_node_autosave",
                        "online_updates": self.jac_state.updates,
                    },
                )
            except Exception as exc:
                self.get_logger().error(f"Jacobian autosave failed: {exc}")
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node: IBVSBlendControlNode | None = None
    try:
        node = IBVSBlendControlNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node.phase != Phase.IDLE:
                node._begin_stop("SHUTDOWN", latch=False)
                node._publish_command(ZERO_VELOCITY)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()