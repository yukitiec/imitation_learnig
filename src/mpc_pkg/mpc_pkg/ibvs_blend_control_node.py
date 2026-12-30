"""Unified IBVS + Imitation Learning blending, online Jacobian update, and safety filter node.

Replaces standalone ``act_command_filter_node`` and ``ibvs_hit_control_node`` during
hybrid hitting control:
  1. Valid IBVS target active (phase=ACTIVE):
     - Computes IBVS joint velocity qdot_ibvs and publishes ``/ibvs_qdot_raw``.
     - Blends qdot_ibvs with fresh ``/learned_qdot_raw`` using End-Effector motion
       similarity and arrival-time weighting (strictly prioritizing IBVS).
     - Uses a reduced ``hit_target_hold_margin_sec`` (0.25 s) so control promptly
       returns to IL/ARMED after the ball passes.
  2. No valid IBVS target, fresh ``/learned_qdot_raw`` available (phase=ARMED, IL_ONLY):
     - Does NOT publish ``/ibvs_qdot_raw``.
     - Serves as the safety filter for ``/learned_qdot_raw`` (finite check,
       first-order low-pass filter, per-joint velocity & acceleration clamping).
  3. Online RLS Jacobian adaptation:
     - When ``online_jacobian_update.update_only_in_il_only`` is ``false``, continuously
       updates each camera's 2x6 Jacobian block J(q) across both ARMED and ACTIVE
       (IL_ONLY, BLENDED, IBVS_ONLY) whenever valid per-camera racket pixel motion and
       sufficient joint displacement are observed, with covariance bounds, outlier
       rejection, and per-camera rank-collapse rollback.
     - When ``update_only_in_il_only`` is ``true``, restricts updates to ARMED / IL_ONLY.
  4. Neither valid IBVS target nor fresh ``/learned_qdot_raw`` (HOLD_ZERO):
     - Publishes zero velocity on ``/robot_qdot_cmd`` without disabling the UR driver,
       unless an emergency fault or explicit deactivation is requested.

Services:
  - ``/ibvs_blend/set_pre_enable`` (SetBool): IDLE -> PRE_ENABLE (zero heartbeat)
  - ``/ibvs_blend/set_active``     (SetBool): PRE_ENABLE -> ARMED (enables IL + IBVS)
  - ``/ibvs_blend/reset_stop``     (Trigger): Clears a latched fault stop while IDLE
  - ``/ibvs_blend/save_jacobian``  (Trigger): Saves the online-refined Jacobian YAML
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from time import monotonic, monotonic_ns, perf_counter
from typing import Any

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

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
DRIVER_POSITIONING_MODES = (
    "INITIALIZING",
    "INITIAL_STOPPING",
    "WARMUP",
    "WARMUP_STOPPING",
)
ZERO_VELOCITY = np.zeros(DOF, dtype=float)
NS_PER_SEC = 1_000_000_000


def json_safe(value: Any) -> Any:
    """Convert NumPy scalars/arrays to strict JSON-serializable Python types."""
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


@dataclass
class CameraJacobianAnchor:
    """Per-camera baseline sample for accumulating valid (dq, ds) RLS pairs."""

    stamp_ns: int
    q: np.ndarray
    pixel_uv: np.ndarray


@dataclass
class CameraPredictionState:
    """Per-camera adaptive prediction and target-commitment state."""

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
        """Clear arming progress if this camera does not hold a committed target."""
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
        """Count down estimated arrival time continuously between prediction updates."""
        if self.arrival_sec is None or self.arrival_stamp_mono is None:
            return None
        elapsed = max(0.0, now_mono - self.arrival_stamp_mono)
        return max(0.0, self.arrival_sec - elapsed)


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

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Expected ibvs_blend.yaml root mapping")

        self.cfg = config["ibvs_control"]
        adaptive_cfg = config.get("adaptive_target", {})
        safety_cfg = config.get("safety_filter", {})
        warmup_cfg = config.get("warmup", {})
        il_cfg = config.get("learning_input", {})
        blend_cfg_raw = config.get("blending", {})
        jac_cfg = config.get("online_jacobian_update", {})

        self.required_cam_ibvs = str(self.cfg.get("required_cam_ibvs", "either")).strip().lower()
        if self.required_cam_ibvs not in VALID_CAMERA_MODES:
            raise ValueError(f"Invalid required_cam_ibvs: {self.required_cam_ibvs}")

        # --- Online Jacobian Update Settings ---
        self.online_jac_enabled = bool(jac_cfg.get("enabled", True))
        self.online_jac_only_il_only = bool(jac_cfg.get("update_only_in_il_only", False))
        self.online_jac_forgetting = float(
            jac_cfg.get("forgetting", self.cfg["forgetting"])
        )
        self.online_jac_init_cov = float(jac_cfg.get("initial_covariance_after_load", 1.0))
        self.online_jac_min_cov = float(jac_cfg.get("min_covariance", 0.01))
        raw_max_cov = jac_cfg.get("max_covariance", 25.0)
        self.online_jac_max_cov = None if raw_max_cov is None else float(raw_max_cov)
        self.online_jac_process_noise = float(jac_cfg.get("process_noise", 0.001))
        self.online_jac_min_il_norm = float(jac_cfg.get("min_il_command_norm_rad_s", 0.02))
        self.online_jac_max_pair_gap_sec = float(
            jac_cfg.get("max_pair_gap_sec", self.cfg.get("max_pair_gap_sec", 0.10))
        )
        self.online_jac_max_joint_sync_gap_sec = float(
            jac_cfg.get(
                "max_joint_sync_gap_sec",
                min(0.05, self.online_jac_max_pair_gap_sec),
            )
        )
        self.online_jac_max_dq_rad = float(jac_cfg.get("max_joint_step_rad", 0.314))
        self.online_jac_max_ds_px = float(jac_cfg.get("max_pixel_step_px", 80.0))
        self.online_jac_max_residual_px = float(jac_cfg.get("max_residual_px", 35.0))
        self.online_jac_autosave = bool(jac_cfg.get("autosave_on_shutdown", False))

        # --- IBVS Controller & Online Jacobian Estimator ---
        self.calibration_path = Path(
            warmup_cfg.get(
                "jacobian_file",
                "/workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml",
            )
        )
        self.require_calibrated_on_pre_enable = bool(
            self.cfg.get("require_calibrated_jacobian_on_pre_enable", True)
        )
        self.estimator = OnlineJacobianEstimator(
            forgetting=self.online_jac_forgetting,
            covariance=self.cfg["covariance"],
            min_motion=self.cfg["min_joint_motion_rad"],
            min_covariance=self.online_jac_min_cov,
            max_covariance=self.online_jac_max_cov,
            process_noise=self.online_jac_process_noise,
        )
        self.controller = IBVSController(
            self.cfg["gain"],
            self.cfg["damping"],
            self.cfg["max_joint_velocity_rad_s"],
            self.cfg["tolerance_px"],
        )

        # --- Safety Filter Settings (parity with act_pkg/filter_node.py) ---
        self.control_hz = float(self.cfg.get("control_hz", 100.0))
        self.status_publish_hz = float(self.cfg.get("status_publish_hz", 10.0))
        self.action_lowpass_hz = float(
            safety_cfg.get(
                "action_lowpass_hz",
                self.cfg.get("joint_velocity_lowpass_hz", 10.0),
            )
        )
        self.velocity_limit = self._parse_joint_limits(
            safety_cfg.get("maximum_joint_velocity", [3.14] * DOF)
        )
        self.acceleration_limit = self._parse_joint_limits(
            safety_cfg.get("maximum_joint_acceleration", [4.71] * DOF)
        )
        self.command_lpf = FirstOrderLowPass(
            self.action_lowpass_hz, np.zeros(DOF, dtype=float)
        )

        # --- Imitation Learning Input Settings ---
        self.il_topic = str(il_cfg.get("topic", "/learned_qdot_raw"))
        self.il_command_timeout_sec = float(il_cfg.get("command_timeout_sec", 0.50))
        self.latch_stop_on_invalid_il = bool(
            il_cfg.get("latch_stop_on_invalid_payload", True)
        )

        # --- Motion Blending Configuration ---
        tool_offset = tuple(float(v) for v in blend_cfg_raw.get("tool_offset_m", [0.0, 0.0, 0.0]))
        if len(tool_offset) != 3:
            raise ValueError("blending.tool_offset_m must have 3 elements [x, y, z]")
        self.blend_config = BlendConfig(
            similarity_space=str(blend_cfg_raw.get("similarity_space", "ee_3d")).strip().lower(),
            tool_offset_m=tool_offset,
            arrival_near_sec=float(blend_cfg_raw.get("arrival_near_sec", 0.30)),
            arrival_far_sec=float(blend_cfg_raw.get("arrival_far_sec", 1.20)),
            time_weight_min=float(blend_cfg_raw.get("time_weight_min", 0.55)),
            il_max_weight=float(blend_cfg_raw.get("il_max_weight", 0.45)),
            min_cosine_similarity=float(blend_cfg_raw.get("min_cosine_similarity", 0.0)),
            magnitude_weight=float(blend_cfg_raw.get("magnitude_weight", 0.30)),
            min_ibvs_speed=float(blend_cfg_raw.get("min_ibvs_speed", 1e-3)),
            min_il_speed=float(blend_cfg_raw.get("min_il_speed", 1e-3)),
            weight_lowpass_hz=float(blend_cfg_raw.get("weight_lowpass_hz", 15.0)),
            hold_zero_on_target_reached=bool(
                blend_cfg_raw.get("hold_zero_on_target_reached", True)
            ),
            il_weight_when_target_reached=float(
                blend_cfg_raw.get("il_weight_when_target_reached", 0.0)
            ),
        )
        self.fallback_to_il_on_tracking_loss = bool(
            blend_cfg_raw.get("fallback_to_il_on_tracking_loss", False)
        )
        self.blender = MotionBlender(self.blend_config)

        # --- Timing & Prediction Gates ---
        max_data_age = float(self.cfg["max_data_age_sec"])
        self.motion_image_age_sec = min(max_data_age, 0.35)
        self.motion_joint_age_sec = min(max_data_age, 0.25)

        raw_grace = (
            float(self.cfg.get("tracking_loss_grace_sec", 0.05))
            if grace_override < 0.0
            else grace_override
        )
        self.valid_recovery_frames = max(2, int(self.cfg.get("valid_recovery_frames", 2)))

        default_pred_age = max(0.35, float(adaptive_cfg.get("max_tracking_age_sec", 0.15)))
        self.prediction_max_age_sec = min(
            float(adaptive_cfg.get("hit_prediction_max_age_sec", default_pred_age)),
            0.50,
        )
        self.prediction_tracking_lag_sec = max(self.prediction_max_age_sec, 0.25)
        self.time_min_sec = float(adaptive_cfg.get("time_min_to_target", 0.001))
        self.time_max_sec = float(adaptive_cfg.get("time_max_to_target", 2.0))
        self.required_prediction_frames = max(
            2, int(adaptive_cfg.get("hit_arm_valid_frames", 2))
        )
        # Reduced default margin (2.0 -> 0.25 s) so control promptly hands back to IL.
        self.target_hold_margin_sec = float(
            adaptive_cfg.get("hit_target_hold_margin_sec", 0.25)
        )

        self._validate_timing(raw_grace)
        self.tracking_loss_grace_sec = min(raw_grace, self.motion_image_age_sec)

        # --- Runtime State Machine ---
        self.phase = "IDLE"
        self.control_mode = "IDLE"
        self.reason = "STARTUP"
        self.stop_latched = False
        self.loaded_calibration = False
        self.hit_cycle_count = 0
        self.target_reached_in_cycle = False

        # --- UR Driver & Joint State ---
        self.driver_enabled = False
        self.driver_mode: str | None = None
        self.last_driver_time_ns: int | None = None
        self.last_mode_time_ns: int | None = None
        self.last_joint_time_ns: int | None = None
        self.latest_q: np.ndarray | None = None
        self.latest_qd: np.ndarray | None = None
        # Timestamped joint ring buffer for interpolated (dq, ds) alignment at image stamps.
        self._joint_history: deque[tuple[int, np.ndarray]] = deque(maxlen=512)

        # --- Imitation Learning Input State ---
        self.latest_il_raw: np.ndarray | None = None
        self.latest_il_mono_ns: int | None = None

        # --- Racket Tracking & Per-Camera Online Jacobian Anchor State ---
        self.last_image_time_ns: int | None = None
        self.last_tracking_stamp_ns: int | None = None
        self.latest_racket_pixels: np.ndarray | None = None
        self.valid_cameras: tuple[str, ...] = ()
        self.tracking_valid = False
        self.tracking_invalid_since: float | None = None
        self.tracking_hold_since: float | None = None
        self.tracking_hold_reason: str | None = None
        self.consecutive_valid = 0
        self.last_tracking_error: str | None = None
        self.detection_failures = 0
        self.tracking_parse_failures = 0
        self.last_processing_ms: float | None = None

        self._jac_anchors: dict[str, CameraJacobianAnchor | None] = {
            cam: None for cam in CAMERAS
        }
        self.online_jac_updates = 0
        self.online_jac_rejected = 0
        self.last_jac_residual_px: float | None = None

        # --- Per-Camera Prediction State ---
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

        # --- Execution, Telemetry & Stopping State ---
        self.armed_since_mono: float | None = None
        self.stop_started_mono: float | None = None
        self.disable_future = None
        self.disable_last_request_mono = -1e9
        self.disable_accepted = False
        self.disable_error: str | None = None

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

        # --- ROS 2 Publishers ---
        self.cmd_pub = self.create_publisher(Float64MultiArray, "/robot_qdot_cmd", 10)
        # Published ONLY while a valid IBVS target is active.
        self.ibvs_raw_pub = self.create_publisher(Float64MultiArray, "/ibvs_qdot_raw", 10)
        self.status_pub = self.create_publisher(String, "/ibvs_blend/control_status", 10)
        # Compatibility publishers for UR driver synchronization and learning telemetry monitors.
        self.armed_pub = self.create_publisher(Bool, "/learning_controller/armed", 10)
        self.filter_status_pub = self.create_publisher(
            String, "/learning_controller/filter_status", 10
        )

        # --- ROS 2 Subscriptions ---
        self.joint_sub = self.create_subscription(
            JointState, "/q_robot", self.on_joint, qos_profile_sensor_data
        )
        self.il_raw_sub = self.create_subscription(
            Float64MultiArray, self.il_topic, self.on_learned_qdot, 10
        )
        self.tracking_sub = self.create_subscription(
            String,
            config["runtime"]["tracking_topic"],
            self.on_tracking,
            qos_profile_sensor_data,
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

        # --- ROS 2 Services ---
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

        self._load_calibration()

        self.control_timer = self.create_timer(1.0 / self.control_hz, self.control_tick)
        self.diagnostic_timer = self.create_timer(
            1.0 / self.status_publish_hz, self.publish_status
        )

        calibrated = self._calibrated_cameras()
        self.get_logger().info(
            f"IBVS+IL Blend Controller ready in IDLE | rate={self.control_hz:.1f}Hz | "
            f"status={self.status_publish_hz:.1f}Hz | required_cam={self.required_cam_ibvs} | "
            f"calibrated={calibrated} | hold_margin={self.target_hold_margin_sec:.2f}s | "
            f"sim_space={self.blend_config.similarity_space} | "
            f"lpf={self.action_lowpass_hz:.1f}Hz | "
            f"online_jac_update={self.online_jac_enabled} "
            f"(il_only={self.online_jac_only_il_only}, rho={self.online_jac_forgetting})"
        )

    # -------------------------------------------------------------------------
    # Configuration & Calibration
    # -------------------------------------------------------------------------

    @staticmethod
    def _parse_joint_limits(values: Any) -> np.ndarray:
        limits = np.asarray(values, dtype=float)
        if limits.shape != (DOF,) or not np.isfinite(limits).all() or np.any(limits <= 0.0):
            raise ValueError(f"{DOF} positive finite joint limits are required")
        return limits

    def _validate_timing(self, raw_grace: float) -> None:
        positive_values = (
            self.control_hz,
            self.status_publish_hz,
            self.action_lowpass_hz,
            self.il_command_timeout_sec,
            self.motion_image_age_sec,
            self.motion_joint_age_sec,
            self.prediction_max_age_sec,
            self.time_min_sec,
            self.time_max_sec,
            self.target_hold_margin_sec,
            self.online_jac_init_cov,
            self.online_jac_max_pair_gap_sec,
            self.online_jac_max_joint_sync_gap_sec,
            self.online_jac_max_dq_rad,
            self.online_jac_max_ds_px,
            self.online_jac_max_residual_px,
        )
        if (
            any(not math.isfinite(v) or v <= 0.0 for v in positive_values)
            or self.time_min_sec >= self.time_max_sec
        ):
            raise ValueError("Invalid control, filter, prediction, or Jacobian timing parameters")
        if self.action_lowpass_hz >= 0.5 * self.control_hz:
            raise ValueError(
                f"action_lowpass_hz ({self.action_lowpass_hz}) must be strictly below "
                f"Nyquist ({0.5 * self.control_hz} Hz)"
            )
        if not math.isfinite(raw_grace) or raw_grace < 0.0:
            raise ValueError("tracking_loss_grace_sec must be finite and non-negative")

    def _load_calibration(self) -> None:
        if not self.calibration_path.is_file():
            self.get_logger().warning(
                f"Calibrated Jacobian file not found: {self.calibration_path}. "
                "IBVS will remain inactive until calibrated Jacobian is available."
            )
            return
        try:
            self.estimator.load_yaml(self.calibration_path)
            self.loaded_calibration = bool(self.estimator.loaded_cameras)
            # Warm-start RLS covariance conservatively within configured bounds so online
            # updates refine J(q) smoothly without large initial jumps.
            init_cov = max(self.online_jac_init_cov, self.online_jac_min_cov)
            if self.online_jac_max_cov is not None:
                init_cov = min(init_cov, self.online_jac_max_cov)
            self.estimator.P = np.stack([np.eye(DOF) * init_cov for _ in CAMERAS])
            self.get_logger().info(
                f"Loaded Jacobian from {self.calibration_path}: "
                f"loaded={sorted(self.estimator.loaded_cameras)} "
                f"samples={self.estimator.camera_samples.tolist()} "
                f"ranks={self.estimator.camera_ranks} "
                f"(warm_start_P={init_cov}, bounds=[{self.online_jac_min_cov}, {self.online_jac_max_cov}])"
            )
        except Exception as exc:
            self.get_logger().error(f"Failed to load calibration {self.calibration_path}: {exc}")

    def _reset_prediction_state(self) -> None:
        for st in self.camera_state.values():
            st.reset()
        self.holding_committed_target = False
        self.prediction_reason = "NO_PREDICTION"

    def _reset_jacobian_pair_history(self, camera: str | None = None) -> None:
        if camera is None:
            for cam in CAMERAS:
                self._jac_anchors[cam] = None
        elif camera in self._jac_anchors:
            self._jac_anchors[camera] = None

    # -------------------------------------------------------------------------
    # Time, Camera & Readiness Helpers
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
        return self._is_recent(self.last_driver_time_ns, now_ns, 1.0)

    def _il_age_sec(self, now_mono_ns: int | None = None) -> float | None:
        if self.latest_il_mono_ns is None:
            return None
        current_ns = monotonic_ns() if now_mono_ns is None else now_mono_ns
        return (current_ns - self.latest_il_mono_ns) * 1.0e-9

    def _get_fresh_il_command(self, now_mono_ns: int) -> tuple[np.ndarray | None, float | None]:
        age_sec = self._il_age_sec(now_mono_ns)
        if (
            self.latest_il_raw is None
            or age_sec is None
            or not math.isfinite(age_sec)
            or age_sec < 0.0
            or age_sec > self.il_command_timeout_sec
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
        return tuple(c for c in CAMERAS if self._is_camera_calibrated(c))

    def _is_jacobian_ready(self) -> bool:
        return bool(self._select_cameras_for_mode(self._calibrated_cameras()))

    def _select_cameras_for_mode(self, available: tuple[str, ...]) -> tuple[str, ...]:
        ordered = tuple(c for c in CAMERAS if c in available)
        if self.required_cam_ibvs == "both":
            return CAMERAS if len(ordered) == 2 else ()
        if self.required_cam_ibvs == "either":
            return ordered
        return (self.required_cam_ibvs,) if self.required_cam_ibvs in ordered else ()

    def _is_stamp_aligned_with_tracking(self, pred_stamp_ns: int) -> bool:
        if self.last_tracking_stamp_ns is None:
            return False
        lag_sec = abs(self.last_tracking_stamp_ns - pred_stamp_ns) / NS_PER_SEC
        return lag_sec <= self.prediction_tracking_lag_sec

    def _compute_commit_deadline(self, arrival_sec: float) -> float:
        hold_duration = min(
            max(arrival_sec + self.target_hold_margin_sec, self.prediction_max_age_sec),
            self.time_max_sec + self.target_hold_margin_sec,
        )
        return monotonic() + hold_duration

    def _ready_arm_cameras(self, now_mono: float) -> tuple[str, ...]:
        ready = []
        for cam in CAMERAS:
            st = self.camera_state[cam]
            if (
                self._is_camera_calibrated(cam)
                and cam in self.valid_cameras
                and st.target_pixels is not None
                and st.arrival_sec is not None
                and st.is_prediction_fresh(now_mono, self.prediction_max_age_sec)
                and st.valid_frames >= self.required_prediction_frames
            ):
                ready.append(cam)
        return self._select_cameras_for_mode(tuple(ready))

    def _committed_cameras(self, now_mono: float) -> tuple[str, ...]:
        committed = tuple(
            cam
            for cam in CAMERAS
            if self._is_camera_calibrated(cam) and self.camera_state[cam].is_committed(now_mono)
        )
        return self._select_cameras_for_mode(committed)

    def _target_cameras(self, now_mono: float) -> tuple[str, ...]:
        if self.phase == "ACTIVE":
            return self._committed_cameras(now_mono)
        return tuple(
            cam
            for cam in CAMERAS
            if self.camera_state[cam].target_pixels is not None
            and self.camera_state[cam].is_prediction_fresh(now_mono, self.prediction_max_age_sec)
        )

    def _assembled_target_vector(self) -> np.ndarray | None:
        if all(self.camera_state[c].target_pixels is None for c in CAMERAS):
            return None
        target_vec = np.full(4, np.nan, dtype=float)
        for cam in CAMERAS:
            pt = self.camera_state[cam].target_pixels
            if pt is not None:
                target_vec[rows((cam,))] = pt
        return target_vec

    def _joint_position_at(self, target_stamp_ns: int) -> np.ndarray | None:
        """Linearly interpolate (or nearest-match) 6D joint angles at an image timestamp."""
        if not self._joint_history:
            return None

        prev_item: tuple[int, np.ndarray] | None = None
        for stamp_ns, q in reversed(self._joint_history):
            if stamp_ns == target_stamp_ns:
                return q.copy()
            if stamp_ns < target_stamp_ns:
                if prev_item is not None:
                    t1, q1 = prev_item
                    gap_sec = (t1 - stamp_ns) / NS_PER_SEC
                    if 0.0 < gap_sec <= self.online_jac_max_pair_gap_sec:
                        alpha = (target_stamp_ns - stamp_ns) / float(t1 - stamp_ns)
                        return ((1.0 - alpha) * q + alpha * q1).copy()
                if (target_stamp_ns - stamp_ns) / NS_PER_SEC <= self.online_jac_max_joint_sync_gap_sec:
                    return q.copy()
                return None
            prev_item = (stamp_ns, q)

        oldest_stamp, oldest_q = self._joint_history[0]
        if abs(oldest_stamp - target_stamp_ns) / NS_PER_SEC <= self.online_jac_max_joint_sync_gap_sec:
            return oldest_q.copy()
        return None

    # -------------------------------------------------------------------------
    # Continuous Per-Camera Online RLS Jacobian Update
    # -------------------------------------------------------------------------

    def _can_update_jacobian_online(self) -> bool:
        """Check whether robot state allows online RLS Jacobian updates."""
        if not self.online_jac_enabled:
            return False
        if not self.driver_enabled or self.driver_mode != "VELOCITY":
            return False
        if self.online_jac_only_il_only:
            return self.phase == "ARMED" and self.control_mode == "IL_ONLY"
        # Continuous mode: update across both ARMED and ACTIVE (IL_ONLY, BLENDED, IBVS_ONLY).
        return self.phase in ("ARMED", "ACTIVE")

    def _maybe_update_jacobian_online(
        self,
        stamp_ns: int,
        points: dict[str, np.ndarray],
    ) -> None:
        """Update each camera's 2x6 Jacobian block independently from valid (dq, ds) pairs.

        Key properties:
          - Per-camera anchors accumulate joint displacement across high-FPS frames until
            ``||dq|| >= min_motion`` (or expire after ``max_pair_gap_sec``).
          - Cameras update independently so a single-camera blink does not stall the other
            camera or roll back its valid update.
          - Protected by step-size, innovation-residual, and per-camera rank guards.
        """
        if not self._can_update_jacobian_online():
            self._reset_jacobian_pair_history()
            return

        q_curr = self._joint_position_at(stamp_ns)
        if q_curr is None:
            return

        cmd_norm = float(np.linalg.norm(self.last_command))

        for idx, cam in enumerate(CAMERAS):
            if cam not in points:
                continue

            pt = np.asarray(points[cam], dtype=float)
            if pt.shape != (2,) or not np.isfinite(pt).all():
                continue

            anchor = self._jac_anchors[cam]
            if anchor is None:
                self._jac_anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())
                continue

            dt_sec = (stamp_ns - anchor.stamp_ns) / NS_PER_SEC
            if dt_sec <= 0.0:
                continue
            if dt_sec > self.online_jac_max_pair_gap_sec:
                self._jac_anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())
                continue

            dq = q_curr - anchor.q
            dq_norm = float(np.linalg.norm(dq))
            if not np.isfinite(dq).all() or dq_norm > self.online_jac_max_dq_rad:
                self._jac_anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())
                self.online_jac_rejected += 1
                continue

            # Keep anchor unchanged until enough joint displacement has accumulated.
            if dq_norm < self.estimator.min_motion:
                continue

            # In IL-only mode, also require a non-trivial IL command norm.
            if self.online_jac_only_il_only and cmd_norm < self.online_jac_min_il_norm:
                self._jac_anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())
                continue

            ds_cam = pt - anchor.pixel_uv
            # Advance anchor for this camera once the accumulated step is evaluated.
            self._jac_anchors[cam] = CameraJacobianAnchor(stamp_ns, q_curr, pt.copy())

            if not np.isfinite(ds_cam).all() or float(np.linalg.norm(ds_cam)) > self.online_jac_max_ds_px:
                self.online_jac_rejected += 1
                continue

            # Reject gross detection outliers when this camera already has a calibrated block.
            residual: float | None = None
            if self._is_camera_calibrated(cam):
                pred_ds = self.estimator.J[2 * idx : 2 * idx + 2] @ dq
                residual = float(np.linalg.norm(ds_cam - pred_ds))
                if not math.isfinite(residual) or residual > self.online_jac_max_residual_px:
                    self.online_jac_rejected += 1
                    continue

            ds_full = np.zeros(4, dtype=float)
            ds_full[2 * idx : 2 * idx + 2] = ds_cam
            mask = (idx == 0, idx == 1)

            # Snapshot only this camera's RLS state for per-camera rank-collapse rollback.
            j_block_backup = self.estimator.J[2 * idx : 2 * idx + 2].copy()
            p_backup = self.estimator.P[idx].copy()
            info_backup = self.estimator.information[idx].copy()
            samples_backup = int(self.estimator.camera_samples[idx])

            if not self.estimator.update(dq, ds_full, mask):
                continue

            block = self.estimator.J[2 * idx : 2 * idx + 2]
            if not np.isfinite(block).all() or np.linalg.matrix_rank(block) < 2:
                self.estimator.J[2 * idx : 2 * idx + 2] = j_block_backup
                self.estimator.P[idx] = p_backup
                self.estimator.information[idx] = info_backup
                self.estimator.camera_samples[idx] = samples_backup
                self.online_jac_rejected += 1
                continue

            self.online_jac_updates += 1
            if residual is not None:
                self.last_jac_residual_px = residual

    # -------------------------------------------------------------------------
    # ROS 2 Subscriptions
    # -------------------------------------------------------------------------

    def on_driver_enabled(self, msg: Bool) -> None:
        self.driver_enabled = bool(msg.data)
        self.last_driver_time_ns = self._now_ns()
        if not self.driver_enabled and self.phase in ("ARMED", "ACTIVE"):
            self._begin_stop("DRIVER_DISABLED", latch=False)

    def on_driver_mode(self, msg: String) -> None:
        self.driver_mode = msg.data
        self.last_mode_time_ns = self._now_ns()
        if msg.data in DRIVER_POSITIONING_MODES and self.phase in ("PRE_ENABLE", "ARMED", "ACTIVE"):
            self.get_logger().warning(
                f"UR driver entered {msg.data}; returning blend controller to IDLE without aborting moveJ."
            )
            self.phase = "IDLE"
            self.control_mode = "IDLE"
            self.reason = "DRIVER_POSITIONING_OWNS_MOTION"
            self.active_cameras = ()
            self._reset_prediction_state()
            self._reset_jacobian_pair_history()
            self.command_lpf.reset()
            self.blender.reset(0.0)
            self.last_command[:] = 0.0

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

        self.latest_q = q
        if len(msg.velocity) == DOF:
            qd = np.asarray([msg.velocity[i] for i in indices], dtype=float)
            if np.isfinite(qd).all():
                self.latest_qd = qd
        self.last_joint_time_ns = now_ns
        if not self._joint_history or stamp_ns > self._joint_history[-1][0]:
            self._joint_history.append((stamp_ns, q.copy()))

    def on_learned_qdot(self, message: Float64MultiArray) -> None:
        vector_in = np.asarray(message.data, dtype=float)
        if vector_in.shape != (DOF,) or not np.all(np.isfinite(vector_in)):
            if self.latch_stop_on_invalid_il and self.phase in ("ARMED", "ACTIVE"):
                self._begin_stop("INVALID_LEARNED_QDOT_PAYLOAD", latch=True)
            else:
                self.get_logger().warning("Ignoring non-finite or malformed /learned_qdot_raw")
            return
        self.latest_il_raw = vector_in.copy()
        self.latest_il_mono_ns = monotonic_ns()

    def _invalidate_tracking(self, reason: str, *, reset_jacobian: bool = True) -> None:
        self.tracking_valid = False
        self.consecutive_valid = 0
        self.valid_cameras = ()
        self.last_tracking_error = reason
        if reset_jacobian:
            self._reset_jacobian_pair_history()
        if self.tracking_invalid_since is None:
            self.tracking_invalid_since = monotonic()

    def on_tracking(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            stamp_ns = int(data["stamp_ns"])
            if stamp_ns <= 0 or (
                self.last_tracking_stamp_ns is not None and stamp_ns <= self.last_tracking_stamp_ns
            ):
                return

            now_ns = self._now_ns()
            self.last_tracking_stamp_ns = stamp_ns
            if not self._is_recent(stamp_ns, now_ns, self.motion_image_age_sec):
                self._invalidate_tracking("TRACKING_STAMP_STALE", reset_jacobian=True)
                return

            points = parse_points(data, "racket")
            self.valid_cameras = tuple(c for c in CAMERAS if c in points)

            # Update per-camera Jacobian independently for whichever cameras observed
            # valid racket pixel motion (even if required_cam_ibvs='both' and one camera blinked).
            if points:
                self._maybe_update_jacobian_online(stamp_ns, points)

            if not required_cameras(self.required_cam_ibvs, self.valid_cameras):
                self.detection_failures += 1
                self._invalidate_tracking("REQUIRED_CAMERA_MISSING", reset_jacobian=False)
                return

            racket_vec = vector(points)
            self.latest_racket_pixels = racket_vec
            self.last_image_time_ns = now_ns
            self.tracking_valid = True
            self.tracking_invalid_since = None
            self.consecutive_valid += 1
            self.last_tracking_error = None
            self.last_processing_ms = max(
                float(data[c].get("processing_ms", 0.0)) for c in CAMERAS
            )
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            self.tracking_parse_failures += 1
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
            if not self._is_recent(stamp_ns, now_ns, self.prediction_max_age_sec):
                age_ms = (now_ns - stamp_ns) / 1e6
                self._reject_all_cameras(
                    f"PREDICTION_STALE ({age_ms:.0f}ms > {self.prediction_max_age_sec * 1000:.0f}ms)",
                    rearm_if_active=False,
                )
                return

            if not self._is_stamp_aligned_with_tracking(stamp_ns):
                self._reject_all_cameras("PREDICTION_TRACKING_MISMATCH", rearm_if_active=False)
                return

            if self.phase in ("ARMED", "ACTIVE") and (
                self.armed_since_mono is None or received_mono <= self.armed_since_mono
            ):
                self._reject_all_cameras("PREDICTION_BEFORE_ARMING", rearm_if_active=False)
                return

            cameras_payload = data.get("cameras", {})
            accepted_this_frame = []
            for cam in CAMERAS:
                if self._evaluate_camera_prediction(
                    cam, cameras_payload.get(cam, {}), received_mono
                ):
                    accepted_this_frame.append(cam)

            selected = self._select_cameras_for_mode(tuple(accepted_this_frame))
            if selected:
                self.prediction_reason = "ACCEPTED"
                self.accepted_target_updates += 1
                if self.phase == "ACTIVE":
                    self.holding_committed_target = False
            else:
                self.prediction_reason = (
                    f"cam1={self.camera_state['cam1'].reason}, "
                    f"cam2={self.camera_state['cam2'].reason}"
                )
                if self.phase == "ACTIVE":
                    self.holding_committed_target = True

        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            self._reject_all_cameras(f"PARSE_ERROR: {exc}", rearm_if_active=False)

    def _evaluate_camera_prediction(
        self, camera: str, item: dict[str, Any], received_mono: float
    ) -> bool:
        st = self.camera_state[camera]

        if not self._is_camera_calibrated(camera):
            st.clear_uncommitted("UNCALIBRATED_CAMERA")
            return False

        if not item.get("target_accepted"):
            upstream = str(item.get("rejection_reason") or "TARGET_NOT_ACCEPTED")
            st.clear_uncommitted(upstream)
            return False

        arrival = float(item["time_to_target_sec"])
        point = np.asarray(item["target"], dtype=float)
        if not math.isfinite(arrival) or not (self.time_min_sec < arrival <= self.time_max_sec):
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

        if self.phase == "ACTIVE" and (
            st.commit_deadline_mono is not None
            or st.valid_frames >= self.required_prediction_frames
        ):
            st.commit_deadline_mono = self._compute_commit_deadline(arrival)

        return True

    def _reject_all_cameras(self, reason: str, rearm_if_active: bool) -> None:
        for st in self.camera_state.values():
            st.clear_uncommitted(reason)

        if self.phase == "ACTIVE":
            if rearm_if_active:
                self._return_to_armed(f"PREDICTION_REARM: {reason}")
            else:
                self.holding_committed_target = True

        self.prediction_reason = reason

    # -------------------------------------------------------------------------
    # Safety Gates
    # -------------------------------------------------------------------------

    def _pre_enable_failure(self, now_ns: int) -> str | None:
        if self.stop_latched:
            return "STOP_LATCHED_CALL_RESET_STOP"
        if self.phase != "IDLE":
            return f"PHASE_{self.phase}"
        if self.driver_mode in DRIVER_POSITIONING_MODES:
            return "DRIVER_POSITIONING"
        if self.driver_enabled or self.driver_mode != "DISABLED":
            return "DRIVER_NOT_DISABLED"
        if not self._is_driver_fresh(now_ns) or not self._is_recent(
            self.last_mode_time_ns, now_ns, 1.0
        ):
            return "DRIVER_STATUS_STALE"
        if self.require_calibrated_on_pre_enable and not self._is_jacobian_ready():
            return "CALIBRATION_NOT_READY"
        if not self._is_recent(self.last_joint_time_ns, now_ns, self.motion_joint_age_sec):
            return "JOINT_STATE_STALE"
        return None

    def _emergency_motion_failure(self, now_ns: int) -> str | None:
        """Faults that immediately stop velocity output and disable the UR driver."""
        if not self.driver_enabled:
            return "DRIVER_DISABLED"
        if not self._is_driver_fresh(now_ns):
            return "DRIVER_HEARTBEAT_TIMEOUT"
        if self.driver_mode != "VELOCITY" or not self._is_recent(
            self.last_mode_time_ns, now_ns, 1.0
        ):
            return "DRIVER_NOT_IN_VELOCITY_MODE"
        if not self._is_recent(self.last_joint_time_ns, now_ns, self.motion_joint_age_sec):
            return "JOINT_STATE_STALE"
        return None

    def _tracking_failure(self, now_ns: int) -> str | None:
        if not self.tracking_valid or self.latest_racket_pixels is None:
            return "TRACKING_LOST"
        if not self._is_recent(self.last_image_time_ns, now_ns, self.motion_image_age_sec):
            return "TRACKING_STALE"
        return None

    def _prediction_arming_failure(self, now_mono: float) -> str | None:
        if not self._is_jacobian_ready():
            return "JACOBIAN_NOT_READY"
        if self.prediction_received_mono is None:
            return "PREDICTION_MISSING"
        if now_mono - self.prediction_received_mono > self.prediction_max_age_sec:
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
    # ROS 2 Services
    # -------------------------------------------------------------------------

    def on_set_pre_enable(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        if not request.data:
            if self.phase != "IDLE":
                self._begin_stop("PRE_ENABLE_CANCELED", latch=False)
            response.success = True
            response.message = self.phase
            return response

        failure = self._pre_enable_failure(self._now_ns())
        response.success = failure is None
        if response.success:
            self.phase = "PRE_ENABLE"
            self.control_mode = "HOLD_ZERO"
            self.reason = "PRE_ENABLE_REQUESTED"
            self.command_lpf.reset()
            self.blender.reset(0.0)
            self._reset_jacobian_pair_history()
            self.last_command[:] = 0.0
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
            if self.phase != "IDLE":
                self._begin_stop("MANUAL_DEACTIVATION", latch=False)
            response.success = True
            response.message = self.phase
            return response

        now_ns = self._now_ns()
        failure = self._emergency_motion_failure(now_ns)
        if self.stop_latched:
            failure = "STOP_LATCHED_CALL_RESET_STOP"
        elif self.phase != "PRE_ENABLE":
            failure = f"PHASE_{self.phase}"

        response.success = failure is None
        if response.success:
            self.hit_cycle_count = 0
            self.command_lpf.reset()
            self.blender.reset(0.0)
            self._reset_jacobian_pair_history()
            self.last_command[:] = 0.0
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
        if self.phase != "IDLE":
            response.success = False
            response.message = f"Cannot reset stop while in phase={self.phase}; wait for IDLE."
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
                    "online_updates": self.online_jac_updates,
                },
            )
            response.success = True
            response.message = (
                f"Saved online-refined Jacobian ({self.online_jac_updates} updates) "
                f"to {self.calibration_path}"
            )
            self.get_logger().info(response.message)
        except Exception as exc:
            response.success = False
            response.message = f"Failed to save Jacobian: {exc}"
            self.get_logger().error(response.message)
        return response

    # -------------------------------------------------------------------------
    # Safety Conditioning, State Transitions & Emergency Stop
    # -------------------------------------------------------------------------

    def _apply_safety_filter(self, raw_cmd: np.ndarray, dt: float) -> np.ndarray:
        """Apply finite validation, 1st-order LPF, velocity clamp, and accel slew clamp."""
        vec = np.asarray(raw_cmd, dtype=float)
        if vec.shape != (DOF,) or not np.all(np.isfinite(vec)):
            raise ValueError("Non-finite raw velocity command before safety filter")

        filtered = self.command_lpf.update(vec, dt)
        vel_clamped = np.clip(filtered, -self.velocity_limit, self.velocity_limit)
        max_delta = self.acceleration_limit * dt
        command = np.clip(
            vel_clamped,
            self.last_command - max_delta,
            self.last_command + max_delta,
        )
        command = np.clip(command, -self.velocity_limit, self.velocity_limit)

        if not np.all(np.isfinite(command)):
            raise ValueError("Non-finite filtered velocity command")

        self.last_filter_clipped = bool(np.any(np.abs(vec) > self.velocity_limit))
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
        armed_flag = self.phase in ("ARMED", "ACTIVE") and not self.stop_latched
        self.armed_pub.publish(Bool(data=armed_flag))

    def _hold_zero_immediate(self) -> None:
        self.command_lpf.reset()
        self.last_command[:] = 0.0
        self._publish_command(ZERO_VELOCITY)

    def _enter_armed(self, reason: str, *, reset_jacobian: bool = False) -> None:
        self.phase = "ARMED"
        self.reason = reason
        self.armed_since_mono = monotonic()
        self.active_cameras = ()
        self.target_reached_in_cycle = False
        self.tracking_hold_since = None
        self.tracking_hold_reason = None
        self.last_ibvs_qdot = None
        self.last_arrival_sec = None
        self._reset_prediction_state()
        if reset_jacobian or self.online_jac_only_il_only:
            self._reset_jacobian_pair_history()

    def _return_to_armed(self, reason: str) -> None:
        """Exit ACTIVE cleanly without resetting LPF (or continuous RLS anchors)."""
        previous = self.phase
        self._enter_armed(reason, reset_jacobian=False)
        self.get_logger().info(
            f"Transitioned {previous} -> ARMED ({reason}) | "
            f"IL filter & online Jacobian updates active (cycles={self.hit_cycle_count})."
        )

    def _begin_stop(self, reason: str, *, latch: bool) -> None:
        if self.phase == "STOPPING":
            return
        self.reason = reason
        self.phase = "STOPPING"
        self.control_mode = "STOPPING"
        if latch:
            self.stop_latched = True
        self.active_cameras = ()
        self.target_reached_in_cycle = False
        self.last_ibvs_qdot = None
        self.last_arrival_sec = None
        self._reset_prediction_state()
        self._reset_jacobian_pair_history()
        self.command_lpf.reset()
        self.blender.reset(0.0)
        self.last_command[:] = 0.0
        self.stop_started_mono = monotonic()
        self.disable_accepted = False
        self.disable_error = None
        self.get_logger().warning(
            f"Blend controller STOPPING (latch={latch}, disabling driver): {reason}"
        )
        self._request_driver_disable()

    def _request_driver_disable(self) -> None:
        if self.phase != "STOPPING" or not self.disable_client.service_is_ready():
            return
        if self.disable_future is not None and not self.disable_future.done():
            return
        if monotonic() - self.disable_last_request_mono < 0.5:
            return

        self.disable_last_request_mono = monotonic()
        self.disable_future = self.disable_client.call_async(SetBool.Request(data=False))
        self.disable_future.add_done_callback(self._on_disable_done)

    def _on_disable_done(self, future: Any) -> None:
        try:
            response = future.result()
            self.disable_accepted = bool(response.success)
            if not response.success:
                self.disable_error = response.message
        except Exception as exc:
            self.disable_error = str(exc)

    def _tick_stopping(self, now_ns: int) -> None:
        self._publish_command(ZERO_VELOCITY)
        if (
            self.driver_mode == "DISABLED"
            and not self.driver_enabled
            and self._is_driver_fresh(now_ns)
            and self._is_recent(self.last_mode_time_ns, now_ns, 1.0)
        ):
            self.phase = "IDLE"
            self.control_mode = "IDLE"
            self.get_logger().info(f"Blend controller stopped cleanly -> IDLE ({self.reason}).")
            return

        self._request_driver_disable()
        if self.stop_started_mono is not None and monotonic() - self.stop_started_mono > 2.0:
            self.get_logger().error(
                "UR driver disable unconfirmed; retrying /ur_driver/set_enabled(false)."
            )
            self.stop_started_mono = monotonic()

    # -------------------------------------------------------------------------
    # Main Control Loop (100 Hz)
    # -------------------------------------------------------------------------

    def _tick_pre_enable(self) -> None:
        if self.driver_mode in DRIVER_POSITIONING_MODES:
            self.phase = "IDLE"
            self.control_mode = "IDLE"
            self.reason = "DRIVER_POSITIONING_OWNS_MOTION"
            return
        self.control_mode = "HOLD_ZERO"
        self._hold_zero_immediate()

    def _tick_armed(self, now_ns: int, now_mono_ns: int, dt: float) -> None:
        emergency = self._emergency_motion_failure(now_ns)
        if emergency:
            self._begin_stop(emergency, latch=True)
            return

        now_mono = monotonic()
        # Check whether a valid ball flight has been confirmed to enter ACTIVE (IBVS-prioritized).
        tracking_failure = self._tracking_failure(now_ns)
        recovery_pending = (
            "TRACKING_RECOVERY_PENDING"
            if self.consecutive_valid < self.valid_recovery_frames
            else None
        )
        pred_failure = self._prediction_arming_failure(now_mono)
        ready_cams = self._ready_arm_cameras(now_mono)

        gate_failure = (
            tracking_failure
            or recovery_pending
            or pred_failure
            or ("NO_READY_CONTROL_CAMERA" if not ready_cams else None)
        )

        if gate_failure is None:
            self.hit_cycle_count += 1
            self.active_cameras = ready_cams
            self.target_reached_in_cycle = False
            self.holding_committed_target = False
            self.tracking_hold_since = None
            self.tracking_hold_reason = None
            if self.online_jac_only_il_only:
                self._reset_jacobian_pair_history()
            for cam in ready_cams:
                st = self.camera_state[cam]
                st.commit_deadline_mono = self._compute_commit_deadline(st.arrival_sec)

            self.phase = "ACTIVE"
            self.reason = "VALID_FLIGHT_CONFIRMED"
            arrivals = {
                c: round(self.camera_state[c].arrival_sec, 3)
                for c in ready_cams
                if self.camera_state[c].arrival_sec is not None
            }
            self.get_logger().info(
                f"Ball #{self.hit_cycle_count} confirmed: ARMED -> ACTIVE | "
                f"cameras={self.active_cameras} | arrival={arrivals} | "
                f"hold_margin={self.target_hold_margin_sec:.2f}s"
            )
            # Execute ACTIVE immediately on this tick to minimize reaction latency.
            self._tick_active(now_ns, now_mono_ns, dt)
            return

        # No valid IBVS target: do NOT publish /ibvs_qdot_raw.
        # Serve as safety filter for /learned_qdot_raw if available, else command zero velocity.
        self.last_ibvs_qdot = None
        self.last_arrival_sec = None
        qdot_il, _il_age = self._get_fresh_il_command(now_mono_ns)

        decision = self.blender.blend(
            qdot_ibvs=None,
            qdot_il=qdot_il,
            arrival_sec=None,
            target_reached=False,
            q_robot=self.latest_q,
            image_jacobian=None,
            dt=dt,
        )
        self.last_decision = decision
        self.control_mode = decision.mode
        self.reason = (
            "IL_ONLY_SAFETY_FILTERED" if qdot_il is not None else "NO_MOTION_HOLDING_ZERO"
        )

        # Smoothly filter IL command or smoothly ramp to zero if IL stream stopped.
        safe_cmd = self._apply_safety_filter(decision.command, dt)
        self._publish_command(safe_cmd)

        if now_mono - self.last_armed_log_mono > 3.0:
            self.last_armed_log_mono = now_mono
            self.get_logger().info(
                f"ARMED ({self.control_mode}) | il_fresh={qdot_il is not None} | "
                f"ibvs_gate={gate_failure} | jac_updates={self.online_jac_updates} | "
                f"cycles={self.hit_cycle_count}"
            )

    def _tick_active(self, now_ns: int, now_mono_ns: int, dt: float) -> None:
        emergency = self._emergency_motion_failure(now_ns)
        if emergency:
            self._begin_stop(emergency, latch=True)
            return

        now_mono = monotonic()
        qdot_il, _il_age = self._get_fresh_il_command(now_mono_ns)

        # Expire committed camera targets once arrival + hold_margin (0.25 s) passes.
        for st in self.camera_state.values():
            if st.commit_deadline_mono is not None and now_mono > st.commit_deadline_mono:
                st.commit_deadline_mono = None

        committed_cams = self._committed_cameras(now_mono)
        if not committed_cams:
            self._return_to_armed("TARGET_HOLD_EXPIRED")
            # Immediately run ARMED fallback on this tick so IL resumes without a dropped tick.
            self._tick_armed(now_ns, now_mono_ns, dt)
            return

        tracking_failure = self._tracking_failure(now_ns)
        usable_cams = (
            self._select_cameras_for_mode(
                tuple(c for c in committed_cams if c in self.valid_cameras)
            )
            if tracking_failure is None
            else ()
        )

        if tracking_failure is not None or not usable_cams:
            hold_reason = tracking_failure or "ACTIVE_CAMERA_RACKET_MISSING"
            if self.tracking_hold_since is None:
                self.tracking_hold_since = now_mono
                self.tracking_hold_reason = hold_reason

            if now_mono - self.tracking_hold_since >= self.tracking_loss_grace_sec:
                self._return_to_armed(f"TRACKING_LOSS_REARM: {self.tracking_hold_reason}")
                self._tick_armed(now_ns, now_mono_ns, dt)
                return

            # Brief tracking-loss grace window: either hold zero (default) or fall back to IL.
            fallback_il = qdot_il if self.fallback_to_il_on_tracking_loss else None
            decision = self.blender.blend(
                qdot_ibvs=None,
                qdot_il=fallback_il,
                arrival_sec=None,
                target_reached=False,
                q_robot=self.latest_q,
                image_jacobian=None,
                dt=dt,
            )
            self.last_decision = decision
            self.last_ibvs_qdot = None
            self.control_mode = decision.mode
            self.reason = f"TRACKING_GRACE_{hold_reason}"
            self._publish_command(self._apply_safety_filter(decision.command, dt))
            return

        if self.tracking_hold_since is not None:
            if self.consecutive_valid >= self.valid_recovery_frames:
                self.tracking_hold_since = None
                self.tracking_hold_reason = None
            elif now_mono - self.tracking_hold_since >= self.tracking_loss_grace_sec:
                self._return_to_armed("TRACKING_RECOVERY_REARM")
                self._tick_armed(now_ns, now_mono_ns, dt)
                return
            else:
                safe_cmd = self._apply_safety_filter(ZERO_VELOCITY, dt)
                self.control_mode = "HOLD_ZERO"
                self.reason = "TRACKING_RECOVERING"
                self._publish_command(safe_cmd)
                return

        if usable_cams != self.active_cameras:
            self.get_logger().info(
                f"Active IBVS cameras updated: {self.active_cameras} -> {usable_cams}"
            )
            self.active_cameras = usable_cams

        target_vec = self._assembled_target_vector()
        if target_vec is None or self.latest_racket_pixels is None:
            self._return_to_armed("TARGET_MISSING_REARM")
            self._tick_armed(now_ns, now_mono_ns, dt)
            return

        selected_rows = rows(self.active_cameras)
        j_sub = self.estimator.J[selected_rows, :]
        qdot_ibvs, error_px, reached = self.controller.compute(
            self.latest_racket_pixels[selected_rows],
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

        # Publish raw IBVS velocity ONLY when a valid target is active.
        self.last_ibvs_qdot = qdot_ibvs.copy()
        self._publish_ibvs_raw(qdot_ibvs)

        # Estimate shortest remaining arrival time across active cameras.
        rem_arrivals = [
            t
            for c in self.active_cameras
            if (t := self.camera_state[c].remaining_arrival_sec(now_mono)) is not None
        ]
        arrival_sec = min(rem_arrivals) if rem_arrivals else None
        self.last_arrival_sec = arrival_sec

        decision = self.blender.blend(
            qdot_ibvs=qdot_ibvs,
            qdot_il=qdot_il,
            arrival_sec=arrival_sec,
            target_reached=reached,
            q_robot=self.latest_q,
            image_jacobian=j_sub,
            dt=dt,
        )
        self.last_decision = decision
        self.control_mode = decision.mode
        self.reason = "TARGET_REACHED_HOLDING" if reached else f"ACTIVE_{decision.mode}"

        safe_cmd = self._apply_safety_filter(decision.command, dt)
        self._publish_command(safe_cmd)

    def control_tick(self) -> None:
        started = perf_counter()
        now_ns = self._now_ns()
        now_mono_ns = monotonic_ns()
        nominal_dt = 1.0 / self.control_hz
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
            if self.phase == "PRE_ENABLE":
                self._tick_pre_enable()
            elif self.phase == "ARMED":
                self._tick_armed(now_ns, now_mono_ns, dt)
            elif self.phase == "ACTIVE":
                self._tick_active(now_ns, now_mono_ns, dt)

            if self.phase == "STOPPING":
                self._tick_stopping(now_ns)

            # Always keep /learning_controller/armed fresh at 100 Hz.
            self._publish_armed_flag()
        except Exception as exc:
            self.get_logger().error(f"Blend control tick error: {exc}")
            if self.phase in ("PRE_ENABLE", "ARMED", "ACTIVE"):
                self._begin_stop(f"CONTROL_ERROR: {exc}", latch=True)
                self._tick_stopping(now_ns)
            self._publish_armed_flag()
        finally:
            self.last_control_processing_ms = (perf_counter() - started) * 1000.0

    # -------------------------------------------------------------------------
    # Diagnostics Publishers
    # -------------------------------------------------------------------------

    def publish_status(self) -> None:
        now_ns = self._now_ns()
        now_mono = monotonic()
        now_mono_ns = monotonic_ns()

        il_cmd, il_age = self._get_fresh_il_command(now_mono_ns)
        hold_age_ms = (
            (now_mono - self.tracking_hold_since) * 1000.0
            if self.tracking_hold_since is not None
            else None
        )
        remaining_deadlines = [
            max(0.0, (st.commit_deadline_mono - now_mono) * 1000.0)
            for st in self.camera_state.values()
            if st.commit_deadline_mono is not None and now_mono <= st.commit_deadline_mono
        ]
        commit_remaining_ms = max(remaining_deadlines) if remaining_deadlines else None

        accepted_cams = tuple(c for c in CAMERAS if self.camera_state[c].accepted)
        prediction_accepted = bool(self._select_cameras_for_mode(accepted_cams))
        pred_times = {
            c: self.camera_state[c].remaining_arrival_sec(now_mono)
            for c in CAMERAS
            if self.camera_state[c].arrival_sec is not None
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

        report = {
            "phase": self.phase,
            "control_mode": self.control_mode,
            "reason": self.reason,
            "stop_latched": self.stop_latched,
            "hit_cycle_count": self.hit_cycle_count,
            "target_reached_in_cycle": self.target_reached_in_cycle,
            "driver_mode": self.driver_mode,
            "driver_enabled": self.driver_enabled,
            "driver_fresh": self._is_driver_fresh(now_ns),
            "pre_enable_failure": self._pre_enable_failure(now_ns) if self.phase == "IDLE" else None,
            "loaded_calibration": self.loaded_calibration,
            "jacobian_ready": self._is_jacobian_ready(),
            "camera_samples": self.estimator.camera_samples,
            "camera_ranks": self.estimator.camera_ranks,
            "online_jacobian_updates": self.online_jac_updates,
            "online_jacobian_rejected": self.online_jac_rejected,
            "online_jacobian_residual_px": self.last_jac_residual_px,
            "required_cam_ibvs": self.required_cam_ibvs,
            "valid_cameras": self.valid_cameras,
            "target_cameras": self._target_cameras(now_mono),
            "active_cameras": self.active_cameras,
            "tracking_valid": self.tracking_valid,
            "tracking_error": self.last_tracking_error,
            "tracking_hold_active": self.tracking_hold_since is not None,
            "tracking_hold_reason": self.tracking_hold_reason,
            "tracking_hold_age_ms": hold_age_ms,
            "consecutive_valid": self.consecutive_valid,
            "image_age_ms": (
                (now_ns - self.last_image_time_ns) / 1e6
                if self.last_image_time_ns is not None
                else None
            ),
            "prediction_enabled": self.prediction_enabled,
            "prediction_accepted": prediction_accepted,
            "prediction_reason": self.prediction_reason,
            "prediction_gate_failure": self._prediction_arming_failure(now_mono),
            "prediction_time_to_target_sec": pred_times,
            "arrival_time_sec": self.last_arrival_sec,
            "holding_committed_target": self.holding_committed_target,
            "target_commit_remaining_ms": commit_remaining_ms,
            "error_px": self.last_error_px,
            "racket_pixels": self.latest_racket_pixels,
            "target_pixels": self._assembled_target_vector(),
            # Blending & Imitation Learning telemetry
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

        try:
            self.status_pub.publish(String(data=json.dumps(json_safe(report), allow_nan=False)))
            # Lightweight summary on /learning_controller/filter_status for IL CLI parity.
            filter_summary = {
                "state": f"{self.phase}:{self.control_mode}",
                "reason": self.reason,
                "w_ibvs": round(report["w_ibvs"], 3),
                "w_il": round(report["w_il"], 3),
                "il_fresh": report["il_fresh"],
                "il_age_ms": report["il_age_ms"],
                "cmd_norm": report["cmd_qdot_norm"],
                "raw_clipped": self.last_filter_clipped,
            }
            self.filter_status_pub.publish(
                String(data=json.dumps(json_safe(filter_summary), allow_nan=False))
            )
        except (TypeError, ValueError, OverflowError) as exc:
            self.get_logger().error(f"Diagnostic serialization error: {exc}")

    def destroy_node(self) -> bool:
        if self.online_jac_autosave and self.online_jac_updates > 0:
            try:
                self.estimator.save_yaml(
                    self.calibration_path,
                    metadata={
                        "source": "ibvs_blend_control_node_autosave",
                        "online_updates": self.online_jac_updates,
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
            if node.phase != "IDLE":
                node._begin_stop("SHUTDOWN", latch=False)
                node._publish_command(ZERO_VELOCITY)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()