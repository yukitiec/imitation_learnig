"""Camera-selectable, prediction-gated hitting IBVS controller.

Supports `required_cam_ibvs` modes:
  - 'both'  : Requires calibrated Jacobian, racket tracking, and accepted ball
              prediction on BOTH cam1 and cam2 (4x6 IBVS).
  - 'either': Arms and controls using whichever calibrated camera(s) have valid
              racket tracking and accepted ball prediction (2x6 or 4x6 IBVS),
              with seamless fallback if one camera drops out mid-swing.
  - 'cam1' / 'cam2': Uses only the specified camera (2x6 IBVS).

State machine:
  IDLE       - Publishes no commands. Waits for /ibvs_hit/set_pre_enable(true).
  PRE_ENABLE - Publishes zero joint velocity so the UR driver can be enabled.
  ARMED      - Publishes zero velocity until consecutive valid ball predictions
               confirm a flight on the required camera(s).
  ACTIVE     - Drives the racket toward the confirmed intercept target(s).
               Fresh predictions refine targets and extend commit deadlines;
               brief loss of ball prediction near impact holds the committed
               target until TARGET_REACHED or the commit deadline expires.
  STOPPING   - Publishes zero velocity and asynchronously disables the UR driver
               until DISABLED mode is confirmed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from time import monotonic, perf_counter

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
from mpc_pkg.ibvs.online_jacobian_estimator import JOINTS, OnlineJacobianEstimator

CAMERAS = ("cam1", "cam2")
VALID_CAMERA_MODES = ("both", "either", "cam1", "cam2")
DRIVER_POSITIONING_MODES = ("INITIALIZING", "INITIAL_STOPPING", "WARMUP", "WARMUP_STOPPING")
ZERO_VELOCITY = np.zeros(6, dtype=float)
NS_PER_SEC = 1_000_000_000


def json_safe(value):
    """Convert NumPy values to strict JSON-serializable Python types."""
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


class IBVSHitControlNode(Node):
    def __init__(self):
        super().__init__("ibvs_hit_control_node")

        config_path = Path(
            self.declare_parameter(
                "config_path", "/workspace/src/mpc_pkg/config/ibvs.yaml"
            ).value
        )
        grace_override = float(
            self.declare_parameter("tracking_loss_grace_sec", -1.0).value
        )

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Expected ibvs.yaml root mapping")

        self.cfg = config["ibvs_control"]
        adaptive_cfg = config.get("adaptive_target", {})
        safety_cfg = config.get("safety_filter", {})
        warmup_cfg = config.get("warmup", {})

        self.required_cam_ibvs = str(self.cfg.get("required_cam_ibvs", "both")).strip().lower()
        if self.required_cam_ibvs not in VALID_CAMERA_MODES:
            raise ValueError(f"Invalid required_cam_ibvs: {self.required_cam_ibvs}")

        self.calibration_path = Path(
            warmup_cfg.get(
                "jacobian_file",
                "/workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml",
            )
        )
        self.estimator = OnlineJacobianEstimator(
            self.cfg["forgetting"],
            self.cfg["covariance"],
            self.cfg["min_joint_motion_rad"],
        )
        self.controller = IBVSController(
            self.cfg["gain"],
            self.cfg["damping"],
            self.cfg["max_joint_velocity_rad_s"],
            self.cfg["tolerance_px"],
        )

        self.velocity_limit = self._parse_joint_limits(
            safety_cfg.get("maximum_joint_velocity", [0.1] * 6)
        )
        self.acceleration_limit = self._parse_joint_limits(
            safety_cfg.get("maximum_joint_acceleration", [0.5] * 6)
        )

        # Timing and safety gates.
        # Keep end-to-end prediction latency distinct from MultiTrackPredictor's
        # inter-frame gap (adaptive_target.max_tracking_age_sec) so normal
        # vision + prediction processing time does not drop valid frames.
        self.control_hz = float(self.cfg["control_hz"])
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
        self.time_min_sec = float(adaptive_cfg.get("time_min_to_target", 0.05))
        self.time_max_sec = float(adaptive_cfg.get("time_max_to_target", 2.0))
        self.armed_timeout_sec = float(adaptive_cfg.get("hit_arm_timeout_sec", 15.0))
        self.required_prediction_frames = max(
            2, int(adaptive_cfg.get("hit_arm_valid_frames", 2))
        )
        self.target_hold_margin_sec = float(
            adaptive_cfg.get("hit_target_hold_margin_sec", 0.35)
        )

        self._validate_timing(raw_grace)
        self.tracking_loss_grace_sec = min(raw_grace, self.motion_image_age_sec)

        # State machine & calibration
        self.phase = "IDLE"
        self.reason = "STARTUP"
        self.loaded_calibration = False

        # UR driver state
        self.driver_enabled = False
        self.driver_mode = None
        self.last_driver_time_ns = None
        self.last_mode_time_ns = None
        self.last_joint_time_ns = None

        # Racket tracking state (per frame)
        self.last_image_time_ns = None
        self.last_tracking_stamp_ns = None
        self.latest_racket_pixels = None
        self.valid_cameras: tuple[str, ...] = ()
        self.tracking_valid = False
        self.tracking_invalid_since = None
        self.tracking_hold_since = None
        self.tracking_hold_reason = None
        self.consecutive_valid = 0
        self.cam1_found = False
        self.cam2_found = False
        self.last_tracking_error = None
        self.detection_failures = 0
        self.tracking_parse_failures = 0
        self.last_processing_ms = None

        # Per-camera prediction & target commitment state.
        # Storing state per camera allows `either` mode to arm and control on
        # cam1 or cam2 independently without cross-camera resets.
        self.manual_target_pixels = None
        self.active_cameras: tuple[str, ...] = ()
        self.prediction_stamp_ns = None
        self.prediction_received_mono = None
        self.prediction_enabled = False
        self.prediction_reason = "NO_PREDICTION"
        self.accepted_target_updates = 0
        self.holding_committed_target = False
        self._reset_prediction_state()

        # Control execution & stopping state
        self.armed_since_mono = None
        self.stop_started_mono = None
        self.disable_future = None
        self.disable_last_request_mono = -1e9
        self.disable_accepted = False
        self.disable_error = None
        self.last_command = ZERO_VELOCITY.copy()
        self.last_command_ns = None
        self.last_error_px = None
        self.last_control_processing_ms = None
        self.last_publish_mono = None
        self.max_publish_gap_ms = 0.0
        self.last_armed_log_mono = 0.0
        self.last_disabled_pred_warn_mono = 0.0

        # ROS 2 interfaces
        self.cmd_pub = self.create_publisher(Float64MultiArray, "/robot_qdot_cmd", 10)
        self.status_pub = self.create_publisher(String, "/ibvs_hit/control_status", 10)

        self.joint_sub = self.create_subscription(
            JointState, "/q_robot", self.on_joint, qos_profile_sensor_data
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

        self.disable_client = self.create_client(SetBool, "/ur_driver/set_enabled")
        self.set_active_srv = self.create_service(
            SetBool, "/ibvs_hit/set_active", self.on_set_active
        )
        self.set_pre_enable_srv = self.create_service(
            SetBool, "/ibvs_hit/set_pre_enable", self.on_set_pre_enable
        )
        self.save_jacobian_srv = self.create_service(
            Trigger, "/ibvs_hit/save_jacobian", self.on_save_calibration
        )

        self._load_calibration()

        self.control_timer = self.create_timer(1.0 / self.control_hz, self.control_tick)
        self.diagnostic_timer = self.create_timer(0.2, self.publish_status)

        calibrated = self._calibrated_cameras()
        self.get_logger().info(
            f"Hitting IBVS ready in IDLE | required_cam={self.required_cam_ibvs} | "
            f"calibrated_cameras={calibrated} | jacobian_ready={self._is_jacobian_ready()} | "
            f"pred_max_age={self.prediction_max_age_sec:.2f}s | "
            f"required_pred_frames={self.required_prediction_frames}"
        )
        if self.required_cam_ibvs == "either" and len(calibrated) == 1:
            missing = [c for c in CAMERAS if c not in calibrated]
            self.get_logger().warning(
                f"required_cam_ibvs='either' but ONLY {calibrated} passed calibration thresholds "
                f"(uncalibrated: {missing}, samples={self.estimator.camera_samples.tolist()}, "
                f"ranks={self.estimator.camera_ranks}). Predictions on {missing} will be ignored!"
            )

    # -------------------------------------------------------------------------
    # Configuration & Calibration
    # -------------------------------------------------------------------------

    def _reset_prediction_state(self) -> None:
        """Clear all per-camera prediction and target commitment state."""
        self.camera_valid_pred_frames: dict[str, int] = {c: 0 for c in CAMERAS}
        self.camera_pred_accepted: dict[str, bool] = {c: False for c in CAMERAS}
        self.camera_pred_reason: dict[str, str] = {c: "NO_PREDICTION" for c in CAMERAS}
        self.camera_target_pixels: dict[str, np.ndarray | None] = {c: None for c in CAMERAS}
        self.camera_pred_times: dict[str, float | None] = {c: None for c in CAMERAS}
        self.camera_last_pred_mono: dict[str, float | None] = {c: None for c in CAMERAS}
        self.camera_target_deadlines: dict[str, float | None] = {c: None for c in CAMERAS}
        self.holding_committed_target = False

    @staticmethod
    def _parse_joint_limits(values) -> np.ndarray:
        limits = np.asarray(values, dtype=float)
        if limits.shape != (6,) or not np.isfinite(limits).all() or np.any(limits <= 0.0):
            raise ValueError("Six positive finite joint limits are required")
        return limits

    def _validate_timing(self, raw_grace: float) -> None:
        positive_values = (
            self.control_hz,
            self.motion_image_age_sec,
            self.motion_joint_age_sec,
            self.prediction_max_age_sec,
            self.time_min_sec,
            self.time_max_sec,
            self.armed_timeout_sec,
            self.target_hold_margin_sec,
        )
        if (
            any(not math.isfinite(v) or v <= 0.0 for v in positive_values)
            or self.time_min_sec >= self.time_max_sec
        ):
            raise ValueError("Invalid control or prediction timing parameters")
        if not math.isfinite(raw_grace) or raw_grace < 0.0:
            raise ValueError("tracking_loss_grace_sec must be finite and non-negative")

    def _load_calibration(self) -> None:
        if not self.calibration_path.is_file():
            self.get_logger().error(
                f"Calibrated Jacobian file not found: {self.calibration_path}. "
                "Run manual IBVS warm-up and call /ibvs/save_jacobian first."
            )
            return
        try:
            self.estimator.load_yaml(self.calibration_path)
            self.loaded_calibration = bool(self.estimator.loaded_cameras)
            self.get_logger().info(
                f"Loaded Jacobian calibration from {self.calibration_path}: "
                f"loaded={sorted(self.estimator.loaded_cameras)} "
                f"samples={self.estimator.camera_samples.tolist()} "
                f"ranks={self.estimator.camera_ranks} "
                f"(thresholds: min_samples={self.cfg['min_samples']}, "
                f"min_rank={self.cfg['min_excitation_rank']})"
            )
        except Exception as exc:
            self.get_logger().error(f"Failed to load calibration {self.calibration_path}: {exc}")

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
        """Check stamp freshness while tolerating minor inter-node clock jitter."""
        if stamp_ns is None:
            return False
        age_sec = (now_ns - stamp_ns) / NS_PER_SEC
        return -max_future_skew_sec <= age_sec <= max_age_sec

    def _is_driver_fresh(self, now_ns: int) -> bool:
        return self._is_recent(self.last_driver_time_ns, now_ns, 1.0)

    def _is_camera_calibrated(self, camera: str) -> bool:
        return (
            self.loaded_calibration
            and camera in self.estimator.loaded_cameras
            and self.estimator.ready(
                (camera,),
                self.cfg["min_samples"],
                self.cfg["min_excitation_rank"],
                True,
            )
        )

    def _calibrated_cameras(self) -> tuple[str, ...]:
        return tuple(c for c in CAMERAS if self._is_camera_calibrated(c))

    def _is_jacobian_ready(self) -> bool:
        return bool(self._select_cameras_for_mode(self._calibrated_cameras()))

    def _select_cameras_for_mode(self, available: tuple[str, ...]) -> tuple[str, ...]:
        """Filter an available camera tuple according to required_cam_ibvs."""
        available = tuple(c for c in CAMERAS if c in available)
        if self.required_cam_ibvs == "both":
            return CAMERAS if len(available) == 2 else ()
        if self.required_cam_ibvs == "either":
            return available
        return (self.required_cam_ibvs,) if self.required_cam_ibvs in available else ()

    def _is_stamp_aligned_with_tracking(self, pred_stamp_ns: int) -> bool:
        if self.last_tracking_stamp_ns is None:
            return False
        lag_sec = abs(self.last_tracking_stamp_ns - pred_stamp_ns) / NS_PER_SEC
        return lag_sec <= self.prediction_tracking_lag_sec

    def _compute_commit_deadline(self, arrival_sec: float) -> float:
        """Compute monotonic deadline until which a confirmed intercept stays valid."""
        hold_duration = min(
            max(arrival_sec + self.target_hold_margin_sec, self.prediction_max_age_sec),
            self.time_max_sec + self.target_hold_margin_sec,
        )
        return monotonic() + hold_duration

    def _ready_arm_cameras(self, now_mono: float) -> tuple[str, ...]:
        """Return cameras ready to transition ARMED -> ACTIVE under required_cam_ibvs."""
        ready = []
        for cam in CAMERAS:
            last_pred = self.camera_last_pred_mono[cam]
            pred_fresh = last_pred is not None and (now_mono - last_pred) <= self.prediction_max_age_sec
            if (
                self._is_camera_calibrated(cam)
                and cam in self.valid_cameras
                and self.camera_target_pixels[cam] is not None
                and self.camera_pred_times[cam] is not None
                and pred_fresh
                and self.camera_valid_pred_frames[cam] >= self.required_prediction_frames
            ):
                ready.append(cam)
        return self._select_cameras_for_mode(tuple(ready))

    def _committed_active_cameras(self, now_mono: float) -> tuple[str, ...]:
        """Return calibrated cameras that still hold an unexpired committed target."""
        committed = []
        for cam in CAMERAS:
            deadline = self.camera_target_deadlines[cam]
            if (
                self._is_camera_calibrated(cam)
                and self.camera_target_pixels[cam] is not None
                and deadline is not None
                and now_mono <= deadline
            ):
                committed.append(cam)
        return self._select_cameras_for_mode(tuple(committed))

    def _assembled_target_vector(self) -> np.ndarray | None:
        """Assemble canonical 4-element [cam1_u, cam1_v, cam2_u, cam2_v] target vector."""
        if all(self.camera_target_pixels[c] is None for c in CAMERAS):
            return None
        target_vec = np.full(4, np.nan, dtype=float)
        for cam in CAMERAS:
            pt = self.camera_target_pixels[cam]
            if pt is not None:
                target_vec[rows((cam,))] = pt
        return target_vec

    # -------------------------------------------------------------------------
    # ROS 2 Subscriptions
    # -------------------------------------------------------------------------

    def on_driver_enabled(self, msg: Bool) -> None:
        self.driver_enabled = bool(msg.data)
        self.last_driver_time_ns = self._now_ns()
        if not self.driver_enabled and self.phase in ("ARMED", "ACTIVE"):
            self._begin_stop("DRIVER_DISABLED")

    def on_driver_mode(self, msg: String) -> None:
        self.driver_mode = msg.data
        self.last_mode_time_ns = self._now_ns()
        if msg.data in DRIVER_POSITIONING_MODES and self.phase in ("PRE_ENABLE", "ARMED", "ACTIVE"):
            self.get_logger().warning(
                f"UR driver entered {msg.data}; returning hit controller to IDLE without aborting moveJ."
            )
            self.phase = "IDLE"
            self.reason = "DRIVER_POSITIONING_OWNS_MOTION"
            self.active_cameras = ()
            self.last_command_ns = None

    def on_joint(self, msg: JointState) -> None:
        if len(msg.position) != 6:
            return
        if msg.name:
            if any(name not in msg.name for name in JOINTS):
                return
            indices = [msg.name.index(name) for name in JOINTS]
        else:
            indices = list(range(6))

        q = np.asarray([msg.position[i] for i in indices], dtype=float)
        if np.isfinite(q).all():
            self.last_joint_time_ns = self._now_ns()

    def _invalidate_tracking(self, reason: str) -> None:
        self.tracking_valid = False
        self.consecutive_valid = 0
        self.valid_cameras = ()
        self.last_tracking_error = reason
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
                self._invalidate_tracking("TRACKING_STAMP_STALE")
                return

            points = parse_points(data, "racket")
            self.valid_cameras = tuple(c for c in CAMERAS if c in points)
            self.cam1_found = "cam1" in points
            self.cam2_found = "cam2" in points

            if not required_cameras(self.required_cam_ibvs, self.valid_cameras):
                self.detection_failures += 1
                self._invalidate_tracking("REQUIRED_CAMERA_MISSING")
                return

            self.latest_racket_pixels = vector(points)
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
            self._invalidate_tracking(f"INVALID_TRACKING: {exc}")

    def on_manual_target(self, msg: String) -> None:
        try:
            self.manual_target_pixels = vector(parse_targets(json.loads(msg.data)))
        except (ValueError, KeyError, TypeError, IndexError):
            pass  # Manual targets never authorize hitting motion.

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
                if received_mono - self.last_disabled_pred_warn_mono > 2.0:
                    self.last_disabled_pred_warn_mono = received_mono
                    self.get_logger().warning(
                        "Received /ibvs/adaptive_prediction with enabled=false. "
                        "Call /ibvs/adaptive_target_enabled (data: true) or launch with "
                        "adaptive_target_enabled:=true."
                    )
                self._reject_all_cameras("PREDICTION_DISABLED", fatal_in_active=True)
                return

            now_ns = self._now_ns()
            if not self._is_recent(stamp_ns, now_ns, self.prediction_max_age_sec):
                age_ms = (now_ns - stamp_ns) / 1e6
                self._reject_all_cameras(
                    f"PREDICTION_STALE ({age_ms:.0f}ms > {self.prediction_max_age_sec*1000:.0f}ms)",
                    fatal_in_active=False,
                )
                return

            if not self._is_stamp_aligned_with_tracking(stamp_ns):
                self._reject_all_cameras("PREDICTION_TRACKING_MISMATCH", fatal_in_active=False)
                return

            if self.phase in ("ARMED", "ACTIVE") and (
                self.armed_since_mono is None or received_mono <= self.armed_since_mono
            ):
                self._reject_all_cameras("PREDICTION_BEFORE_ARMING", fatal_in_active=False)
                return

            # Evaluate each camera independently so one camera failing never
            # wipes out the other camera's confirmation count or committed target.
            cameras_payload = data.get("cameras", {})
            accepted_this_frame = []
            for cam in CAMERAS:
                accepted, reason = self._evaluate_camera_prediction(
                    cam, cameras_payload.get(cam, {}), received_mono
                )
                self.camera_pred_accepted[cam] = accepted
                self.camera_pred_reason[cam] = reason
                if accepted:
                    accepted_this_frame.append(cam)

            selected = self._select_cameras_for_mode(tuple(accepted_this_frame))
            if selected:
                self.prediction_reason = "ACCEPTED"
                self.accepted_target_updates += 1
                if self.phase == "ACTIVE":
                    self.holding_committed_target = False
            else:
                self.prediction_reason = (
                    f"cam1={self.camera_pred_reason['cam1']}, "
                    f"cam2={self.camera_pred_reason['cam2']}"
                )
                if self.phase == "ACTIVE":
                    self.holding_committed_target = True

        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            self._reject_all_cameras(f"PARSE_ERROR: {exc}", fatal_in_active=False)

    def _evaluate_camera_prediction(
        self, camera: str, item: dict, received_mono: float
    ) -> tuple[bool, str]:
        """Validate and store a single camera's ball prediction."""
        if not self._is_camera_calibrated(camera):
            self._clear_camera_uncommitted(camera)
            return False, "UNCALIBRATED_CAMERA"

        if not item.get("target_accepted"):
            upstream_reason = item.get("rejection_reason") or "TARGET_NOT_ACCEPTED"
            self._clear_camera_uncommitted(camera)
            return False, str(upstream_reason)

        arrival = float(item["time_to_target_sec"])
        point = np.asarray(item["target"], dtype=float)
        if not math.isfinite(arrival) or not (self.time_min_sec < arrival <= self.time_max_sec):
            self._clear_camera_uncommitted(camera)
            return False, "ARRIVAL_OUTSIDE_WINDOW"

        if point.shape != (2,) or not np.isfinite(point).all():
            self._clear_camera_uncommitted(camera)
            return False, "INVALID_TARGET_COORDS"

        # Valid prediction for this camera.
        self.camera_target_pixels[camera] = point.copy()
        self.camera_pred_times[camera] = arrival
        self.camera_last_pred_mono[camera] = received_mono
        self.camera_valid_pred_frames[camera] += 1

        if self.phase == "ACTIVE":
            self.camera_target_deadlines[camera] = self._compute_commit_deadline(arrival)

        return True, "ACCEPTED"

    def _clear_camera_uncommitted(self, camera: str) -> None:
        """Reset arming progress for a camera without erasing an ACTIVE committed target."""
        if self.phase == "ACTIVE":
            return
        self.camera_valid_pred_frames[camera] = 0
        self.camera_target_pixels[camera] = None
        self.camera_pred_times[camera] = None

    def _reject_all_cameras(self, reason: str, fatal_in_active: bool) -> None:
        self.prediction_reason = reason
        for cam in CAMERAS:
            self.camera_pred_accepted[cam] = False
            self.camera_pred_reason[cam] = reason
            self._clear_camera_uncommitted(cam)

        if self.phase == "ACTIVE":
            if fatal_in_active:
                self._begin_stop(f"PREDICTION_INVALID: {reason}")
            else:
                self.holding_committed_target = True

    # -------------------------------------------------------------------------
    # Safety Gates
    # -------------------------------------------------------------------------

    def _pre_enable_failure(self, now_ns: int) -> str | None:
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
        if not self._is_jacobian_ready():
            return "CALIBRATION_NOT_READY"
        if not self._is_recent(self.last_joint_time_ns, now_ns, self.motion_joint_age_sec):
            return "JOINT_STATE_STALE"
        return None

    def _driver_motion_failure(self, now_ns: int) -> str | None:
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
        if not self._is_jacobian_ready():
            return "JACOBIAN_INVALID"
        return None

    def _tracking_failure(self, now_ns: int) -> str | None:
        if not self.tracking_valid or self.latest_racket_pixels is None:
            return "TRACKING_LOST"
        if not self._is_recent(self.last_image_time_ns, now_ns, self.motion_image_age_sec):
            return "TRACKING_STALE"
        return None

    def _prediction_arming_failure(self, now_mono: float) -> str | None:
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

    def on_set_pre_enable(self, request: SetBool.Request, response: SetBool.Response):
        if not request.data:
            if self.phase != "IDLE":
                self._begin_stop("PRE_ENABLE_CANCELED")
            response.success = True
            response.message = self.phase
            return response

        failure = self._pre_enable_failure(self._now_ns())
        response.success = failure is None
        if response.success:
            self.phase = "PRE_ENABLE"
            self.reason = "PRE_ENABLE_REQUESTED"
            self.last_command[:] = 0.0
            self.last_command_ns = None
            response.message = "PRE_ENABLE: publishing zero velocity heartbeat"
            self.get_logger().info("Transitioned IDLE -> PRE_ENABLE (publishing zero qdot).")
        else:
            response.message = f"Rejected: {failure}"
            self.get_logger().warning(f"set_pre_enable rejected: {failure}")
        return response

    def on_set_active(self, request: SetBool.Request, response: SetBool.Response):
        if not request.data:
            if self.phase != "IDLE":
                self._begin_stop("MANUAL_DEACTIVATION")
            response.success = True
            response.message = self.phase
            return response

        failure = self._driver_motion_failure(self._now_ns())
        if self.phase != "PRE_ENABLE":
            failure = f"PHASE_{self.phase}"

        response.success = failure is None
        if response.success:
            self.phase = "ARMED"
            self.reason = "WAITING_FOR_VALID_FLIGHT"
            self.armed_since_mono = monotonic()
            self.prediction_stamp_ns = None
            self.prediction_received_mono = None
            self.active_cameras = ()
            self.tracking_hold_since = None
            self.tracking_hold_reason = None
            self.last_command[:] = 0.0
            self.last_command_ns = None
            self._reset_prediction_state()
            response.message = "ARMED: holding zero velocity until confirmed ball flight"
            self.get_logger().info(
                f"Transitioned PRE_ENABLE -> ARMED | mode={self.required_cam_ibvs} | "
                f"calibrated={self._calibrated_cameras()} | timeout={self.armed_timeout_sec:.1f}s | "
                f"pred_enabled={self.prediction_enabled}"
            )
        else:
            response.message = f"Rejected: {failure}"
            self.get_logger().warning(f"set_active rejected: {failure}")
        return response

    def on_save_calibration(self, request, response):
        response.success = False
        response.message = "Hitting controller loads calibration only; save via /ibvs/save_jacobian"
        return response

    # -------------------------------------------------------------------------
    # Motion Commands & Stop Handling
    # -------------------------------------------------------------------------

    def _publish_command(self, command: np.ndarray) -> None:
        cmd = np.asarray(command, dtype=float)
        if cmd.shape != (6,) or not np.isfinite(cmd).all():
            raise ValueError("Invalid qdot command")
        self.cmd_pub.publish(Float64MultiArray(data=cmd.tolist()))

        now_mono = monotonic()
        if self.last_publish_mono is not None:
            gap_ms = (now_mono - self.last_publish_mono) * 1000.0
            self.max_publish_gap_ms = max(self.max_publish_gap_ms, gap_ms)
        self.last_publish_mono = now_mono

    def _hold_zero(self, now_ns: int) -> None:
        self._publish_command(ZERO_VELOCITY)
        self.last_command[:] = 0.0
        self.last_command_ns = now_ns

    def _begin_stop(self, reason: str) -> None:
        if self.phase == "STOPPING":
            return
        self.reason = reason
        self.phase = "STOPPING"
        self.active_cameras = ()
        for cam in CAMERAS:
            self.camera_target_deadlines[cam] = None
        self.holding_committed_target = False
        self.last_command[:] = 0.0
        self.last_command_ns = None
        self.stop_started_mono = monotonic()
        self.disable_accepted = False
        self.disable_error = None
        self.get_logger().warning(f"Hitting IBVS STOPPING: {reason}")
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

    def _on_disable_done(self, future) -> None:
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
            self.get_logger().info(f"Hitting IBVS stopped cleanly -> IDLE ({self.reason}).")
            return

        self._request_driver_disable()
        if self.stop_started_mono is not None and monotonic() - self.stop_started_mono > 2.0:
            self.get_logger().error("UR driver disable unconfirmed; retrying /ur_driver/set_enabled(false).")
            self.stop_started_mono = monotonic()

    def _handle_tracking_loss_grace(self, reason: str, now_ns: int) -> None:
        if self.tracking_hold_since is None:
            self.tracking_hold_since = monotonic()
            self.tracking_hold_reason = reason
        self._hold_zero(now_ns)
        if monotonic() - self.tracking_hold_since >= self.tracking_loss_grace_sec:
            self._begin_stop(f"TRACKING_LOSS_TIMEOUT: {self.tracking_hold_reason}")

    # -------------------------------------------------------------------------
    # Main Control Loop
    # -------------------------------------------------------------------------

    def _tick_pre_enable(self, now_ns: int) -> None:
        if self.driver_mode in DRIVER_POSITIONING_MODES:
            self.phase = "IDLE"
            self.reason = "DRIVER_POSITIONING_OWNS_MOTION"
            return
        self._hold_zero(now_ns)

    def _tick_armed(self, now_ns: int) -> None:
        now_mono = monotonic()
        driver_failure = self._driver_motion_failure(now_ns)
        if driver_failure:
            self._begin_stop(driver_failure)
            return

        if now_mono - self.armed_since_mono > self.armed_timeout_sec:
            self._begin_stop("ARMED_TIMEOUT")
            return

        tracking_failure = self._tracking_failure(now_ns)
        pred_failure = self._prediction_arming_failure(now_mono)
        ready_cams = self._ready_arm_cameras(now_mono)

        if (
            tracking_failure is None
            and pred_failure is None
            and self.consecutive_valid >= self.valid_recovery_frames
            and ready_cams
        ):
            # Commit per-camera target deadlines for every confirmed camera.
            for cam in ready_cams:
                self.camera_target_deadlines[cam] = self._compute_commit_deadline(
                    self.camera_pred_times[cam]
                )
            self.active_cameras = ready_cams
            self.holding_committed_target = False
            self.phase = "ACTIVE"
            self.reason = "VALID_FLIGHT_CONFIRMED"
            self.tracking_hold_since = None
            self.tracking_hold_reason = None

            committed_summary = {
                c: {
                    "target": np.round(self.camera_target_pixels[c], 1).tolist(),
                    "arrival_s": round(self.camera_pred_times[c], 3),
                }
                for c in ready_cams
            }
            self.get_logger().info(
                f"Transitioned ARMED -> ACTIVE | cameras={ready_cams} | {committed_summary}"
            )
            self._hold_zero(now_ns)
            return

        # Periodic status so operator immediately sees why ARMED is still waiting.
        if now_mono - self.last_armed_log_mono > 1.5:
            self.last_armed_log_mono = now_mono
            self.get_logger().info(
                f"ARMED waiting | frames={self.camera_valid_pred_frames}/{self.required_prediction_frames} | "
                f"racket_cams={self.valid_cameras} | calibrated={self._calibrated_cameras()} | "
                f"pred_enabled={self.prediction_enabled} | "
                f"track={tracking_failure or 'OK'} | pred={pred_failure or 'OK'}"
            )
        self._hold_zero(now_ns)

    def _tick_active(self, now_ns: int) -> None:
        now_mono = monotonic()
        driver_failure = self._driver_motion_failure(now_ns)
        if driver_failure:
            self._begin_stop(driver_failure)
            return

        # Determine which cameras still hold a valid committed target.
        committed_cams = self._committed_active_cameras(now_mono)
        if not committed_cams:
            self._begin_stop("TARGET_HOLD_EXPIRED")
            return

        tracking_failure = self._tracking_failure(now_ns)
        if tracking_failure:
            self._handle_tracking_loss_grace(tracking_failure, now_ns)
            return

        # Intersect committed target cameras with live racket tracking cameras.
        # In `either` mode this allows graceful fallback from ('cam1','cam2') -> ('cam2',)
        # without aborting the swing if one camera loses the racket marker.
        usable_cams = self._select_cameras_for_mode(
            tuple(c for c in committed_cams if c in self.valid_cameras)
        )
        if not usable_cams:
            self._handle_tracking_loss_grace("ACTIVE_CAMERA_RACKET_MISSING", now_ns)
            return

        if self.tracking_hold_since is not None:
            self._hold_zero(now_ns)
            if self.consecutive_valid >= self.valid_recovery_frames:
                self.tracking_hold_since = None
                self.tracking_hold_reason = None
            elif now_mono - self.tracking_hold_since >= self.tracking_loss_grace_sec:
                self._begin_stop("TRACKING_RECOVERY_TIMEOUT")
            return

        if self.consecutive_valid < self.valid_recovery_frames:
            self._hold_zero(now_ns)
            return

        if usable_cams != self.active_cameras:
            self.get_logger().info(
                f"ACTIVE camera set updated: {self.active_cameras} -> {usable_cams}"
            )
            self.active_cameras = usable_cams

        selected_rows = rows(usable_cams)
        measured = self.latest_racket_pixels[selected_rows]
        target = np.concatenate([self.camera_target_pixels[c] for c in usable_cams])

        command, error_px, reached = self.controller.compute(
            measured, target, self.estimator.J[selected_rows, :]
        )
        self.last_error_px = float(error_px) if error_px is not None else None
        command = np.asarray(command, dtype=float)
        if command.shape != (6,) or not np.isfinite(command).all():
            raise ValueError("Invalid IBVS command output")

        if reached:
            self.get_logger().info(
                f"Target reached on {usable_cams} (error={self.last_error_px:.2f} px)."
            )
            self._begin_stop("TARGET_REACHED")
            return

        command = np.clip(command, -self.velocity_limit, self.velocity_limit)
        if self.last_command_ns is not None:
            dt = min(max((now_ns - self.last_command_ns) / NS_PER_SEC, 0.0), 0.1)
            max_delta = self.acceleration_limit * dt
            command = np.clip(
                command, self.last_command - max_delta, self.last_command + max_delta
            )

        self.last_command = command.copy()
        self.last_command_ns = now_ns
        self._publish_command(command)

    def control_tick(self) -> None:
        started = perf_counter()
        now_ns = self._now_ns()
        self.last_error_px = None
        try:
            if self.phase == "PRE_ENABLE":
                self._tick_pre_enable(now_ns)
            elif self.phase == "ARMED":
                self._tick_armed(now_ns)
            elif self.phase == "ACTIVE":
                self._tick_active(now_ns)

            if self.phase == "STOPPING":
                self._tick_stopping(now_ns)
        except Exception as exc:
            self.get_logger().error(f"Control tick error: {exc}")
            if self.phase in ("PRE_ENABLE", "ARMED", "ACTIVE"):
                self._begin_stop(f"CONTROL_ERROR: {exc}")
                self._tick_stopping(now_ns)
        finally:
            self.last_control_processing_ms = (perf_counter() - started) * 1000.0

    # -------------------------------------------------------------------------
    # Diagnostics Publisher
    # -------------------------------------------------------------------------

    def publish_status(self) -> None:
        now_ns = self._now_ns()
        now_mono = monotonic()
        hold_age_ms = (
            (now_mono - self.tracking_hold_since) * 1000.0
            if self.tracking_hold_since is not None
            else None
        )
        active_deadlines = [
            d for d in self.camera_target_deadlines.values() if d is not None
        ]
        commit_remaining_ms = (
            max(0.0, (max(active_deadlines) - now_mono) * 1000.0)
            if active_deadlines
            else None
        )
        target_cameras = tuple(
            c for c in CAMERAS if self.camera_target_pixels[c] is not None
        )
        prediction_accepted = bool(
            self._select_cameras_for_mode(
                tuple(c for c in CAMERAS if self.camera_pred_accepted[c])
            )
        )

        report = {
            "phase": self.phase,
            "reason": self.reason,
            "driver_mode": self.driver_mode,
            "driver_enabled": self.driver_enabled,
            "driver_fresh": self._is_driver_fresh(now_ns),
            "pre_enable_failure": self._pre_enable_failure(now_ns) if self.phase == "IDLE" else None,
            "loaded_calibration": self.loaded_calibration,
            "calibrated_cameras": self._calibrated_cameras(),
            "jacobian_ready": self._is_jacobian_ready(),
            "camera_samples": self.estimator.camera_samples,
            "camera_ranks": self.estimator.camera_ranks,
            "required_cam_ibvs": self.required_cam_ibvs,
            "valid_cameras": self.valid_cameras,
            "target_cameras": target_cameras,
            "active_cameras": self.active_cameras,
            "tracking_valid": self.tracking_valid,
            "tracking_error": self.last_tracking_error,
            "tracking_hold_active": self.tracking_hold_since is not None,
            "tracking_hold_reason": self.tracking_hold_reason,
            "tracking_hold_age_ms": hold_age_ms,
            "tracking_loss_grace_ms": self.tracking_loss_grace_sec * 1000.0,
            "consecutive_valid": self.consecutive_valid,
            "image_age_ms": (
                (now_ns - self.last_image_time_ns) / 1e6
                if self.last_image_time_ns is not None
                else None
            ),
            "prediction_enabled": self.prediction_enabled,
            "prediction_accepted": prediction_accepted,
            "prediction_reason": self.prediction_reason,
            "camera_prediction_reasons": self.camera_pred_reason,
            "camera_valid_prediction_frames": self.camera_valid_pred_frames,
            "prediction_gate_failure": self._prediction_arming_failure(now_mono),
            "prediction_age_ms": (
                (now_mono - self.prediction_received_mono) * 1000.0
                if self.prediction_received_mono is not None
                else None
            ),
            "valid_prediction_frames": max(self.camera_valid_pred_frames.values()),
            "required_prediction_frames": self.required_prediction_frames,
            "prediction_time_to_target_sec": {
                c: t for c, t in self.camera_pred_times.items() if t is not None
            },
            "holding_committed_target": self.holding_committed_target,
            "target_commit_remaining_ms": commit_remaining_ms,
            "error_px": self.last_error_px,
            "racket_pixels": self.latest_racket_pixels,
            "target_pixels": self._assembled_target_vector(),
            "disable_accepted": self.disable_accepted,
            "disable_error": self.disable_error,
            "control_processing_ms": self.last_control_processing_ms,
            "detection_failures": self.detection_failures,
            "tracking_parse_failures": self.tracking_parse_failures,
            "max_publish_gap_ms": self.max_publish_gap_ms,
        }
        try:
            self.status_pub.publish(String(data=json.dumps(json_safe(report), allow_nan=False)))
        except (TypeError, ValueError, OverflowError) as exc:
            self.get_logger().error(f"Diagnostic serialization error: {exc}")


# Preserve original class name alias in case any module imports IBVSControlNode.
IBVSControlNode = IBVSHitControlNode


def main():
    rclpy.init()
    node = None
    try:
        node = IBVSHitControlNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node.phase != "IDLE":
                node._begin_stop("SHUTDOWN")
                node._publish_command(ZERO_VELOCITY)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()