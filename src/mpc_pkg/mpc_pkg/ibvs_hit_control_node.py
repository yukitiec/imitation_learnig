"""Camera-selectable, prediction-gated hitting IBVS controller.

State machine:
  IDLE       - Publishes no commands. Waits for /ibvs_hit/set_pre_enable(true).
  PRE_ENABLE - Publishes zero joint velocity so the UR driver can be enabled.
  ARMED      - Publishes zero velocity while waiting for consecutive valid ball
               predictions from /ibvs/adaptive_prediction.
  ACTIVE     - Tracks the confirmed intercept point with IBVS velocity control.
               Fresh valid predictions refine the intercept target; brief loss
               of ball prediction (e.g. near impact or occlusion) holds the last
               confirmed intercept target until TARGET_REACHED or the flight
               commit deadline expires.
  STOPPING   - Publishes zero velocity and asynchronously disables UR driver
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

        self.required_cam_ibvs = str(self.cfg.get("required_cam_ibvs", "both"))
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

        # Timing & safety gates
        self.control_hz = float(self.cfg["control_hz"])
        max_data_age = float(self.cfg["max_data_age_sec"])
        self.motion_image_age_sec = min(max_data_age, 0.25)
        self.motion_joint_age_sec = min(max_data_age, 0.25)

        raw_grace = (
            float(self.cfg.get("tracking_loss_grace_sec", 0.05))
            if grace_override < 0.0
            else grace_override
        )
        self.valid_recovery_frames = max(2, int(self.cfg.get("valid_recovery_frames", 2)))

        self.prediction_max_age_sec = min(
            float(adaptive_cfg.get("max_tracking_age_sec", 0.15)), 0.25
        )
        self.prediction_tracking_lag_sec = min(self.prediction_max_age_sec, 0.15)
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

        # State machine & telemetry
        self.phase = "IDLE"
        self.reason = "STARTUP"
        self.loaded_calibration = False

        # Driver state
        self.driver_enabled = False
        self.driver_mode = None
        self.last_driver_time_ns = None
        self.last_mode_time_ns = None
        self.last_joint_time_ns = None

        # Tracking state (racket)
        self.last_image_time_ns = None
        self.last_tracking_stamp_ns = None
        self.latest_racket_pixels = None
        self.valid_cameras = ()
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

        # Prediction & target commitment state
        self.target_pixels = None
        self.manual_target_pixels = None
        self.target_cameras = ()
        self.active_cameras = ()
        self.prediction_stamp_ns = None
        self.prediction_received_mono = None
        self.prediction_accepted = False
        self.prediction_reason = "NO_PREDICTION"
        self.prediction_times = {}
        self.prediction_target_pixels = None
        self.prediction_enabled = False
        self.valid_prediction_frames = 0
        self.accepted_target_updates = 0
        self.target_commit_deadline_mono = None
        self.holding_committed_target = False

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
            String, config["runtime"]["tracking_topic"], self.on_tracking, qos_profile_sensor_data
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

        self.get_logger().info(
            f"Hitting IBVS ready in IDLE | required_cam={self.required_cam_ibvs} | "
            f"calibration_ready={self._is_jacobian_ready()} | "
            f"required_pred_frames={self.required_prediction_frames} | "
            f"hold_margin={self.target_hold_margin_sec:.2f}s"
        )

    # -------------------------------------------------------------------------
    # Configuration & Calibration
    # -------------------------------------------------------------------------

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
                f"cameras={sorted(self.estimator.loaded_cameras)}"
            )
        except Exception as exc:
            self.get_logger().error(f"Failed to load calibration {self.calibration_path}: {exc}")

    # -------------------------------------------------------------------------
    # Time, Camera & Readiness Helpers
    # -------------------------------------------------------------------------

    def _now_ns(self) -> int:
        return self.get_clock().now().nanoseconds

    @staticmethod
    def _is_recent(stamp_ns: int | None, now_ns: int, max_age_sec: float) -> bool:
        return stamp_ns is not None and 0 <= (now_ns - stamp_ns) < max_age_sec * NS_PER_SEC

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

    def _is_jacobian_ready(self) -> bool:
        if self.required_cam_ibvs == "both":
            return all(self._is_camera_calibrated(c) for c in CAMERAS)
        if self.required_cam_ibvs == "either":
            return any(self._is_camera_calibrated(c) for c in CAMERAS)
        return self._is_camera_calibrated(self.required_cam_ibvs)

    def _select_cameras_for_mode(self, available: tuple[str, ...]) -> tuple[str, ...]:
        if self.required_cam_ibvs == "both":
            return CAMERAS if len(available) == 2 else ()
        if self.required_cam_ibvs == "either":
            return available
        return (self.required_cam_ibvs,) if self.required_cam_ibvs in available else ()

    def _control_cameras(self) -> tuple[str, ...]:
        common = tuple(
            cam
            for cam in CAMERAS
            if cam in self.valid_cameras
            and cam in self.target_cameras
            and self._is_camera_calibrated(cam)
        )
        return self._select_cameras_for_mode(common)

    def _is_stamp_aligned_with_tracking(self, pred_stamp_ns: int) -> bool:
        if self.last_tracking_stamp_ns is None:
            return False
        # Allow minor DDS delivery reordering in either direction within lag tolerance.
        lag_sec = abs(self.last_tracking_stamp_ns - pred_stamp_ns) / NS_PER_SEC
        return lag_sec <= self.prediction_tracking_lag_sec

    def _compute_commit_deadline(self, arrival_times: dict[str, float]) -> float:
        predicted_arrival = max(arrival_times.values())
        hold_duration = min(
            max(predicted_arrival + self.target_hold_margin_sec, self.prediction_max_age_sec),
            self.time_max_sec + self.target_hold_margin_sec,
        )
        return monotonic() + hold_duration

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
                self._handle_prediction_rejection("PREDICTION_DISABLED", fatal_in_active=True)
                return

            if not self._is_recent(stamp_ns, self._now_ns(), self.prediction_max_age_sec):
                self._handle_prediction_rejection("PREDICTION_STALE", fatal_in_active=False)
                return

            if not self._is_stamp_aligned_with_tracking(stamp_ns):
                self._handle_prediction_rejection(
                    "PREDICTION_TRACKING_MISMATCH", fatal_in_active=False
                )
                return

            if self.phase in ("ARMED", "ACTIVE") and (
                self.armed_since_mono is None or received_mono <= self.armed_since_mono
            ):
                self._handle_prediction_rejection("PREDICTION_BEFORE_ARMING", fatal_in_active=False)
                return

            # Validate calibrated cameras independently of transient racket flicker.
            accepted_calibrated = tuple(
                cam
                for cam in CAMERAS
                if self._is_camera_calibrated(cam)
                and data.get("cameras", {}).get(cam, {}).get("target_accepted")
            )
            selected = self._select_cameras_for_mode(accepted_calibrated)
            if not selected:
                self._handle_prediction_rejection(
                    "NO_CALIBRATED_PREDICTION_CAMERA", fatal_in_active=False
                )
                return

            target = np.full(4, np.nan, dtype=float)
            arrival_times = {}
            for camera in selected:
                item = data["cameras"][camera]
                arrival = float(item["time_to_target_sec"])
                point = np.asarray(item["target"], dtype=float)
                if not math.isfinite(arrival) or not (self.time_min_sec < arrival <= self.time_max_sec):
                    self._handle_prediction_rejection(
                        f"{camera}_ARRIVAL_OUTSIDE_WINDOW", fatal_in_active=False
                    )
                    return
                if point.shape != (2,) or not np.isfinite(point).all():
                    self._handle_prediction_rejection(
                        f"{camera}_INVALID_TARGET", fatal_in_active=False
                    )
                    return
                target[rows((camera,))] = point
                arrival_times[camera] = arrival

            # Accept prediction
            self.prediction_accepted = True
            self.prediction_reason = "ACCEPTED"
            self.prediction_target_pixels = target.copy()
            self.prediction_times = arrival_times
            self.accepted_target_updates += 1

            if self.phase == "ACTIVE":
                # Only update the live target if all active cameras are present in this prediction.
                if all(cam in selected for cam in self.active_cameras):
                    self.target_pixels = target
                    self.target_commit_deadline_mono = self._compute_commit_deadline(arrival_times)
                    self.holding_committed_target = False
            else:
                self.target_pixels = target
                self.target_cameras = tuple(selected)
                if self.phase == "ARMED":
                    self.valid_prediction_frames += 1

        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            self._handle_prediction_rejection(f"PARSE_ERROR: {exc}", fatal_in_active=False)

    def _handle_prediction_rejection(self, reason: str, fatal_in_active: bool) -> None:
        self.prediction_accepted = False
        self.prediction_reason = reason

        if self.phase == "ACTIVE":
            if fatal_in_active:
                self._begin_stop(f"PREDICTION_INVALID: {reason}")
            else:
                # Keep moving toward the already-confirmed intercept target until deadline.
                self.holding_committed_target = True
            return

        # Outside ACTIVE, clear unconfirmed target state.
        self.valid_prediction_frames = 0
        self.target_cameras = ()

    # -------------------------------------------------------------------------
    # Safety Gates
    # -------------------------------------------------------------------------

    def _prediction_arming_failure(self) -> str | None:
        if self.prediction_received_mono is None:
            return "PREDICTION_MISSING"
        if monotonic() - self.prediction_received_mono > self.prediction_max_age_sec:
            return "PREDICTION_EXPIRED"
        if not self.prediction_accepted or self.prediction_target_pixels is None:
            return f"PREDICTION_REJECTED: {self.prediction_reason}"
        if self.prediction_stamp_ns is None or not self._is_stamp_aligned_with_tracking(
            self.prediction_stamp_ns
        ):
            return "PREDICTION_NOT_CURRENT"
        return None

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

    def _arm_to_active_failure(self, now_ns: int) -> str | None:
        return (
            self._driver_motion_failure(now_ns)
            or self._tracking_failure(now_ns)
            or (
                "TRACKING_RECOVERY_PENDING"
                if self.consecutive_valid < self.valid_recovery_frames
                else None
            )
            or self._prediction_arming_failure()
            or ("NO_COMMON_CONTROL_CAMERA" if not self._control_cameras() else None)
        )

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
            self.valid_prediction_frames = 0
            self.prediction_accepted = False
            self.prediction_target_pixels = None
            self.prediction_stamp_ns = None
            self.prediction_received_mono = None
            self.target_pixels = None
            self.target_cameras = ()
            self.active_cameras = ()
            self.target_commit_deadline_mono = None
            self.holding_committed_target = False
            self.tracking_hold_since = None
            self.tracking_hold_reason = None
            self.last_command[:] = 0.0
            self.last_command_ns = None
            response.message = "ARMED: holding zero velocity until confirmed ball flight"
            self.get_logger().info(
                f"Transitioned PRE_ENABLE -> ARMED (timeout={self.armed_timeout_sec:.1f}s, "
                f"pred_enabled={self.prediction_enabled})."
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
        self.target_commit_deadline_mono = None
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
        driver_failure = self._driver_motion_failure(now_ns)
        if driver_failure:
            self._begin_stop(driver_failure)
            return

        if monotonic() - self.armed_since_mono > self.armed_timeout_sec:
            self._begin_stop("ARMED_TIMEOUT")
            return

        gate_failure = self._arm_to_active_failure(now_ns)
        if gate_failure is None and self.valid_prediction_frames >= self.required_prediction_frames:
            self.active_cameras = self._control_cameras()
            self.target_commit_deadline_mono = self._compute_commit_deadline(self.prediction_times)
            self.holding_committed_target = False
            self.phase = "ACTIVE"
            self.reason = "VALID_FLIGHT_CONFIRMED"
            self.tracking_hold_since = None
            self.tracking_hold_reason = None
            self.get_logger().info(
                f"Transitioned ARMED -> ACTIVE | cameras={self.active_cameras} | "
                f"arrival={self.prediction_times} | target={np.round(self.target_pixels, 1).tolist()}"
            )
            self._hold_zero(now_ns)
            return

        # Periodic diagnostic so operator knows why ARMED is waiting.
        now_mono = monotonic()
        if now_mono - self.last_armed_log_mono > 2.0:
            self.last_armed_log_mono = now_mono
            self.get_logger().info(
                f"ARMED waiting: valid_pred={self.valid_prediction_frames}/{self.required_prediction_frames} | "
                f"gate={gate_failure} | pred_enabled={self.prediction_enabled} | "
                f"racket_cams={self.valid_cameras}"
            )
        self._hold_zero(now_ns)

    def _tick_active(self, now_ns: int) -> None:
        driver_failure = self._driver_motion_failure(now_ns)
        if driver_failure:
            self._begin_stop(driver_failure)
            return

        # Check flight commit deadline (applies whether refining or holding target).
        if (
            self.target_commit_deadline_mono is None
            or monotonic() > self.target_commit_deadline_mono
            or self.target_pixels is None
        ):
            self._begin_stop("TARGET_HOLD_EXPIRED")
            return

        tracking_failure = self._tracking_failure(now_ns)
        if tracking_failure:
            self._handle_tracking_loss_grace(tracking_failure, now_ns)
            return

        if not all(cam in self.valid_cameras for cam in self.active_cameras):
            self._handle_tracking_loss_grace("ACTIVE_CAMERA_RACKET_MISSING", now_ns)
            return

        if self.tracking_hold_since is not None:
            self._hold_zero(now_ns)
            if self.consecutive_valid >= self.valid_recovery_frames:
                self.tracking_hold_since = None
                self.tracking_hold_reason = None
            elif monotonic() - self.tracking_hold_since >= self.tracking_loss_grace_sec:
                self._begin_stop("TRACKING_RECOVERY_TIMEOUT")
            return

        if self.consecutive_valid < self.valid_recovery_frames:
            self._hold_zero(now_ns)
            return

        selected_rows = rows(self.active_cameras)
        command, error_px, reached = self.controller.compute(
            self.latest_racket_pixels[selected_rows],
            self.target_pixels[selected_rows],
            self.estimator.J[selected_rows, :],
        )
        self.last_error_px = float(error_px) if error_px is not None else None
        command = np.asarray(command, dtype=float)
        if command.shape != (6,) or not np.isfinite(command).all():
            raise ValueError("Invalid IBVS command output")

        if reached:
            self.get_logger().info(f"Target reached (error={self.last_error_px:.2f} px).")
            self._begin_stop("TARGET_REACHED")
            return

        command = np.clip(command, -self.velocity_limit, self.velocity_limit)
        if self.last_command_ns is not None:
            dt = min(max((now_ns - self.last_command_ns) / NS_PER_SEC, 0.0), 0.1)
            max_delta = self.acceleration_limit * dt
            command = np.clip(command, self.last_command - max_delta, self.last_command + max_delta)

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
        commit_remaining_ms = (
            max(0.0, (self.target_commit_deadline_mono - now_mono) * 1000.0)
            if self.target_commit_deadline_mono is not None
            else None
        )

        report = {
            "phase": self.phase,
            "reason": self.reason,
            "driver_mode": self.driver_mode,
            "driver_enabled": self.driver_enabled,
            "driver_fresh": self._is_driver_fresh(now_ns),
            "pre_enable_failure": self._pre_enable_failure(now_ns) if self.phase == "IDLE" else None,
            "loaded_calibration": self.loaded_calibration,
            "jacobian_ready": self._is_jacobian_ready(),
            "camera_samples": self.estimator.camera_samples,
            "camera_ranks": self.estimator.camera_ranks,
            "required_cam_ibvs": self.required_cam_ibvs,
            "valid_cameras": self.valid_cameras,
            "target_cameras": self.target_cameras,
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
            "prediction_accepted": self.prediction_accepted,
            "prediction_reason": self.prediction_reason,
            "prediction_gate_failure": self._prediction_arming_failure(),
            "prediction_age_ms": (
                (now_mono - self.prediction_received_mono) * 1000.0
                if self.prediction_received_mono is not None
                else None
            ),
            "valid_prediction_frames": self.valid_prediction_frames,
            "required_prediction_frames": self.required_prediction_frames,
            "prediction_time_to_target_sec": self.prediction_times,
            "holding_committed_target": self.holding_committed_target,
            "target_commit_remaining_ms": commit_remaining_ms,
            "error_px": self.last_error_px,
            "racket_pixels": self.latest_racket_pixels,
            "target_pixels": self.target_pixels,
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


# Preserve original class name alias in case anything imports IBVSControlNode.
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