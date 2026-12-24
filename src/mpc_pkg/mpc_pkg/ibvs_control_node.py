"""Dual-camera IBVS with explicit UR-driver stop handoff.

IDLE sends no commands. PRE_ENABLE sends zero velocity until explicitly
activated. ACTIVE sends bounded IBVS commands. STOPPING sends zero velocity
and asynchronously requests driver disable, then waits for DISABLED.
Never bypass the UR driver's own command watchdog or safety stop.
"""
import json
import math
from collections import deque
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any, Optional

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

from mpc_pkg.ibvs.ibvs_controller import IBVSController
from mpc_pkg.ibvs.online_jacobian_estimator import OnlineJacobianEstimator


class Phase:
    IDLE = 'IDLE'
    PRE_ENABLE = 'PRE_ENABLE'
    ACTIVE = 'ACTIVE'
    STOPPING = 'STOPPING'


NS_PER_SEC = 1e9
NS_PER_MS = 1e6
NUM_JOINTS = 6
NUM_FEATURES = 4
CAMERAS = ('cam1', 'cam2')
AXES = ('x', 'y')
WARMUP_MODES = ('WARMUP', 'WARMUP_STOPPING')

MAX_MOTION_AGE_SEC = 0.20
DEFAULT_TRACKING_LOSS_GRACE_SEC = 0.15
VALID_RECOVERY_FRAMES = 2
DRIVER_HEARTBEAT_AGE_SEC = 1.0
DISABLE_RETRY_INTERVAL_SEC = 0.5
STOP_CONFIRM_WARN_SEC = 2.0
MAX_DT_SEC = 0.1
DIAGNOSTIC_PERIOD_SEC = 0.2
JOINT_HISTORY_LEN = 3000


class IBVSControlNode(Node):
    def __init__(self) -> None:
        super().__init__('ibvs_control_node')
        cfg = self._load_config()
        self._init_state()
        self._init_ros_interfaces(cfg['runtime']['tracking_topic'])
        self._load_initial_calibration()
        self.get_logger().warn('IBVS IDLE; no velocity commands until PRE_ENABLE')

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _create_estimator(self) -> OnlineJacobianEstimator:
        return OnlineJacobianEstimator(
            self.cfg['forgetting'],
            self.cfg['covariance'],
            self.cfg['min_joint_motion_rad'],
        )

    def _load_config(self) -> dict[str, Any]:
        path = Path(
            self.declare_parameter(
                'config_path',
                '/workspace/src/mpc_pkg/config/ibvs.yaml',
            ).value
        )
        self.overwrite_calibration = bool(
            self.declare_parameter('overwrite_calibration', False).value
        )
        grace_override = float(
            self.declare_parameter('tracking_loss_grace_sec', -1.0).value
        )

        cfg = yaml.safe_load(path.read_text())
        if not isinstance(cfg, dict):
            raise ValueError('IBVS configuration must be a YAML mapping')

        self.cfg = cfg['ibvs_control']
        self.warmup_cfg = cfg.get('warmup', {})
        safety = cfg.get('safety_filter', {})

        self.calibration_path = Path(
            self.warmup_cfg.get(
                'jacobian_file',
                '/workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml',
            )
        )
        self.est = self._create_estimator()
        self.controller = IBVSController(
            self.cfg['gain'],
            self.cfg['damping'],
            self.cfg['max_joint_velocity_rad_s'],
            self.cfg['tolerance_px'],
        )
        self.velocity_limit = self._limit(
            safety.get('maximum_joint_velocity', [0.1] * NUM_JOINTS),
            'velocity',
        )
        self.acceleration_limit = self._limit(
            safety.get('maximum_joint_acceleration', [0.5] * NUM_JOINTS),
            'acceleration',
        )

        self.hz = float(self.cfg['control_hz'])
        self.data_age = float(self.cfg['max_data_age_sec'])
        # A long calibration data-age setting must never permit stale motion.
        self.motion_image_age = min(self.data_age, MAX_MOTION_AGE_SEC)
        self.motion_joint_age = min(self.data_age, MAX_MOTION_AGE_SEC)
        self.max_gap = float(self.cfg['max_pair_gap_sec'])
        self.joint_filter_hz = float(self.cfg['joint_velocity_lowpass_hz'])

        timing_params = (self.hz, self.data_age, self.max_gap, self.joint_filter_hz)
        if any(not math.isfinite(x) or x <= 0 for x in timing_params):
            raise ValueError('Invalid positive control frequency or timing parameter')

        default_grace = float(
            self.cfg.get('tracking_loss_grace_sec', DEFAULT_TRACKING_LOSS_GRACE_SEC)
        )
        requested_grace = default_grace if grace_override < 0.0 else grace_override
        if not math.isfinite(requested_grace) or requested_grace < 0.0:
            raise ValueError('tracking_loss_grace_sec must be finite and non-negative')
        if requested_grace > self.motion_image_age:
            self.get_logger().warn(
                f'Clamping tracking_loss_grace_sec from {requested_grace:.3f}s '
                f'to motion_image_age {self.motion_image_age:.3f}s'
            )
        self.tracking_loss_grace = min(requested_grace, self.motion_image_age)

        self.valid_recovery_frames = int(
            self.cfg.get('valid_recovery_frames', VALID_RECOVERY_FRAMES)
        )
        if self.valid_recovery_frames < 1:
            raise ValueError('valid_recovery_frames must be at least 1')

        return cfg

    def _init_state(self) -> None:
        # Phase & lifecycle
        self.phase = Phase.IDLE
        self.reason = 'STARTUP'
        self.loaded_calibration = False

        # Joint & tracking buffers
        self.joints: deque[tuple[int, np.ndarray]] = deque(maxlen=JOINT_HISTORY_LEN)
        self.previous: Optional[tuple[int, np.ndarray, np.ndarray]] = None
        self.latest: Optional[np.ndarray] = None
        self.target: Optional[np.ndarray] = None
        self.tracking_valid = False
        self.tracking_invalid_since: Optional[float] = None
        self.consecutive_valid = 0
        self.cam1_found = False
        self.cam2_found = False
        self.detection_failures = 0
        self.interpolation_failures = 0
        self.tracking_parse_failures = 0
        self.last_tracking_error: Optional[str] = None

        # UR driver status
        self.driver_enabled = False
        self.driver_mode: Optional[str] = None
        self.last_driver_time: Optional[int] = None
        self.last_mode_time: Optional[int] = None
        self.last_joint_time: Optional[int] = None
        self.last_image_time: Optional[int] = None

        # Control & diagnostics
        self.velocity = np.zeros(NUM_JOINTS)
        self.last_command = np.zeros(NUM_JOINTS)
        self.last_command_ns: Optional[int] = None
        self.last_error_px: Optional[float] = None
        self.last_residual_px: Optional[float] = None
        self.last_processing_ms: Optional[float] = None
        self.last_control_processing_ms: Optional[float] = None
        self.last_publish_mono: Optional[float] = None
        self.max_publish_gap_ms = 0.0

        # Stop handoff state
        self.stop_started: Optional[float] = None
        self.disable_future = None
        self.disable_last_request = -1e9
        self.disable_accepted = False
        self.disable_error: Optional[str] = None

    def _init_ros_interfaces(self, tracking_topic: str) -> None:
        self.pub = self.create_publisher(Float64MultiArray, '/robot_qdot_cmd', 10)
        self.status_pub = self.create_publisher(String, '/ibvs/control_status', 10)

        self.joint_sub = self.create_subscription(
            JointState, '/q_robot', self.on_joint, qos_profile_sensor_data
        )
        self.track_sub = self.create_subscription(
            String, tracking_topic, self.on_tracking, qos_profile_sensor_data
        )
        self.target_sub = self.create_subscription(
            String, '/ibvs/manual_target', self.on_target, 10
        )
        self.driver_sub = self.create_subscription(
            Bool, '/ur_driver/enabled', self.on_driver, 10
        )
        self.mode_sub = self.create_subscription(
            String, '/ur_driver/motion_mode', self.on_mode, 10
        )

        self.disable_client = self.create_client(SetBool, '/ur_driver/set_enabled')
        self.active_srv = self.create_service(SetBool, '/ibvs/set_active', self.set_active)
        self.pre_srv = self.create_service(
            SetBool, '/ibvs/set_pre_enable', self.set_pre_enable
        )
        self.save_srv = self.create_service(
            Trigger, '/ibvs/save_jacobian', self.save_calibration
        )
        self.reset_srv = self.create_service(
            Trigger, '/ibvs/reset_calibration', self.reset_calibration
        )

        self.timer = self.create_timer(1.0 / self.hz, self.tick)
        self.diagnostic_timer = self.create_timer(DIAGNOSTIC_PERIOD_SEC, self.publish_status)

    def _load_initial_calibration(self) -> None:
        if self.overwrite_calibration:
            self.get_logger().info(
                f'Overwrite calibration enabled; skipping load of {self.calibration_path} '
                'for fresh online estimation'
            )
            return
        if not self.calibration_path.is_file():
            return
        try:
            self.est.load_yaml(self.calibration_path)
            if not self._valid_jacobian():
                raise ValueError('Invalid loaded Jacobian shape or values')
            self.loaded_calibration = True
            self.get_logger().info(f'Loaded Jacobian: {self.calibration_path}')
        except Exception as exc:
            self.get_logger().error(f'Calibration rejected: {exc}')

    # ------------------------------------------------------------------
    # Validation & timing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _limit(value: Any, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=float)
        if arr.shape != (NUM_JOINTS,) or not np.isfinite(arr).all() or np.any(arr <= 0):
            raise ValueError(f'{name} limits require six positive finite values')
        return arr

    def _clock_ns(self) -> int:
        return self.get_clock().now().nanoseconds

    def _recent(self, stamp: Optional[int], now: int, max_age: float) -> bool:
        return stamp is not None and 0 <= now - stamp < max_age * NS_PER_SEC

    def _fresh(self, now: int) -> bool:
        return (
            self._recent(self.last_joint_time, now, self.data_age)
            and self._recent(self.last_image_time, now, self.data_age)
        )

    def _driver_fresh(self, now: int) -> bool:
        return self._recent(self.last_driver_time, now, DRIVER_HEARTBEAT_AGE_SEC)

    def _mode_fresh(self, now: int) -> bool:
        return self._recent(self.last_mode_time, now, DRIVER_HEARTBEAT_AGE_SEC)

    def _driver_confirmed_disabled(self, now: int) -> bool:
        return (
            self.driver_mode == 'DISABLED'
            and not self.driver_enabled
            and self._mode_fresh(now)
            and self._driver_fresh(now)
        )

    def _valid_jacobian(self) -> bool:
        j = np.asarray(self.est.J, dtype=float)
        return j.shape == (NUM_FEATURES, NUM_JOINTS) and bool(np.isfinite(j).all())

    def _jacobian_ready(self) -> bool:
        return self._valid_jacobian() and (
            self.loaded_calibration
            or (
                int(self.est.samples) >= int(self.cfg['min_samples'])
                and int(self.est.rank) >= int(self.cfg['min_excitation_rank'])
            )
        )

    def _tracking_loss_duration(self) -> Optional[float]:
        if self.tracking_invalid_since is None:
            return None
        return monotonic() - self.tracking_invalid_since

    # ------------------------------------------------------------------
    # Topic callbacks
    # ------------------------------------------------------------------

    def on_driver(self, msg: Bool) -> None:
        self.driver_enabled = bool(msg.data)
        self.last_driver_time = self._clock_ns()
        if not self.driver_enabled and self.phase == Phase.ACTIVE:
            self._begin_stop('DRIVER_DISABLED')

    def on_mode(self, msg: String) -> None:
        self.driver_mode = msg.data
        self.last_mode_time = self._clock_ns()
        if msg.data in WARMUP_MODES and self.phase in (Phase.PRE_ENABLE, Phase.ACTIVE):
            self._begin_stop('DRIVER_WARMUP')

    def on_joint(self, msg: JointState) -> None:
        if len(msg.position) != NUM_JOINTS:
            return
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        q = np.asarray(msg.position, dtype=float)
        if stamp <= 0 or not np.isfinite(q).all() or (self.joints and stamp <= self.joints[-1][0]):
            return
        if self.joints:
            prev_stamp, prev_q = self.joints[-1]
            dt = (stamp - prev_stamp) * 1e-9
            if 0 < dt < MAX_DT_SEC:
                alpha = 1.0 - math.exp(-2.0 * math.pi * self.joint_filter_hz * dt)
                self.velocity += alpha * ((q - prev_q) / dt - self.velocity)
        self.joints.append((stamp, q))
        self.last_joint_time = self._clock_ns()

    def joint_at(self, stamp: int) -> Optional[np.ndarray]:
        for i in range(len(self.joints) - 1, 0, -1):
            t1, q1 = self.joints[i]
            t0, q0 = self.joints[i - 1]
            if t0 <= stamp <= t1 and t1 > t0:
                return q0 + (q1 - q0) * ((stamp - t0) / (t1 - t0))
        return None

    def _invalidate_tracking(self, reason: str) -> None:
        # Keep last valid features for diagnostics, but NEVER command from them.
        self.tracking_valid = False
        self.consecutive_valid = 0
        self.previous = None
        self.last_tracking_error = reason
        if self.tracking_invalid_since is None:
            self.tracking_invalid_since = monotonic()

    def _update_jacobian_online(self, stamp: int, s: np.ndarray) -> None:
        q = self.joint_at(stamp)
        if q is None:
            self.interpolation_failures += 1
            self.previous = None
            return
        if self.previous is not None:
            old_t, old_q, old_s = self.previous
            dt = (stamp - old_t) * 1e-9
            if 0 < dt <= self.max_gap:
                dq = q - old_q
                ds = s - old_s
                self.last_residual_px = float(np.linalg.norm(ds - self.est.J @ dq))
                # Freeze a validated loaded Jacobian during target reaching.
                if not self.loaded_calibration and self.phase == Phase.IDLE:
                    self.est.update(dq, ds)
        self.previous = (stamp, q, s)

    def on_tracking(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            self.cam1_found = bool(data['cam1']['racket']['found'])
            self.cam2_found = bool(data['cam2']['racket']['found'])
            if not (self.cam1_found and self.cam2_found):
                self.detection_failures += 1
                self._invalidate_tracking('RACKET_NOT_FOUND')
                return

            s = np.asarray(
                [data[c]['racket'][axis] for c in CAMERAS for axis in AXES],
                dtype=float,
            )
            stamp = int(data['stamp_ns'])
            if stamp <= 0 or s.shape != (NUM_FEATURES,) or not np.isfinite(s).all():
                raise ValueError('Invalid stereo coordinates or timestamp')

            # Feature validity must NOT depend on joint interpolation.
            self.latest = s
            self.last_image_time = self._clock_ns()
            self.tracking_valid = True
            self.tracking_invalid_since = None
            self.consecutive_valid += 1
            self.last_tracking_error = None
            self.last_processing_ms = max(
                float(data[c].get('processing_ms', 0)) for c in CAMERAS
            )

            self._update_jacobian_online(stamp, s)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self.tracking_parse_failures += 1
            self._invalidate_tracking(f'INVALID_TRACKING: {exc}')

    def on_target(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            target = np.asarray(
                [data[c][axis] for c in CAMERAS for axis in AXES],
                dtype=float,
            )
            if not np.isfinite(target).all():
                raise ValueError('Nonfinite target')
            if self.phase in (Phase.PRE_ENABLE, Phase.ACTIVE):
                self._begin_stop('TARGET_CHANGED')
            self.target = target
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().error(f'Target rejected: {exc}')

    # ------------------------------------------------------------------
    # Safety checks & UR-driver stop handoff
    # ------------------------------------------------------------------

    def _active_failure(self, now: int) -> Optional[str]:
        # A precise reason is essential for distinguishing the first failure
        # from a subsequent UR-driver watchdog shutdown.
        if not self.driver_enabled:
            return 'DRIVER_DISABLED'
        if not self._driver_fresh(now):
            return 'DRIVER_HEARTBEAT_TIMEOUT'
        if self.driver_mode != 'VELOCITY' or not self._mode_fresh(now):
            return 'DRIVER_NOT_IN_VELOCITY_MODE'
        if not self._recent(self.last_joint_time, now, self.motion_joint_age):
            return 'JOINT_STATE_STALE'
        if not self._recent(self.last_image_time, now, self.motion_image_age):
            return 'STEREO_TRACKING_AGE_EXCEEDED'
        if self.latest is None:
            return 'STEREO_TRACKING_MISSING'
        if self.target is None:
            return 'TARGET_MISSING'
        if not self._jacobian_ready():
            return 'JACOBIAN_INVALID'
        return None

    def _begin_stop(self, reason: str, detail: Optional[str] = None) -> None:
        if self.phase == Phase.STOPPING:
            return
        self.reason = reason
        self.last_command[:] = 0.0
        self.last_command_ns = None
        self.phase = Phase.STOPPING
        self.stop_started = monotonic()
        self.disable_accepted = False
        self.disable_error = None
        msg = f'IBVS STOPPING: {reason} ({detail})' if detail else f'IBVS STOPPING: {reason}'
        self.get_logger().warn(msg)
        # Service call is nonblocking. Never spin_until_future_complete here.
        self._request_disable()

    def _request_disable(self) -> None:
        if self.phase != Phase.STOPPING or not self.disable_client.service_is_ready():
            return
        if self.disable_future is not None and not self.disable_future.done():
            return
        if monotonic() - self.disable_last_request < DISABLE_RETRY_INTERVAL_SEC:
            return
        self.disable_last_request = monotonic()
        self.disable_future = self.disable_client.call_async(SetBool.Request(data=False))
        self.disable_future.add_done_callback(self._disable_done)

    def _disable_done(self, future: Any) -> None:
        try:
            response = future.result()
            self.disable_accepted = bool(response.success)
            if not response.success:
                self.disable_error = response.message
        except Exception as exc:
            self.disable_error = str(exc)
        # Acceptance is not physical confirmation. Wait for the mode topic.

    def _stop_tick(self, now: int) -> None:
        # Publish zeros while the driver may still own velocity mode. The UR
        # driver must independently execute speedStop() on disable.
        self._publish_command(np.zeros(NUM_JOINTS))
        if self._driver_confirmed_disabled(now):
            self.phase = Phase.IDLE
            self.get_logger().info(f'IBVS stopped; driver DISABLED: {self.reason}')
            return
        self._request_disable()
        if self.stop_started is not None and monotonic() - self.stop_started > STOP_CONFIRM_WARN_SEC:
            # Remain STOPPING; do not falsely claim driver is disabled.
            self.get_logger().error(
                'Driver disable unconfirmed; check UR driver and emergency stop'
            )
            self.stop_started = monotonic()

    # ------------------------------------------------------------------
    # Service handlers
    # ------------------------------------------------------------------

    def set_pre_enable(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        if not request.data:
            if self.phase != Phase.IDLE:
                self._begin_stop('PRE_ENABLE_CANCELED')
            response.success, response.message = True, self.phase
            return response

        now = self._clock_ns()
        ready = (
            self.phase == Phase.IDLE
            and self._driver_confirmed_disabled(now)
            and self._fresh(now)
            and self.target is not None
            and self.latest is not None
            and self._jacobian_ready()
        )
        response.success = bool(ready)
        if ready:
            self.phase = Phase.PRE_ENABLE
            self.reason = 'PRE_ENABLE_REQUESTED'
            self.last_command[:] = 0.0
            self.last_command_ns = None
        response.message = (
            'PRE_ENABLE: zero heartbeat'
            if ready
            else 'Not ready: disabled driver, fresh data, target, or Jacobian'
        )
        return response

    def set_active(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        if not request.data:
            if self.phase != Phase.IDLE:
                self._begin_stop('MANUAL_DEACTIVATION')
            response.success, response.message = True, self.phase
            return response

        now = self._clock_ns()
        failure = self._active_failure(now)
        if failure is None:
            if not self.tracking_valid:
                failure = 'STEREO_DETECTION_LOST'
            elif self.consecutive_valid < self.valid_recovery_frames:
                failure = 'TRACKING_RECOVERY_PENDING'

        ready = self.phase == Phase.PRE_ENABLE and failure is None
        response.success = bool(ready)
        if ready:
            self.phase = Phase.ACTIVE
            self.reason = 'ACTIVATED'
            self.last_command[:] = 0.0
            self.last_command_ns = now
        response.message = (
            'ACTIVE'
            if ready
            else f'Activation rejected: phase={self.phase}, reason={failure}'
        )
        return response

    def reset_calibration(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        if self.phase != Phase.IDLE:
            response.success = False
            response.message = 'IBVS must be IDLE before resetting calibration'
            return response

        self.est = self._create_estimator()
        self.loaded_calibration = False
        self.previous = None
        self.last_residual_px = None
        self.get_logger().info(
            'Calibration reset; online Jacobian estimation enabled for overwrite'
        )
        response.success, response.message = True, 'Calibration reset; ready for warmup'
        return response

    def save_calibration(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        if self.phase != Phase.IDLE:
            response.success, response.message = False, 'IBVS must be IDLE before saving'
            return response

        if self.loaded_calibration:
            response.success = False
            response.message = (
                'Calibration is frozen from loaded/saved YAML; launch with '
                'overwrite_calibration:=true or call /ibvs/reset_calibration '
                'before running warmup to overwrite'
            )
            return response

        samples, rank = int(self.est.samples), int(self.est.rank)
        if (
            samples < int(self.cfg['min_samples'])
            or rank < int(self.cfg['min_excitation_rank'])
            or not self._valid_jacobian()
        ):
            response.success = False
            response.message = f'Insufficient calibration: samples={samples}, rank={rank}'
            return response

        try:
            overwriting = self.calibration_path.is_file()
            self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
            self.est.save_yaml(
                self.calibration_path,
                {'initial_joints_rad': self.warmup_cfg.get('initial_joints_rad')},
            )
            # Freeze the newly saved Jacobian immediately for target reaching.
            self.loaded_calibration = True
            action = 'Overwrote' if overwriting else 'Saved'
            self.get_logger().info(
                f'{action} Jacobian ({samples} samples, rank={rank}): {self.calibration_path}'
            )
            response.success = True
            response.message = f'{action}: {self.calibration_path}'
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    # ------------------------------------------------------------------
    # Control loop & command publishing
    # ------------------------------------------------------------------

    def _publish_command(self, cmd: np.ndarray) -> None:
        self.pub.publish(Float64MultiArray(data=np.asarray(cmd, dtype=float).tolist()))
        now = monotonic()
        if self.last_publish_mono is not None:
            gap_ms = (now - self.last_publish_mono) * 1000.0
            self.max_publish_gap_ms = max(self.max_publish_gap_ms, gap_ms)
        self.last_publish_mono = now

    def _hold_zero_active(self, now: int) -> None:
        self._publish_command(np.zeros(NUM_JOINTS))
        self.last_command[:] = 0.0
        self.last_command_ns = now

    def _apply_motion_limits(self, cmd: np.ndarray, now: int) -> np.ndarray:
        cmd = np.clip(cmd, -self.velocity_limit, self.velocity_limit)
        if self.last_command_ns is not None:
            dt = min(max((now - self.last_command_ns) * 1e-9, 0.0), MAX_DT_SEC)
            delta = self.acceleration_limit * dt
            cmd = np.clip(cmd, self.last_command - delta, self.last_command + delta)
        return cmd

    def _within_tracking_grace(self) -> bool:
        loss_sec = self._tracking_loss_duration()
        return loss_sec is not None and loss_sec < self.tracking_loss_grace

    def _tick_active(self, now: int) -> None:
        failure = self._active_failure(now)
        if failure is None and not self.tracking_valid:
            failure = 'STEREO_DETECTION_LOST'

        if failure:
            # Zero immediately on loss. A brief dropout cannot move the arm.
            if failure == 'STEREO_DETECTION_LOST' and self._within_tracking_grace():
                self._hold_zero_active(now)
            else:
                detail = None
                if failure == 'STEREO_DETECTION_LOST':
                    loss_sec = self._tracking_loss_duration()
                    loss_ms = loss_sec * 1000.0 if loss_sec is not None else -1.0
                    detail = (
                        f'cam1_found={self.cam1_found}, cam2_found={self.cam2_found}, '
                        f'loss_ms={loss_ms:.1f}, grace_ms={self.tracking_loss_grace * 1000.0:.1f}, '
                        f'error={self.last_tracking_error}'
                    )
                self._begin_stop(failure, detail=detail)
            return

        if self.consecutive_valid < self.valid_recovery_frames:
            self._hold_zero_active(now)
            return

        try:
            cmd, error, reached = self.controller.compute(self.latest, self.target, self.est.J)
            self.last_error_px = float(error) if error is not None else None
            cmd = np.asarray(cmd, dtype=float)
            if cmd.shape != (NUM_JOINTS,) or not np.isfinite(cmd).all():
                raise ValueError('Invalid IBVS command')
            if reached:
                self._begin_stop('TARGET_REACHED')
                return
            cmd = self._apply_motion_limits(cmd, now)
            self.last_command = cmd.copy()
            self.last_command_ns = now
            self._publish_command(cmd)
        except Exception as exc:
            self._begin_stop(f'CONTROL_ERROR: {exc}')

    def _tick_pre_enable(self) -> None:
        # No motion before explicit activation, even if UR driver enabled.
        if self.driver_mode in WARMUP_MODES:
            self._begin_stop('DRIVER_WARMUP')
        else:
            self._publish_command(np.zeros(NUM_JOINTS))

    def tick(self) -> None:
        start = perf_counter()
        now = self._clock_ns()
        self.last_error_px = None

        if self.phase == Phase.ACTIVE:
            self._tick_active(now)
        elif self.phase == Phase.PRE_ENABLE:
            self._tick_pre_enable()

        # Run stop tick in the same cycle if ACTIVE or PRE_ENABLE transitioned to STOPPING.
        if self.phase == Phase.STOPPING:
            self._stop_tick(now)

        self.last_control_processing_ms = (perf_counter() - start) * 1000.0

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def publish_status(self) -> None:
        now = self._clock_ns()
        loss_sec = self._tracking_loss_duration()
        report = {
            'phase': self.phase,
            'active': self.phase == Phase.ACTIVE,
            'reason': self.reason,
            'fresh': self._fresh(now),
            'driver_enabled': self.driver_enabled,
            'driver_mode': self.driver_mode,
            'driver_fresh': self._driver_fresh(now),
            'jacobian_ready': self._jacobian_ready(),
            'samples': int(self.est.samples),
            'excitation_rank': int(self.est.rank),
            'error_px': self.last_error_px,
            'joint_velocity_filtered': self.velocity.tolist(),
            'jacobian_residual_px': self.last_residual_px,
            'processing_ms': self.last_processing_ms,
            'control_processing_ms': self.last_control_processing_ms,
            'racket_pixels': self.latest.tolist() if self.latest is not None else None,
            'target_pixels': self.target.tolist() if self.target is not None else None,
            'jacobian': np.asarray(self.est.J).tolist(),
            'loaded_calibration': self.loaded_calibration,
            'overwrite_calibration': self.overwrite_calibration,
            'disable_accepted': self.disable_accepted,
            'disable_error': self.disable_error,
            'max_publish_gap_ms': self.max_publish_gap_ms,
            'tracking_valid': self.tracking_valid,
            'cam1_found': self.cam1_found,
            'cam2_found': self.cam2_found,
            'tracking_error': self.last_tracking_error,
            'tracking_loss_grace_ms': self.tracking_loss_grace * 1000.0,
            'tracking_loss_duration_ms': loss_sec * 1000.0 if loss_sec is not None else None,
            'detection_failures': self.detection_failures,
            'interpolation_failures': self.interpolation_failures,
            'tracking_parse_failures': self.tracking_parse_failures,
            'consecutive_valid': self.consecutive_valid,
            'image_age_ms': (
                (now - self.last_image_time) / NS_PER_MS
                if self.last_image_time is not None
                else None
            ),
            'motion_image_age_limit_ms': self.motion_image_age * 1000.0,
        }
        self.status_pub.publish(String(data=json.dumps(report)))


def main() -> None:
    rclpy.init()
    node = None
    try:
        node = IBVSControlNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node.phase != Phase.IDLE:
                node._begin_stop('SHUTDOWN')
                node._publish_command(np.zeros(NUM_JOINTS))
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()