# Overview
- I need to improve IBVS control from ball tracking to formulation of online jacobian estimation.
- The refinement process is composed of two steps.
	- improve ball tracking performance.
		- I will proceed with MOT by including association steps by Hungarian algorithm and motion-based static-object elimination.
	- make jacobian flexible by not forcing both cameras to detect both ball and racket.
		- jacobian can be $\mathbb{R}^{2 \times 6}$ or $\mathbb{R}^{4 \times 6}$.  
- I will start from Step 1, followed by Step 2.


## Step 1. Tracking : IDEAS to improve tracking performance of ball

→ improve ball tracking performance

- actual ball is not necessarily the highest score, 
- implement MOT using distance and shape matching, fundamental detectio is by template matching
- hungarian algorithm
- track object & remove static one.

- alternative way
- replacing single-frame template matching or Hough circles with 3-frame temporal differencing + brightness/intensity thresholding + connected-components shape filtering, wrapped inside a Kalman filter ROI loop.
- Single-frame methods like Hough circles and template matching fail because a moving ball is rarely a clean circle (due to motion blur) and static backgrounds constantly trigger false positives. Combining motion, color, and trajectory solves both issues in milliseconds on a CPU.
	- 1. Candidate Extraction (Motion + Color)
```text
Instead of searching the whole image for a circle, isolate moving pixels of the right color first:

Three-frame differencing: Compute \(\vert{}I_t - I_{t-1}\vert{} \land \vert{}I_{t+1} - I_t\vert{}\) (or \(\vert{}I_t - I_{t-1}\vert{}\) for zero-latency live streams) to suppress static court lines, spectators, and lighting gradients.
Color-space masking (HSV or Lab): Convert only the moving pixels to HSV or CIE Lab and threshold for the ball's hue/chroma (or high luminance if it's a white ball). Lab separates brightness from color, making it much more resilient to stadium shadows than RGB.

Morphological cleanup: Apply a fast 3x3 morphological opening (to kill single-pixel sensor noise) followed by closing (to merge split halves of a blurred ball).
```

## Step 2. Robust IBVS Control
→ ibvs: make it work if either cam1 or cam 2 has valid target.
→ designate the reqirement in 4 conditions
→ both, either, cam1 only, cam2 only
→ cam1 can be bottleneck.
→ need to change camera setup for robust detection.
	- but this should be the last experiments to maintain the learned model performance.

## Actual Implementation Details

### MOT
- MOT (Multiple Object Tracking) seems promising.
	- Detect objects which is higher than the threshold of template matching.
	- Associate detected objects across frames using hungarian algorithm : `/mpc_pkg/mpc_pkg/ibvs/association.py`
		- cost function : 
			- distance based on mean squared error for center position.
			- size difference timed by aspect ratio
				- $\mathrm{sizeDiff}\times \max \left( \frac{\frac{w_{1}}{h_{1}}}{\frac{w_{2}}{h_{2}}}, \frac{\frac{w_{2}}{h_{2}}}{\frac{w_{1}}{h_{1}}}\right)$
	- Static object elimination : in `association.py` or `/mpc_pkg/mpc_pkg/ibvs/runtime_core.py`
		- if the motion during the last 5 frames (`frame_past_mot`) is less than 10 pixels (`pixel_static_mot`), eliminate the tracks from the MOT.
- Trajectory Prediction should be revised to accomodate multi-object trajectories.

#### Files to implement
- I want to refactor both manual target reaching for jacobian calibration and hitting a ball.

## `/mpc_pkg/mpc_pkg/ibvs_control_node.py`
```python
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
```

## `/mpc_pkg/mpc_pkg/ibvs_hit_control_node.py`
```python
"""Dual-camera hitting IBVS with prediction gating and explicit UR-driver handoff.

IDLE publishes nothing; PRE_ENABLE publishes zero qdot; ARMED publishes zero
qdot while waiting for a valid flight; ACTIVE publishes bounded IBVS commands
only with valid stereo tracking and an accepted fresh prediction.
STOPPING publishes zeros, asynchronously disables the driver, and waits for
DISABLED. Hitting uses a previously calibrated Jacobian; it never runs warm-up.
"""
import json
import math
from collections import deque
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
from mpc_pkg.ibvs.ibvs_controller import IBVSController
from mpc_pkg.ibvs.online_jacobian_estimator import OnlineJacobianEstimator

CAMERAS = ('cam1', 'cam2')
ZERO = np.zeros(6, dtype=float)


def json_safe(value):
    """Convert NumPy diagnostic values to strict JSON without crashing timers.

    Non-finite diagnostic numbers become null. Never apply this conversion to
    motion commands or to prediction validity checks.
    """
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int)):
        return value
    raise TypeError(f'Unsupported diagnostic value: {type(value).__name__}')


class IBVSControlNode(Node):
    def __init__(self):
        super().__init__('ibvs_hit_control_node')
        path = Path(self.declare_parameter(
            'config_path', '/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg = yaml.safe_load(path.read_text())
        if not isinstance(cfg, dict):
            raise ValueError('IBVS configuration must be a YAML mapping')
        self.cfg = cfg['ibvs_control']
        self.warmup_cfg = cfg.get('warmup', {})
        ac = cfg.get('adaptive_target', {})
        safety = cfg.get('safety_filter', {})
        self.calibration_path = Path(self.warmup_cfg.get(
            'jacobian_file', '/workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml'))
        self.est = OnlineJacobianEstimator(self.cfg['forgetting'], self.cfg['covariance'],
                                           self.cfg['min_joint_motion_rad'])
        self.controller = IBVSController(self.cfg['gain'], self.cfg['damping'],
                                         self.cfg['max_joint_velocity_rad_s'], self.cfg['tolerance_px'])
        self.velocity_limit = self._limit(safety.get('maximum_joint_velocity', [0.1] * 6), 'velocity')
        self.acceleration_limit = self._limit(safety.get('maximum_joint_acceleration', [0.5] * 6), 'acceleration')
        self.hz = float(self.cfg['control_hz'])
        self.data_age = float(self.cfg['max_data_age_sec'])
        self.motion_image_age = min(self.data_age, 0.20)
        self.motion_joint_age = min(self.data_age, 0.20)
        self.max_gap = float(self.cfg['max_pair_gap_sec'])
        self.joint_filter_hz = float(self.cfg['joint_velocity_lowpass_hz'])
        self.tracking_loss_grace = 0.05
        self.valid_recovery_frames = 2
        self.prediction_max_age = min(float(ac.get('max_tracking_age_sec', 0.15)), 0.20)
        self.prediction_tracking_lag_sec = min(self.prediction_max_age, 0.10)
        self.time_min = float(ac.get('time_min_to_target', 0.05))
        self.time_max = float(ac.get('time_max_to_target', 2.0))
        if (any(not math.isfinite(v) or v <= 0 for v in
                (self.hz, self.data_age, self.max_gap, self.joint_filter_hz,
                 self.prediction_max_age, self.time_min, self.time_max))
                or self.time_min >= self.time_max):
            raise ValueError('Invalid IBVS or adaptive prediction timing parameters')

        self.phase = 'IDLE'
        self.reason = 'STARTUP'
        self.joints = deque(maxlen=3000)
        self.previous = self.latest = self.target = self.manual_target = None
        self.tracking_valid = False
        self.tracking_invalid_since = None
        self.consecutive_valid = 0
        self.cam1_found = self.cam2_found = False
        self.detection_failures = self.interpolation_failures = self.tracking_parse_failures = 0
        self.last_tracking_error = None
        self.driver_enabled = False
        self.driver_mode = None
        self.last_driver_time = self.last_mode_time = None
        self.last_joint_time = self.last_image_time = self.last_tracking_stamp = None
        self.velocity = ZERO.copy()
        self.last_command = ZERO.copy()
        self.last_command_ns = None
        self.last_error_px = self.last_residual_px = self.last_processing_ms = None
        self.last_control_processing_ms = None
        self.loaded_calibration = False
        self.stop_started = None
        self.disable_future = None
        self.disable_last_request = -1e9
        self.disable_accepted = False
        self.disable_error = None
        self.last_publish_mono = None
        self.max_publish_gap_ms = 0.0
        self.prediction_stamp = self.prediction_received_mono = None
        self.prediction_accepted = False
        self.prediction_reason = 'NO_PREDICTION'
        self.prediction_times = {}
        self.prediction_target = None
        self.prediction_enabled = False
        self.valid_prediction_frames = 0
        self.required_prediction_frames = max(2, int(ac.get('hit_arm_valid_frames', 2)))
        self.accepted_target_updates = 0
        self.armed_since = None
        self.armed_timeout_sec = float(ac.get('hit_arm_timeout_sec', 15.0))
        if not math.isfinite(self.armed_timeout_sec) or self.armed_timeout_sec <= 0:
            raise ValueError('hit_arm_timeout_sec must be positive')

        self.pub = self.create_publisher(Float64MultiArray, '/robot_qdot_cmd', 10)
        self.status_pub = self.create_publisher(String, '/ibvs_hit/control_status', 10)
        self.joint_sub = self.create_subscription(JointState, '/q_robot', self.on_joint, qos_profile_sensor_data)
        self.track_sub = self.create_subscription(String, cfg['runtime']['tracking_topic'],
                                                   self.on_tracking, qos_profile_sensor_data)
        self.target_sub = self.create_subscription(String, '/ibvs/manual_target', self.on_target, 10)
        self.prediction_sub = self.create_subscription(String, '/ibvs/adaptive_prediction', self.on_prediction, 10)
        self.driver_sub = self.create_subscription(Bool, '/ur_driver/enabled', self.on_driver, 10)
        self.mode_sub = self.create_subscription(String, '/ur_driver/motion_mode', self.on_mode, 10)
        self.disable_client = self.create_client(SetBool, '/ur_driver/set_enabled')
        self.active_srv = self.create_service(SetBool, '/ibvs_hit/set_active', self.set_active)
        self.pre_srv = self.create_service(SetBool, '/ibvs_hit/set_pre_enable', self.set_pre_enable)
        self.save_srv = self.create_service(Trigger, '/ibvs_hit/save_jacobian', self.save_calibration)
        self.timer = self.create_timer(1.0 / self.hz, self.tick)
        self.diagnostic_timer = self.create_timer(0.2, self.publish_status)
        # Hitting requires a previously validated calibration; never learn here.
        if self.calibration_path.is_file():
            try:
                self.est.load_yaml(self.calibration_path)
                if not self._valid_jacobian():
                    raise ValueError('Invalid loaded Jacobian shape or values')
                self.loaded_calibration = True
                self.get_logger().info(f'Loaded Jacobian: {self.calibration_path}')
            except Exception as exc:
                self.get_logger().error(f'Calibration rejected: {exc}')
        self.get_logger().warning('Hitting IBVS IDLE; no warm-up; explicit PRE_ENABLE required')

    @staticmethod
    def _limit(value, name):
        arr = np.asarray(value, dtype=float)
        if arr.shape != (6,) or not np.isfinite(arr).all() or np.any(arr <= 0):
            raise ValueError(f'{name} limits require six positive finite values')
        return arr

    def _clock_ns(self):
        return self.get_clock().now().nanoseconds

    @staticmethod
    def _recent(stamp, now, age):
        return stamp is not None and 0 <= now - stamp < age * 1e9

    def _fresh(self, now):
        return self._recent(self.last_joint_time, now, self.data_age) and self._recent(self.last_image_time, now, self.data_age)

    def _driver_fresh(self, now):
        return self._recent(self.last_driver_time, now, 1.0)

    def _valid_jacobian(self):
        j = np.asarray(self.est.J, dtype=float)
        return j.shape == (4, 6) and bool(np.isfinite(j).all())

    def _jacobian_ready(self):
        return bool(self.loaded_calibration and self._valid_jacobian())

    def on_driver(self, msg):
        self.driver_enabled = bool(msg.data)
        self.last_driver_time = self._clock_ns()
        if not self.driver_enabled and self.phase in ('ARMED', 'ACTIVE'):
            self._begin_stop('DRIVER_DISABLED')

    def on_mode(self, msg):
        self.driver_mode = msg.data
        self.last_mode_time = self._clock_ns()
        # Startup positioning is also an exclusive moveJ owner.
        if msg.data in ('WARMUP', 'WARMUP_STOPPING', 'INITIALIZING', 'INITIAL_STOPPING') and self.phase in ('PRE_ENABLE', 'ARMED', 'ACTIVE'):
            self._begin_stop('DRIVER_POSITIONING')

    def on_joint(self, msg):
        if len(msg.position) != 6:
            return
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        q = np.asarray(msg.position, dtype=float)
        if stamp <= 0 or not np.isfinite(q).all() or (self.joints and stamp <= self.joints[-1][0]):
            return
        if self.joints:
            dt = (stamp - self.joints[-1][0]) * 1e-9
            if 0 < dt < 0.1:
                alpha = 1 - math.exp(-2 * math.pi * self.joint_filter_hz * dt)
                self.velocity += alpha * ((q - self.joints[-1][1]) / dt - self.velocity)
        self.joints.append((stamp, q))
        self.last_joint_time = self._clock_ns()

    def joint_at(self, stamp):
        for i in range(len(self.joints) - 1, 0, -1):
            t1, q1 = self.joints[i]
            t0, q0 = self.joints[i - 1]
            if t0 <= stamp <= t1 and t1 > t0:
                return q0 + (q1 - q0) * ((stamp - t0) / (t1 - t0))
        return None

    def _invalidate_tracking(self, reason):
        # Keep last valid features for diagnostics, but NEVER command from them.
        self.tracking_valid = False
        self.consecutive_valid = 0
        self.previous = None
        self.last_tracking_error = reason
        if self.tracking_invalid_since is None:
            self.tracking_invalid_since = monotonic()

    def on_tracking(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = int(data['stamp_ns'])
            if stamp <= 0 or (self.last_tracking_stamp is not None and stamp <= self.last_tracking_stamp):
                return
            self.last_tracking_stamp = stamp
            self.cam1_found = bool(data['cam1']['racket']['found'])
            self.cam2_found = bool(data['cam2']['racket']['found'])
            if not (self.cam1_found and self.cam2_found):
                self.detection_failures += 1
                self._invalidate_tracking('RACKET_NOT_FOUND')
                return
            s = np.asarray([data[c]['racket'][axis] for c in CAMERAS for axis in ('x', 'y')], dtype=float)
            if s.shape != (4,) or not np.isfinite(s).all():
                raise ValueError('Invalid stereo features')
            self.latest = s
            self.last_image_time = self._clock_ns()
            self.tracking_valid = True
            self.tracking_invalid_since = None
            self.consecutive_valid += 1
            self.last_tracking_error = None
            self.last_processing_ms = max(float(data[c].get('processing_ms', 0)) for c in CAMERAS)
            q = self.joint_at(stamp)
            if q is None:
                self.interpolation_failures += 1
                self.previous = None
                return
            if self.previous is not None:
                old_t, old_q, old_s = self.previous
                dt = (stamp - old_t) * 1e-9
                if 0 < dt <= self.max_gap:
                    self.last_residual_px = float(np.linalg.norm((s - old_s) - self.est.J @ (q - old_q)))
                    # The loaded calibration is frozen during hitting.
            self.previous = (stamp, q, s)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self.tracking_parse_failures += 1
            self._invalidate_tracking(f'INVALID_TRACKING: {exc}')

    def on_target(self, msg):
        """Retain manual-target compatibility, but never authorize hitting from it."""
        try:
            data = json.loads(msg.data)
            target = np.asarray([data[c][axis] for c in CAMERAS for axis in ('x', 'y')], dtype=float)
            if target.shape == (4,) and np.isfinite(target).all():
                self.manual_target = target
        except (ValueError, TypeError, KeyError):
            pass

    def on_prediction(self, msg):
        """Invalidate previously accepted targets on new negative prediction evidence."""
        try:
            data = json.loads(msg.data)
            stamp = int(data['stamp_ns'])
            if stamp <= 0 or (self.prediction_stamp is not None and stamp <= self.prediction_stamp):
                return
            self.prediction_stamp = stamp
            self.prediction_received_mono = monotonic()
            self.prediction_accepted = False
            self.prediction_times = {}
            # Keep the last accepted target for diagnostics, but never command
            # from it after the prediction gate rejects or expires.
            self.prediction_enabled = bool(data.get('enabled', False))
            if not self.prediction_enabled:
                raise ValueError('ADAPTIVE_PUBLICATION_DISABLED')
            if (self.last_tracking_stamp is None or stamp > self.last_tracking_stamp or
                    (self.last_tracking_stamp - stamp) * 1e-9 > self.prediction_tracking_lag_sec):
                raise ValueError('PREDICTION_TRACKING_STAMP_MISMATCH')
            coords = []
            for cam in CAMERAS:
                item = data['cameras'][cam]
                if not bool(item.get('target_accepted', False)):
                    raise ValueError(f'{cam.upper()}_PREDICTION_REJECTED: {item.get("rejection_reason")}')
                arrival = float(item['time_to_target_sec'])
                if not math.isfinite(arrival) or not self.time_min <= arrival <= self.time_max:
                    raise ValueError(f'{cam.upper()}_ARRIVAL_OUTSIDE_WINDOW')
                target = np.asarray(item['target'], dtype=float)
                if target.shape != (2,) or not np.isfinite(target).all():
                    raise ValueError(f'{cam.upper()}_INVALID_TARGET')
                self.prediction_times[cam] = arrival
                coords.extend(target.tolist())
            self.prediction_target = np.asarray(coords, dtype=float)
            # Update the target ONLY on a fully validated stereo prediction.
            self.target = self.prediction_target.copy()
            self.accepted_target_updates += 1
            self.valid_prediction_frames += 1
            self.prediction_accepted = True
            self.prediction_reason = 'ACCEPTED'
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            self.prediction_accepted = False
            self.valid_prediction_frames = 0
            self.prediction_reason = str(exc)
            if self.phase == 'ACTIVE':
                self._begin_stop(f'PREDICTION_INVALID: {exc}')

    def _prediction_failure(self):
        if self.prediction_received_mono is None:
            return 'PREDICTION_MISSING'
        if monotonic() - self.prediction_received_mono > self.prediction_max_age:
            return 'PREDICTION_EXPIRED'
        if not self.prediction_accepted or self.prediction_target is None:
            return f'PREDICTION_REJECTED: {self.prediction_reason}'
        if (self.last_tracking_stamp is None or self.prediction_stamp is None or
                self.prediction_stamp > self.last_tracking_stamp or
                (self.last_tracking_stamp - self.prediction_stamp) * 1e-9 > self.prediction_tracking_lag_sec):
            return 'PREDICTION_NOT_CURRENT_TRACKING_FRAME'
        return None

    def _pre_enable_failure(self, now):
        # PRE_ENABLE is a zero-only heartbeat. A flying ball is NOT required.
        if self.phase != 'IDLE':
            return f'PHASE_{self.phase}'
        if self.driver_enabled or self.driver_mode != 'DISABLED':
            return 'DRIVER_NOT_DISABLED'
        if not self._driver_fresh(now) or not self._recent(self.last_mode_time, now, 1.0):
            return 'DRIVER_STATUS_STALE'
        if not self._jacobian_ready():
            return 'CALIBRATION_NOT_LOADED'
        if not self._recent(self.last_joint_time, now, self.motion_joint_age):
            return 'JOINT_STATE_STALE'
        return None

    def _driver_motion_failure(self, now):
        # These gates apply even while ARMED and publishing only zeros.
        if not self.driver_enabled:
            return 'DRIVER_DISABLED'
        if not self._driver_fresh(now):
            return 'DRIVER_HEARTBEAT_TIMEOUT'
        if self.driver_mode != 'VELOCITY' or not self._recent(self.last_mode_time, now, 1.0):
            return 'DRIVER_NOT_IN_VELOCITY_MODE'
        if not self._recent(self.last_joint_time, now, self.motion_joint_age):
            return 'JOINT_STATE_STALE'
        if not self._jacobian_ready():
            return 'JACOBIAN_INVALID'
        return None

    def _active_failure(self, now):
        failure = self._driver_motion_failure(now)
        if failure:
            return failure
        if not self._recent(self.last_image_time, now, self.motion_image_age):
            return 'STEREO_TRACKING_AGE_EXCEEDED'
        if not self.tracking_valid or self.latest is None:
            return 'STEREO_TRACKING_MISSING'
        if self.consecutive_valid < self.valid_recovery_frames:
            return 'TRACKING_RECOVERY_PENDING'
        return self._prediction_failure()

    def _begin_stop(self, reason):
        if self.phase == 'STOPPING':
            return
        self.reason = reason
        self.last_command[:] = 0
        self.last_command_ns = None
        self.phase = 'STOPPING'
        self.stop_started = monotonic()
        self.disable_accepted = False
        self.disable_error = None
        self.get_logger().warning(f'Hitting IBVS STOPPING: {reason}')
        # Service call is nonblocking. Never spin_until_future_complete here.
        self._request_disable()

    def _request_disable(self):
        if self.phase != 'STOPPING' or not self.disable_client.service_is_ready():
            return
        if self.disable_future is not None and not self.disable_future.done():
            return
        if monotonic() - self.disable_last_request < 0.5:
            return
        self.disable_last_request = monotonic()
        self.disable_future = self.disable_client.call_async(SetBool.Request(data=False))
        self.disable_future.add_done_callback(self._disable_done)

    def _disable_done(self, future):
        try:
            response = future.result()
            self.disable_accepted = bool(response.success)
            if not response.success:
                self.disable_error = response.message
        except Exception as exc:
            self.disable_error = str(exc)

    def _stop_tick(self, now):
        # Publish zeros while the driver may still own velocity mode.
        self._publish_command(ZERO)
        if (self.driver_mode == 'DISABLED' and not self.driver_enabled and
                self._recent(self.last_mode_time, now, 1.0) and self._driver_fresh(now)):
            self.phase = 'IDLE'
            self.get_logger().info(f'Hitting IBVS stopped; driver DISABLED: {self.reason}')
            return
        self._request_disable()
        if self.stop_started is not None and monotonic() - self.stop_started > 2.0:
            self.get_logger().error('Driver disable unconfirmed; check UR driver and emergency stop')
            self.stop_started = monotonic()

    def set_pre_enable(self, request, response):
        if not request.data:
            if self.phase != 'IDLE':
                self._begin_stop('PRE_ENABLE_CANCELED')
            response.success, response.message = True, self.phase
            return response
        failure = self._pre_enable_failure(self._clock_ns())
        response.success = failure is None
        if response.success:
            self.phase = 'PRE_ENABLE'
            self.reason = 'PRE_ENABLE_REQUESTED'
            self.last_command[:] = 0
            self.last_command_ns = None
        response.message = 'PRE_ENABLE: zero heartbeat' if response.success else f'PRE_ENABLE rejected: {failure}'
        return response

    def set_active(self, request, response):
        """Arm an enabled driver without requiring a ball at service-call time.

        Motion begins only after subsequent accepted stereo predictions. The
        service response means ARMED, not that a trajectory is safe or moving.
        """
        if not request.data:
            if self.phase != 'IDLE':
                self._begin_stop('MANUAL_DEACTIVATION')
            response.success, response.message = True, self.phase
            return response
        failure = self._driver_motion_failure(self._clock_ns())
        if self.phase != 'PRE_ENABLE':
            failure = f'PHASE_{self.phase}'
        response.success = failure is None
        if response.success:
            self.phase = 'ARMED'
            self.reason = 'WAITING_FOR_VALID_FLIGHT'
            self.armed_since = monotonic()
            self.valid_prediction_frames = 0
            self.prediction_accepted = False
            self.last_command[:] = 0
            self.last_command_ns = None
        response.message = ('ARMED: zero qdot until accepted stereo flight' if response.success
                            else f'Arming rejected: {failure}')
        return response

    def save_calibration(self, request, response):
        # Retained for interface compatibility; hitting never calibrates online.
        response.success = False
        response.message = 'Hitting controller uses loaded calibration; save via manual IBVS calibration node'
        return response

    def _publish_command(self, cmd):
        self.pub.publish(Float64MultiArray(data=np.asarray(cmd, dtype=float).tolist()))
        now = monotonic()
        if self.last_publish_mono is not None:
            self.max_publish_gap_ms = max(self.max_publish_gap_ms, (now - self.last_publish_mono) * 1000)
        self.last_publish_mono = now

    def tick(self):
        start = perf_counter()
        now = self._clock_ns()
        self.last_error_px = None
        if self.phase == 'ARMED':
            # Never move on the act of arming. Require fresh predictions received
            # AFTER arming and consecutive valid observations before moving.
            failure = self._driver_motion_failure(now)
            if failure:
                self._begin_stop(failure)
            elif monotonic() - self.armed_since > self.armed_timeout_sec:
                self._begin_stop('ARMED_TIMEOUT')
            elif (self._active_failure(now) is None and
                  self.valid_prediction_frames >= self.required_prediction_frames):
                self.phase = 'ACTIVE'
                self.reason = 'VALID_FLIGHT_CONFIRMED'
                self.last_command[:] = 0
                self.last_command_ns = now
                self._publish_command(ZERO)
            else:
                self._publish_command(ZERO)
        elif self.phase == 'ACTIVE':
            failure = self._active_failure(now)
            if failure is None and not self.tracking_valid:
                failure = 'STEREO_DETECTION_LOST'
            if failure:
                if (failure == 'STEREO_DETECTION_LOST' and self.tracking_invalid_since is not None
                        and monotonic() - self.tracking_invalid_since < self.tracking_loss_grace):
                    self._publish_command(ZERO)
                    self.last_command[:] = 0
                    self.last_command_ns = now
                else:
                    self._begin_stop(failure)
            elif self.consecutive_valid < self.valid_recovery_frames:
                self._publish_command(ZERO)
                self.last_command[:] = 0
                self.last_command_ns = now
            else:
                try:
                    cmd, error, reached = self.controller.compute(self.latest, self.target, self.est.J)
                    self.last_error_px = float(error) if error is not None else None
                    cmd = np.asarray(cmd, dtype=float)
                    if cmd.shape != (6,) or not np.isfinite(cmd).all():
                        raise ValueError('Invalid IBVS command')
                    if reached:
                        self._begin_stop('TARGET_REACHED')
                    else:
                        cmd = np.clip(cmd, -self.velocity_limit, self.velocity_limit)
                        if self.last_command_ns is not None:
                            dt = min(max((now - self.last_command_ns) * 1e-9, 0.0), 0.1)
                            delta = self.acceleration_limit * dt
                            cmd = np.clip(cmd, self.last_command - delta, self.last_command + delta)
                        self.last_command = cmd.copy()
                        self.last_command_ns = now
                        self._publish_command(cmd)
                except Exception as exc:
                    self._begin_stop(f'CONTROL_ERROR: {exc}')
        elif self.phase == 'PRE_ENABLE':
            if self.driver_mode in ('WARMUP', 'WARMUP_STOPPING', 'INITIALIZING', 'INITIAL_STOPPING'):
                self._begin_stop('DRIVER_POSITIONING')
            else:
                # No motion before explicit activation, even without a valid ball prediction.
                self._publish_command(ZERO)
        if self.phase == 'STOPPING':
            self._stop_tick(now)
        self.last_control_processing_ms = (perf_counter() - start) * 1000

    def publish_status(self):
        """Publish diagnostics without allowing NumPy types to kill the executor."""
        now = self._clock_ns()
        age_ms = ((monotonic() - self.prediction_received_mono) * 1000
                  if self.prediction_received_mono is not None else None)
        report = {
            'phase': self.phase, 'active': self.phase == 'ACTIVE', 'reason': self.reason,
            'pre_enable_failure': self._pre_enable_failure(now) if self.phase == 'IDLE' else None,
            'fresh': self._fresh(now), 'driver_enabled': self.driver_enabled,
            'driver_mode': self.driver_mode, 'driver_fresh': self._driver_fresh(now),
            'jacobian_ready': self._jacobian_ready(), 'samples': int(self.est.samples),
            'excitation_rank': int(self.est.rank), 'error_px': self.last_error_px,
            'joint_velocity_filtered': self.velocity.tolist(),
            'jacobian_residual_px': self.last_residual_px,
            'processing_ms': self.last_processing_ms,
            'control_processing_ms': self.last_control_processing_ms,
            'racket_pixels': self.latest.tolist() if self.latest is not None else None,
            'target_pixels': self.target.tolist() if self.target is not None else None,
            'jacobian': np.asarray(self.est.J).tolist(), 'loaded_calibration': self.loaded_calibration,
            'disable_accepted': self.disable_accepted, 'disable_error': self.disable_error,
            'max_publish_gap_ms': self.max_publish_gap_ms,
            'tracking_valid': self.tracking_valid, 'cam1_found': self.cam1_found,
            'cam2_found': self.cam2_found, 'tracking_error': self.last_tracking_error,
            'detection_failures': self.detection_failures,
            'interpolation_failures': self.interpolation_failures,
            'tracking_parse_failures': self.tracking_parse_failures,
            'consecutive_valid': self.consecutive_valid,
            'image_age_ms': ((now - self.last_image_time) / 1e6 if self.last_image_time is not None else None),
            'motion_image_age_limit_ms': self.motion_image_age * 1000,
            'prediction_accepted': self.prediction_accepted,
            'prediction_reason': self.prediction_reason,
            'prediction_age_ms': age_ms,
            'prediction_max_age_ms': self.prediction_max_age * 1000,
            'prediction_stamp_ns': self.prediction_stamp,
            'prediction_time_to_target_sec': self.prediction_times,
            'prediction_gate_failure': self._prediction_failure(),
            'armed': self.phase == 'ARMED',
            'armed_waiting_reason': self._active_failure(now) if self.phase == 'ARMED' else None,
            'valid_prediction_frames': self.valid_prediction_frames,
            'required_prediction_frames': self.required_prediction_frames,
            'accepted_target_updates': self.accepted_target_updates,
            'armed_timeout_sec': self.armed_timeout_sec,
        }
        try:
            self.status_pub.publish(String(data=json.dumps(json_safe(report), allow_nan=False)))
        except (TypeError, ValueError, OverflowError) as exc:
            # Diagnostics must never terminate the command-heartbeat executor.
            self.get_logger().error(f'Diagnostic serialization failed: {exc}')


def main():
    rclpy.init()
    node = None
    try:
        node = IBVSControlNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node.phase != 'IDLE':
                node._begin_stop('SHUTDOWN')
                node._publish_command(ZERO)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
```


## `/mpc_pkg/mpc_pkg/display_target_reach_node.py`
```python
"""Interactive stereo ROI selector and timestamped robot/IBVS experiment logger.

This node never commands motion. Robot telemetry is recorded independently of
image tracking so that the original timestamps remain available for alignment.
"""
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from cam_pkg.msg import SynchronizedImages

JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')


class TargetDisplay(Node):
    def __init__(self):
        super().__init__('display_target_reach_node')
        path = Path(self.declare_parameter(
            'config_path', '/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg = yaml.safe_load(path.read_text())
        self.root = Path(cfg['runtime']['output_root'])
        self.root.mkdir(parents=True, exist_ok=True)
        self.bridge = CvBridge()
        self.images = None
        self.target = None
        self.last_joint = None
        self.last_pose = None
        self.files = []
        self.diagnostics = self._writer('target_reach_diagnostics.csv', [
            'time_ns', 'active', 'fresh', 'cam1_u', 'cam1_v', 'cam2_u', 'cam2_v',
            'target_cam1_u', 'target_cam1_v', 'target_cam2_u', 'target_cam2_v',
            'error_px', 'jacobian_residual_px', 'processing_ms', 'samples',
            'excitation_rank', 'loaded_calibration'])
        self.joint_log = self._writer('joint_transition.csv',
            ['stamp_ns', 'receive_ns'] + [f'q{i+1}_rad' for i in range(6)] +
            [f'qd{i+1}_rad_s' for i in range(6)])
        self.pose_log = self._writer('ee_pose_transition.csv', [
            'stamp_ns', 'receive_ns', 'frame_id', 'x_m', 'y_m', 'z_m',
            'qw', 'qx', 'qy', 'qz'])
        self.pub = self.create_publisher(String, '/ibvs/manual_target', 10)
        self.create_subscription(SynchronizedImages, cfg['runtime']['input_topic'],
                                 self.on_image, qos_profile_sensor_data)
        self.create_subscription(String, '/ibvs/control_status', self.on_status, 10)
        self.create_subscription(JointState, '/q_robot', self.on_joint, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/robot_ee_pose', self.on_pose, 10)
        self.create_timer(0.1, self.gui_tick)
        self.get_logger().info('Press s to select both ROIs, q to close window; selection disables control')
        if not os.environ.get('DISPLAY'):
            self.get_logger().warning('DISPLAY unavailable; GUI cannot open; CSV logging continues')

    def _writer(self, name, fields):
        handle = (self.root / name).open('w', newline='')
        self.files.append(handle)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        return writer

    @staticmethod
    def _stamp(msg):
        return int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)

    def on_joint(self, msg):
        """Log all six UR joints in canonical order, not publisher array order."""
        if len(msg.position) != 6 or len(msg.name) != 6:
            return
        indices = {name: index for index, name in enumerate(msg.name)}
        if not all(name in indices for name in JOINTS):
            self.get_logger().warning('JointState lacks canonical UR joint names')
            return
        q = [float(msg.position[indices[name]]) for name in JOINTS]
        qd = ([float(msg.velocity[indices[name]]) for name in JOINTS]
              if len(msg.velocity) == 6 else [None] * 6)
        if not np.isfinite(q).all():
            return
        row = {'stamp_ns': self._stamp(msg), 'receive_ns': time.time_ns()}
        row.update({f'q{i+1}_rad': q[i] for i in range(6)})
        row.update({f'qd{i+1}_rad_s': qd[i] for i in range(6)})
        self.joint_log.writerow(row)
        self.last_joint = row

    def on_pose(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        values = [p.x, p.y, p.z, o.w, o.x, o.y, o.z]
        if not np.isfinite(values).all():
            return
        row = dict(zip(('x_m', 'y_m', 'z_m', 'qw', 'qx', 'qy', 'qz'), values))
        row.update(stamp_ns=self._stamp(msg), receive_ns=time.time_ns(),
                   frame_id=msg.header.frame_id)
        self.pose_log.writerow(row)
        self.last_pose = row

    def on_status(self, msg):
        """Persist image error, RLS residual and processing latency."""
        try:
            data = json.loads(msg.data)
            point = data.get('racket_pixels') or [None] * 4
            target = data.get('target_pixels') or [None] * 4
            if len(point) != 4 or len(target) != 4:
                raise ValueError('Expected four image coordinates')
            self.diagnostics.writerow({
                'time_ns': time.time_ns(), 'active': data.get('active'),
                'fresh': data.get('fresh'), 'cam1_u': point[0], 'cam1_v': point[1],
                'cam2_u': point[2], 'cam2_v': point[3],
                'target_cam1_u': target[0], 'target_cam1_v': target[1],
                'target_cam2_u': target[2], 'target_cam2_v': target[3],
                'error_px': data.get('error_px'),
                'jacobian_residual_px': data.get('jacobian_residual_px'),
                'processing_ms': data.get('processing_ms'),
                'samples': data.get('samples'),
                'excitation_rank': data.get('excitation_rank'),
                'loaded_calibration': data.get('loaded_calibration'),
            })
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            self.get_logger().warning(f'Diagnostic log error: {exc}')

    def on_image(self, msg):
        if msg.source != 'ximea':
            return
        try:
            self.images = [self.bridge.imgmsg_to_cv2(x, desired_encoding='bgr8')
                           for x in (msg.image1, msg.image2)]
        except Exception as exc:
            self.get_logger().warning(f'Image conversion: {exc}')

    def gui_tick(self):
        if self.images is None or not os.environ.get('DISPLAY'):
            return
        try:
            frames = [f.copy() for f in self.images]
            if self.target:
                for name, frame in zip(('cam1', 'cam2'), frames):
                    p = self.target[name]
                    cv2.drawMarker(frame, (round(p['x']), round(p['y'])),
                                   (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
            combined = np.hstack(frames)
            cv2.putText(combined, 's: select target ROIs | q: close', (12, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow('IBVS manual target', combined)
            key = cv2.waitKey(1) & 0xff
            if key == ord('s'):
                selected = {}
                for name, frame in zip(('cam1', 'cam2'), frames):
                    window = f'Select {name} target; ENTER confirms'
                    x, y, w, h = cv2.selectROI(window, frame, False, False)
                    cv2.destroyWindow(window)
                    if w <= 0 or h <= 0:
                        self.get_logger().warning('Target selection canceled')
                        return
                    selected[name] = {'x': x + w / 2, 'y': y + h / 2}
                self.target = selected
                self.pub.publish(String(data=json.dumps(selected)))
            elif key == ord('q'):
                cv2.destroyAllWindows()
                self.images = None
        except cv2.error as exc:
            self.get_logger().error(f'GUI error: {exc}')
            self.images = None

    def destroy_node(self):
        for handle in self.files:
            handle.flush()
            handle.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        return super().destroy_node()


def main():
    rclpy.init()
    node = TargetDisplay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
```

## `/mpc_pkg/launch/manual_target_reach.launch.py`
```python
#!/usr/bin/env python3
"""Launch stereo tracking, IBVS controller, and target display.

UR driver and learning controller are deliberately excluded. The IBVS node
starts IDLE and never enables the UR driver by itself.
"""
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = LaunchConfiguration('config_path')
    camera = LaunchConfiguration('camera_config')
    overwrite_calibration = LaunchConfiguration('overwrite_calibration')
    tracking_loss_grace_sec = LaunchConfiguration('tracking_loss_grace_sec')
    tracking_launch = str(Path('/workspace/src/mpc_pkg/launch/tracking.launch.py'))

    return LaunchDescription([
        DeclareLaunchArgument(
            'config_path',
            default_value='/workspace/src/mpc_pkg/config/ibvs.yaml',
        ),
        DeclareLaunchArgument(
            'camera_config',
            default_value='/workspace/src/cam_pkg/config/cam_publish_runtime.yaml',
        ),
        DeclareLaunchArgument(
            'overwrite_calibration',
            default_value='false',
            description='Skip loading existing Jacobian YAML so warmup can recalibrate and overwrite it.',
        ),
        DeclareLaunchArgument(
            'tracking_loss_grace_sec',
            default_value='-1.0',
            description='Override brief detection-loss grace window in seconds (<0 uses ibvs.yaml / 0.15s default).',
        ),
        LogInfo(msg='Manual IBVS starts disabled. Verify /ibvs/save_jacobian before warm-up.'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(tracking_launch),
            launch_arguments={'config_path': config, 'camera_config': camera}.items(),
        ),
        Node(
            package='mpc_pkg',
            executable='ibvs_control_node',
            name='ibvs_control_node',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'config_path': config,
                'overwrite_calibration': ParameterValue(overwrite_calibration, value_type=bool),
                'tracking_loss_grace_sec': ParameterValue(tracking_loss_grace_sec, value_type=float),
            }],
            respawn=False,
        ),
        Node(
            package='mpc_pkg',
            executable='display_target_reach_node',
            name='display_target_reach_node',
            output='screen',
            emulate_tty=True,
            parameters=[{'config_path': config}],
            respawn=False,
        ),
    ])
```

## `/mpc_pkg/launch/hit_ibvs.launch.py`
```python
#!/usr/bin/env python3
"""Stereo tracking + adaptive target + separate calibrated hit controller.

Does NOT start UR driver or enable speedJ. No motion on launch.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    config=LaunchConfiguration('config_path');camera=LaunchConfiguration('camera_config')
    return LaunchDescription([
        DeclareLaunchArgument('config_path',default_value='/workspace/src/mpc_pkg/config/ibvs.yaml'),
        DeclareLaunchArgument('camera_config',default_value='/workspace/src/cam_pkg/config/cam_publish_runtime.yaml'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource('/workspace/src/mpc_pkg/launch/tracking.launch.py'),
            launch_arguments={'config_path':config,'camera_config':camera}.items()),
        Node(package='mpc_pkg',executable='ibvs_hit_control_node',name='ibvs_hit_control_node',
             output='screen',parameters=[{'config_path':config,'overwrite_calibration':False}]),
    ])
```