"""Camera-selectable IBVS controller with timestamp-aligned online RLS.

IDLE learns only from observed, time-aligned joint/image displacement and
publishes no commands. PRE_ENABLE publishes zero commands. ACTIVE requires
explicit enable and all freshness/calibration gates. STOPPING publishes zeros
and asynchronously requests UR driver disable until confirmed.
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
from mpc_pkg.ibvs.online_jacobian_estimator import OnlineJacobianEstimator, CAMERAS, JOINTS
from mpc_pkg.ibvs.adaptive_camera import required_cameras, rows, parse_points, parse_targets, vector

NS = 1_000_000_000
ZERO = np.zeros(6)
POSITIONING = ('WARMUP', 'WARMUP_STOPPING', 'INITIALIZING', 'INITIAL_STOPPING')


def json_safe(value):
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


class IBVSControlNode(Node):
    def __init__(self):
        super().__init__('ibvs_control_node')
        config_path = Path(self.declare_parameter(
            'config_path', '/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg = yaml.safe_load(config_path.read_text())
        if not isinstance(cfg, dict):
            raise ValueError('Expected ibvs.yaml mapping')
        self.cfg = cfg['ibvs_control']
        self.warmup_cfg = cfg.get('warmup', {})
        self.required_cam_ibvs = self.cfg.get('required_cam_ibvs', 'both')
        if self.required_cam_ibvs not in ('both', 'either', 'cam1', 'cam2'):
            raise ValueError('Invalid required_cam_ibvs')
        self.calibration_path = Path(self.warmup_cfg.get(
            'jacobian_file', '/workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml'))
        self.overwrite_calibration = bool(self.declare_parameter('overwrite_calibration', False).value)
        self.est = self._new_estimator()
        self.controller = IBVSController(self.cfg['gain'], self.cfg['damping'],
                                         self.cfg['max_joint_velocity_rad_s'], self.cfg['tolerance_px'])
        safety = cfg.get('safety_filter', {})
        self.velocity_limit = self._limit(safety.get('maximum_joint_velocity', [0.1]*6))
        self.acceleration_limit = self._limit(safety.get('maximum_joint_acceleration', [0.5]*6))
        self.hz = float(self.cfg['control_hz'])
        self.data_age = float(self.cfg['max_data_age_sec'])
        self.motion_image_age = min(self.data_age, 0.20)
        self.motion_joint_age = min(self.data_age, 0.20)
        self.max_gap = float(self.cfg['max_pair_gap_sec'])
        self.joint_filter_hz = float(self.cfg['joint_velocity_lowpass_hz'])
        override = float(self.declare_parameter('tracking_loss_grace_sec', -1.0).value)
        grace = float(self.cfg.get('tracking_loss_grace_sec', 0.05)) if override < 0 else override
        self.tracking_loss_grace = min(grace, self.motion_image_age)
        self.valid_recovery_frames = max(2, int(self.cfg.get('valid_recovery_frames', 2)))
        self.max_alignment_error_ns = int(float(self.cfg.get('max_alignment_error_sec', 0.02)) * NS)
        if any(not math.isfinite(x) or x <= 0 for x in (
                self.hz, self.data_age, self.max_gap, self.joint_filter_hz)):
            raise ValueError('Invalid IBVS timing')

        self.phase = 'IDLE'
        self.reason = 'STARTUP'
        self.joints = deque(maxlen=3000)
        self.camera_previous = {}
        self.pending_calibration = deque(maxlen=100)
        self.valid_cameras = ()
        self.target_cameras = ()
        self.latest = None
        self.target = None
        self.last_tracking_stamp = None
        self.last_image_time = None
        self.last_joint_time = None
        self.tracking_valid = False
        self.tracking_invalid_since = None
        self.consecutive_valid = 0
        self.cam1_found = self.cam2_found = False
        self.detection_failures = 0
        self.interpolation_failures = 0
        self.tracking_parse_failures = 0
        self.alignment_failures = 0
        self.update_attempts = 0
        self.update_accepted = 0
        self.last_tracking_error = None
        self.last_alignment_error = None
        self.last_dq_norm = None
        self.last_residual_px = None
        self.last_processing_ms = None
        self.last_error_px = None
        self.last_control_processing_ms = None
        self.velocity = ZERO.copy()
        self.last_command = ZERO.copy()
        self.last_command_ns = None
        self.driver_enabled = False
        self.driver_mode = None
        self.last_driver_time = None
        self.last_mode_time = None
        self.loaded_calibration = False
        self.stop_started = None
        self.disable_future = None
        self.disable_last_request = -1e9
        self.disable_accepted = False
        self.disable_error = None
        self.last_publish_mono = None
        self.max_publish_gap_ms = 0.0

        self.pub = self.create_publisher(Float64MultiArray, '/robot_qdot_cmd', 10)
        self.status_pub = self.create_publisher(String, '/ibvs/control_status', 10)
        self.joint_sub = self.create_subscription(JointState, '/q_robot', self.on_joint, qos_profile_sensor_data)
        self.track_sub = self.create_subscription(String, cfg['runtime']['tracking_topic'],
                                                  self.on_tracking, qos_profile_sensor_data)
        self.target_sub = self.create_subscription(String, '/ibvs/manual_target', self.on_target, 10)
        self.driver_sub = self.create_subscription(Bool, '/ur_driver/enabled', self.on_driver, 10)
        self.mode_sub = self.create_subscription(String, '/ur_driver/motion_mode', self.on_mode, 10)
        self.disable_client = self.create_client(SetBool, '/ur_driver/set_enabled')
        self.active_srv = self.create_service(SetBool, '/ibvs/set_active', self.set_active)
        self.pre_srv = self.create_service(SetBool, '/ibvs/set_pre_enable', self.set_pre_enable)
        self.save_srv = self.create_service(Trigger, '/ibvs/save_jacobian', self.save_calibration)
        self.reset_srv = self.create_service(Trigger, '/ibvs/reset_calibration', self.reset_calibration)
        self.timer = self.create_timer(1/self.hz, self.tick)
        self.diagnostic_timer = self.create_timer(0.2, self.publish_status)
        if not self.overwrite_calibration and self.calibration_path.is_file():
            try:
                self.est.load_yaml(self.calibration_path)
                self.loaded_calibration = bool(self.est.loaded_cameras)
                self.get_logger().info(f'Loaded calibration: {sorted(self.est.loaded_cameras)}')
            except Exception as exc:
                self.est = self._new_estimator()
                self.get_logger().error(f'Calibration rejected: {exc}')
        self.get_logger().warning('IBVS IDLE; no motion commands')

    def _new_estimator(self):
        return OnlineJacobianEstimator(self.cfg['forgetting'], self.cfg['covariance'],
                                       self.cfg['min_joint_motion_rad'])

    @staticmethod
    def _limit(values):
        arr = np.asarray(values, dtype=float)
        if arr.shape != (6,) or not np.isfinite(arr).all() or np.any(arr <= 0):
            raise ValueError('Six positive finite joint limits required')
        return arr

    def _clock_ns(self):
        return self.get_clock().now().nanoseconds

    @staticmethod
    def _recent(stamp, now, seconds):
        return stamp is not None and 0 <= now - stamp < seconds * NS

    def _fresh(self, now):
        return (self._recent(self.last_joint_time, now, self.data_age)
                and self._recent(self.last_image_time, now, self.data_age))

    def _driver_fresh(self, now):
        return self._recent(self.last_driver_time, now, 1.0)

    def _valid_jacobian(self):
        return self.est.J.shape == (4, 6) and bool(np.isfinite(self.est.J).all())

    def _required_calibration_cameras(self):
        return CAMERAS if self.required_cam_ibvs in ('both', 'either') else (self.required_cam_ibvs,)

    def _calibration_ready(self):
        cameras = self._required_calibration_cameras()
        if self.required_cam_ibvs == 'either':
            return any(self.est.ready((cam,), self.cfg['min_samples'],
                                      self.cfg['min_excitation_rank']) for cam in cameras)
        return self.est.ready(cameras, self.cfg['min_samples'], self.cfg['min_excitation_rank'])

    def _control_cameras(self):
        common = tuple(cam for cam in CAMERAS
                       if cam in self.valid_cameras and cam in self.target_cameras)
        selected = required_cameras(self.required_cam_ibvs, common)
        return tuple(cam for cam in selected if self.est.ready(
            (cam,), self.cfg['min_samples'], self.cfg['min_excitation_rank'], self.loaded_calibration))

    def _jacobian_ready(self):
        cameras = self._control_cameras()
        if self.required_cam_ibvs == 'both':
            return len(cameras) == 2
        return bool(cameras)

    def on_driver(self, msg):
        self.driver_enabled = bool(msg.data)
        self.last_driver_time = self._clock_ns()
        if not self.driver_enabled and self.phase == 'ACTIVE':
            self._begin_stop('DRIVER_DISABLED')

    def on_mode(self, msg):
        self.driver_mode = msg.data
        self.last_mode_time = self._clock_ns()
        if msg.data in POSITIONING and self.phase in ('PRE_ENABLE', 'ACTIVE'):
            self._begin_stop('DRIVER_POSITIONING')

    def on_joint(self, msg):
        if len(msg.position) != 6:
            return
        if msg.name:
            if any(name not in msg.name for name in JOINTS):
                return
            indices = [msg.name.index(name) for name in JOINTS]
        else:
            indices = list(range(6))
        q = np.asarray([msg.position[i] for i in indices], dtype=float)
        stamp = int(msg.header.stamp.sec) * NS + int(msg.header.stamp.nanosec)
        if stamp <= 0 or not np.isfinite(q).all() or (self.joints and stamp <= self.joints[-1][0]):
            return
        if self.joints:
            old_t, old_q = self.joints[-1]
            dt = (stamp - old_t) / NS
            if 0 < dt < 0.1:
                alpha = 1 - math.exp(-2*math.pi*self.joint_filter_hz*dt)
                self.velocity += alpha*((q-old_q)/dt-self.velocity)
        self.joints.append((stamp, q))
        self.last_joint_time = self._clock_ns()
        self._drain_calibration_frames()

    def joint_at(self, stamp):
        for index in range(len(self.joints)-1, 0, -1):
            t0, q0 = self.joints[index-1]
            t1, q1 = self.joints[index]
            if t0 <= stamp <= t1 and t1 > t0:
                return q0+(q1-q0)*((stamp-t0)/(t1-t0))
        return None

    def _invalidate_tracking(self, reason):
        self.tracking_valid = False
        self.consecutive_valid = 0
        self.camera_previous.clear()
        self.valid_cameras = ()
        self.last_tracking_error = reason
        if self.tracking_invalid_since is None:
            self.tracking_invalid_since = monotonic()

    def _drain_calibration_frames(self):
        """Process image frames once a subsequent joint sample brackets them.

        Camera messages usually arrive after their timestamped joint state;
        immediate interpolation otherwise fails even with perfect tracking.
        """
        if self.phase != 'IDLE' or self.loaded_calibration:
            self.pending_calibration.clear()
            return
        while self.pending_calibration and self.joints:
            stamp, points = self.pending_calibration[0]
            if stamp > self.joints[-1][0]:
                break  # Wait for the next joint sample.
            self.pending_calibration.popleft()
            if stamp < self.joints[0][0]:
                self.interpolation_failures += 1
                self.last_alignment_error = 'IMAGE_BEFORE_JOINT_BUFFER'
                continue
            self._update_jacobian_online(stamp, points)

    def _update_jacobian_online(self, stamp, points):
        if self.loaded_calibration or self.phase != 'IDLE':
            self.camera_previous.clear()
            return
        q = self.joint_at(stamp)
        if q is None:
            self.interpolation_failures += 1
            self.last_alignment_error = 'NO_BRACKETING_JOINT_SAMPLES'
            self.camera_previous.clear()
            return
        # A new frame must be close to the joint sampling interval; interpolation
        # is never replaced by unbounded extrapolation.
        for camera, point in points.items():
            old = self.camera_previous.get(camera)
            if old is not None:
                old_stamp, old_q, old_point = old
                dt = (stamp-old_stamp)/NS
                if 0 < dt <= self.max_gap:
                    dq = q-old_q
                    ds = np.full(4, np.nan)
                    ds[rows((camera,))] = point-old_point
                    index = CAMERAS.index(camera)
                    self.last_dq_norm = float(np.linalg.norm(dq))
                    self.last_residual_px = float(np.linalg.norm(
                        point-old_point-self.est.J[2*index:2*index+2]@dq))
                    self.update_attempts += 1
                    if self.est.update(dq, ds, [cam == camera for cam in CAMERAS]):
                        self.update_accepted += 1
                else:
                    self.last_alignment_error = 'IMAGE_PAIR_GAP'
            self.camera_previous[camera] = (stamp, q.copy(), point.copy())
        for camera in CAMERAS:
            if camera not in points:
                self.camera_previous.pop(camera, None)

    def on_tracking(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = int(data['stamp_ns'])
            if stamp <= 0 or (self.last_tracking_stamp is not None and stamp <= self.last_tracking_stamp):
                return
            now = self._clock_ns()
            if not self._recent(stamp, now, self.motion_image_age):
                self._invalidate_tracking('CAMERA_STAMP_STALE_OR_CLOCK_MISMATCH')
                return
            points = parse_points(data, 'racket')
            self.last_tracking_stamp = stamp
            self.cam1_found = 'cam1' in points
            self.cam2_found = 'cam2' in points
            self.valid_cameras = tuple(cam for cam in CAMERAS if cam in points)
            self.last_processing_ms = max(float(data[cam].get('processing_ms', 0)) for cam in CAMERAS)
            if self.phase == 'IDLE' and not self.loaded_calibration:
                self.pending_calibration.append((stamp, {
                    cam: np.asarray(point, dtype=float).copy()
                    for cam, point in points.items()
                }))
                self._drain_calibration_frames()
            if not required_cameras(self.required_cam_ibvs, self.valid_cameras):
                self.detection_failures += 1
                self._invalidate_tracking('REQUIRED_CAMERA_MISSING')
                return
            self.latest = vector(points)
            self.last_image_time = now
            self.tracking_valid = True
            self.tracking_invalid_since = None
            self.consecutive_valid += 1
            self.last_tracking_error = None
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            self.tracking_parse_failures += 1
            self._invalidate_tracking(f'INVALID_TRACKING: {exc}')

    def on_target(self, msg):
        try:
            targets = parse_targets(json.loads(msg.data))
            if not required_cameras(self.required_cam_ibvs, targets):
                raise ValueError('Required target camera missing')
            if self.phase in ('PRE_ENABLE', 'ACTIVE'):
                self._begin_stop('TARGET_CHANGED')
            self.target = vector(targets)
            self.target_cameras = tuple(cam for cam in CAMERAS if cam in targets)
        except (ValueError, TypeError, KeyError) as exc:
            self.get_logger().error(f'Target rejected: {exc}')

    def _active_failure(self, now):
        if not self.driver_enabled:
            return 'DRIVER_DISABLED'
        if not self._driver_fresh(now):
            return 'DRIVER_HEARTBEAT_TIMEOUT'
        if self.driver_mode != 'VELOCITY' or not self._recent(self.last_mode_time, now, 1.0):
            return 'DRIVER_NOT_IN_VELOCITY_MODE'
        if not self._recent(self.last_joint_time, now, self.motion_joint_age):
            return 'JOINT_STATE_STALE'
        if not self._recent(self.last_image_time, now, self.motion_image_age):
            return 'TRACKING_STALE'
        if not self.tracking_valid or self.latest is None:
            return 'TRACKING_MISSING'
        if self.target is None:
            return 'TARGET_MISSING'
        if not self._jacobian_ready():
            return 'CAMERA_OR_JACOBIAN_UNAVAILABLE'
        return None

    def _begin_stop(self, reason):
        if self.phase == 'STOPPING':
            return
        self.reason = reason
        self.phase = 'STOPPING'
        self.last_command[:] = 0
        self.last_command_ns = None
        self.stop_started = monotonic()
        self.disable_accepted = False
        self.disable_error = None
        self.get_logger().warning(f'IBVS STOPPING: {reason}')
        self._request_disable()

    def _request_disable(self):
        if self.phase != 'STOPPING' or not self.disable_client.service_is_ready():
            return
        if self.disable_future is not None and not self.disable_future.done():
            return
        if monotonic()-self.disable_last_request < 0.5:
            return
        self.disable_last_request = monotonic()
        self.disable_future = self.disable_client.call_async(SetBool.Request(data=False))
        self.disable_future.add_done_callback(self._disable_done)

    def _disable_done(self, future):
        try:
            result = future.result()
            self.disable_accepted = bool(result.success)
            if not result.success:
                self.disable_error = result.message
        except Exception as exc:
            self.disable_error = str(exc)

    def _stop_tick(self, now):
        self._publish_command(ZERO)
        if (self.driver_mode == 'DISABLED' and not self.driver_enabled
                and self._driver_fresh(now) and self._recent(self.last_mode_time, now, 1.0)):
            self.phase = 'IDLE'
            self.get_logger().info(f'IBVS stopped: {self.reason}')
            return
        self._request_disable()
        if self.stop_started is not None and monotonic()-self.stop_started > 2:
            self.get_logger().error('Driver disable unconfirmed; check UR driver')
            self.stop_started = monotonic()

    def set_pre_enable(self, request, response):
        if not request.data:
            if self.phase != 'IDLE':
                self._begin_stop('PRE_ENABLE_CANCELED')
            response.success, response.message = True, self.phase
            return response
        now = self._clock_ns()
        ready = (self.phase == 'IDLE' and not self.driver_enabled
                 and self.driver_mode == 'DISABLED' and self._driver_fresh(now)
                 and self._recent(self.last_mode_time, now, 1.0)
                 and self._fresh(now) and self.tracking_valid
                 and self.target is not None and self._jacobian_ready())
        response.success = bool(ready)
        if ready:
            self.phase = 'PRE_ENABLE'
            self.reason = 'PRE_ENABLE_REQUESTED'
            self.last_command[:] = 0
            self.last_command_ns = None
        response.message = 'PRE_ENABLE: zero heartbeat' if ready else 'Not ready: driver, tracking, target or Jacobian'
        return response

    def set_active(self, request, response):
        if not request.data:
            if self.phase != 'IDLE':
                self._begin_stop('MANUAL_DEACTIVATION')
            response.success, response.message = True, self.phase
            return response
        failure = self._active_failure(self._clock_ns())
        ready = (self.phase == 'PRE_ENABLE' and failure is None
                 and self.consecutive_valid >= self.valid_recovery_frames)
        response.success = bool(ready)
        if ready:
            self.phase = 'ACTIVE'
            self.reason = 'ACTIVATED'
            self.last_command[:] = 0
            self.last_command_ns = self._clock_ns()
        response.message = 'ACTIVE' if ready else f'Activation rejected: {self.phase}, {failure}'
        return response

    def save_calibration(self, request, response):
        if self.phase != 'IDLE':
            response.success, response.message = False, 'IBVS must be IDLE before saving'
            return response
        if self.loaded_calibration:
            response.success, response.message = False, 'Loaded calibration is frozen; reset first'
            return response
        if not self._calibration_ready():
            response.success = False
            response.message = (f'Insufficient calibration: camera_samples={self.est.camera_samples.tolist()}, '
                                f'camera_ranks={self.est.camera_ranks}, required={self.required_cam_ibvs}; '
                                f'interpolation_failures={self.interpolation_failures}, '
                                f'updates={self.update_accepted}/{self.update_attempts}')
            return response
        try:
            self.est.save_yaml(self.calibration_path, {
                'initial_joints_rad': self.warmup_cfg.get('initial_joints_rad'),
                'required_cam_ibvs': self.required_cam_ibvs,
            })
            self.est.load_yaml(self.calibration_path)
            self.loaded_calibration = True
            response.success, response.message = True, str(self.calibration_path)
        except Exception as exc:
            response.success, response.message = False, str(exc)
        return response

    def reset_calibration(self, request, response):
        if self.phase != 'IDLE':
            response.success, response.message = False, 'IBVS must be IDLE to reset'
            return response
        self.est = self._new_estimator()
        self.loaded_calibration = False
        self.camera_previous.clear()
        self.pending_calibration.clear()
        self.last_residual_px = None
        response.success, response.message = True, 'Calibration reset; collect new samples'
        return response

    def _publish_command(self, command):
        command = np.asarray(command, dtype=float)
        if command.shape != (6,) or not np.isfinite(command).all():
            raise ValueError('Invalid velocity command')
        self.pub.publish(Float64MultiArray(data=command.tolist()))
        now = monotonic()
        if self.last_publish_mono is not None:
            self.max_publish_gap_ms = max(self.max_publish_gap_ms,
                                          (now-self.last_publish_mono)*1000)
        self.last_publish_mono = now

    def _hold_zero(self, now):
        self._publish_command(ZERO)
        self.last_command[:] = 0
        self.last_command_ns = now

    def tick(self):
        started = perf_counter()
        now = self._clock_ns()
        self.last_error_px = None
        if self.phase == 'ACTIVE':
            failure = self._active_failure(now)
            if failure:
                if failure == 'TRACKING_MISSING' and self.tracking_invalid_since is not None \
                        and monotonic()-self.tracking_invalid_since < self.tracking_loss_grace:
                    self._hold_zero(now)
                else:
                    self._begin_stop(failure)
            elif self.consecutive_valid < self.valid_recovery_frames:
                self._hold_zero(now)
            else:
                try:
                    cameras = self._control_cameras()
                    if not cameras or (self.required_cam_ibvs == 'both' and len(cameras) != 2):
                        raise ValueError('No calibrated common camera')
                    selected = rows(cameras)
                    cmd, error, reached = self.controller.compute(
                        self.latest[selected], self.target[selected], self.est.J[selected, :])
                    self.last_error_px = float(error) if error is not None else None
                    cmd = np.asarray(cmd, dtype=float)
                    if cmd.shape != (6,) or not np.isfinite(cmd).all():
                        raise ValueError('Invalid IBVS output')
                    if reached:
                        self._begin_stop('TARGET_REACHED')
                    else:
                        cmd = np.clip(cmd, -self.velocity_limit, self.velocity_limit)
                        if self.last_command_ns is not None:
                            dt = min(max((now-self.last_command_ns)/NS, 0), 0.1)
                            delta = self.acceleration_limit*dt
                            cmd = np.clip(cmd, self.last_command-delta, self.last_command+delta)
                        self.last_command = cmd.copy()
                        self.last_command_ns = now
                        self._publish_command(cmd)
                except Exception as exc:
                    self._begin_stop(f'CONTROL_ERROR: {exc}')
        elif self.phase == 'PRE_ENABLE':
            if self.driver_mode in POSITIONING:
                self._begin_stop('DRIVER_POSITIONING')
            else:
                self._hold_zero(now)
        if self.phase == 'STOPPING':
            self._stop_tick(now)
        self.last_control_processing_ms = (perf_counter()-started)*1000

    def publish_status(self):
        now = self._clock_ns()
        report = {
            'phase': self.phase, 'active': self.phase == 'ACTIVE', 'reason': self.reason,
            'fresh': self._fresh(now), 'driver_enabled': self.driver_enabled,
            'driver_mode': self.driver_mode, 'driver_fresh': self._driver_fresh(now),
            'jacobian_ready': self._jacobian_ready(), 'required_cam_ibvs': self.required_cam_ibvs,
            'valid_cameras': list(self.valid_cameras), 'target_cameras': list(self.target_cameras),
            'camera_samples': self.est.camera_samples.tolist(), 'camera_ranks': self.est.camera_ranks,
            'samples': self.est.samples, 'excitation_rank': self.est.rank,
            'update_attempts': self.update_attempts, 'update_accepted': self.update_accepted,
            'pending_calibration_frames': len(self.pending_calibration),
            'alignment_failures': self.alignment_failures,
            'last_alignment_error': self.last_alignment_error, 'last_dq_norm': self.last_dq_norm,
            'error_px': self.last_error_px, 'joint_velocity_filtered': self.velocity.tolist(),
            'jacobian_residual_px': self.last_residual_px,
            'processing_ms': self.last_processing_ms,
            'control_processing_ms': self.last_control_processing_ms,
            'racket_pixels': self.latest, 'target_pixels': self.target,
            'jacobian': self.est.J, 'loaded_calibration': self.loaded_calibration,
            'disable_accepted': self.disable_accepted, 'disable_error': self.disable_error,
            'max_publish_gap_ms': self.max_publish_gap_ms,
            'tracking_valid': self.tracking_valid, 'cam1_found': self.cam1_found,
            'cam2_found': self.cam2_found, 'tracking_error': self.last_tracking_error,
            'detection_failures': self.detection_failures,
            'interpolation_failures': self.interpolation_failures,
            'tracking_parse_failures': self.tracking_parse_failures,
            'consecutive_valid': self.consecutive_valid,
            'image_age_ms': (now-self.last_image_time)/1e6 if self.last_image_time is not None else None,
            'motion_image_age_limit_ms': self.motion_image_age*1000,
        }
        try:
            self.status_pub.publish(String(data=json.dumps(json_safe(report), allow_nan=False)))
        except (TypeError, ValueError, OverflowError) as exc:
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
