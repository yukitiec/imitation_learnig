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
from time import perf_counter, monotonic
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
from mpc_pkg.ibvs.adaptive_camera import required_cameras, rows, parse_points, parse_targets, vector
CAMERAS = ('cam1', 'cam2')

def json_safe(value):
    """Convert diagnostic NumPy scalars and nonfinite values to strict JSON."""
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
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value

class IBVSControlNode(Node):

    def __init__(self):
        super().__init__('ibvs_control_node')
        path = Path(self.declare_parameter('config_path', '/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg = yaml.safe_load(path.read_text())
        if not isinstance(cfg, dict):
            raise ValueError('IBVS configuration must be a YAML mapping')
        self.cfg = cfg['ibvs_control']
        self.required_cam_ibvs = self.cfg.get('required_cam_ibvs', 'both')
        required_cameras(self.required_cam_ibvs, ('cam1', 'cam2'))
        self.warmup_cfg = cfg.get('warmup', {})
        safety = cfg.get('safety_filter', {})
        self.calibration_path = Path(self.warmup_cfg.get('jacobian_file', '/workspace/outputs/ibvs_runtime/calibrated_jacobian.yaml'))
        self.est = OnlineJacobianEstimator(self.cfg['forgetting'], self.cfg['covariance'], self.cfg['min_joint_motion_rad'])
        self.controller = IBVSController(self.cfg['gain'], self.cfg['damping'], self.cfg['max_joint_velocity_rad_s'], self.cfg['tolerance_px'])
        self.velocity_limit = self._limit(safety.get('maximum_joint_velocity', [0.1] * 6), 'velocity')
        self.acceleration_limit = self._limit(safety.get('maximum_joint_acceleration', [0.5] * 6), 'acceleration')
        self.hz = float(self.cfg['control_hz'])
        self.data_age = float(self.cfg['max_data_age_sec'])
        self.motion_image_age = min(self.data_age, 0.2)
        self.motion_joint_age = min(self.data_age, 0.2)
        self.tracking_loss_grace = 0.05
        self.valid_recovery_frames = 2
        self.max_gap = float(self.cfg['max_pair_gap_sec'])
        self.joint_filter_hz = float(self.cfg['joint_velocity_lowpass_hz'])
        if any((not math.isfinite(x) or x <= 0 for x in (self.hz, self.data_age, self.max_gap, self.joint_filter_hz))):
            raise ValueError('Invalid positive control frequency or timing parameter')
        self.phase = 'IDLE'
        self.reason = 'STARTUP'
        self.joints = deque(maxlen=3000)
        self.camera_previous = {}
        self.valid_cameras = ()
        self.target_cameras = ()
        self.last_tracking_stamp = None
        self.last_error_px = None
        self.last_control_processing_ms = None
        self.previous = None
        self.latest = None
        self.target = None
        self.tracking_valid = False
        self.tracking_invalid_since = None
        self.consecutive_valid = 0
        self.cam1_found = False
        self.cam2_found = False
        self.detection_failures = 0
        self.interpolation_failures = 0
        self.tracking_parse_failures = 0
        self.last_tracking_error = None
        self.driver_enabled = False
        self.driver_mode = None
        self.last_driver_time = None
        self.last_mode_time = None
        self.last_joint_time = None
        self.last_image_time = None
        self.velocity = np.zeros(6)
        self.last_command = np.zeros(6)
        self.last_command_ns = None
        self.last_residual_px = None
        self.last_processing_ms = None
        self.loaded_calibration = False
        self.stop_started = None
        self.disable_future = None
        self.disable_last_request = -1000000000.0
        self.disable_accepted = False
        self.disable_error = None
        self.last_publish_mono = None
        self.max_publish_gap_ms = 0.0
        self.pub = self.create_publisher(Float64MultiArray, '/robot_qdot_cmd', 10)
        self.status_pub = self.create_publisher(String, '/ibvs/control_status', 10)
        self.joint_sub = self.create_subscription(JointState, '/q_robot', self.on_joint, qos_profile_sensor_data)
        self.track_sub = self.create_subscription(String, cfg['runtime']['tracking_topic'], self.on_tracking, qos_profile_sensor_data)
        self.target_sub = self.create_subscription(String, '/ibvs/manual_target', self.on_target, 10)
        self.driver_sub = self.create_subscription(Bool, '/ur_driver/enabled', self.on_driver, 10)
        self.mode_sub = self.create_subscription(String, '/ur_driver/motion_mode', self.on_mode, 10)
        self.disable_client = self.create_client(SetBool, '/ur_driver/set_enabled')
        self.active_srv = self.create_service(SetBool, '/ibvs/set_active', self.set_active)
        self.pre_srv = self.create_service(SetBool, '/ibvs/set_pre_enable', self.set_pre_enable)
        self.save_srv = self.create_service(Trigger, '/ibvs/save_jacobian', self.save_calibration)
        self.timer = self.create_timer(1.0 / self.hz, self.tick)
        self.diagnostic_timer = self.create_timer(0.2, self.publish_status)
        if self.calibration_path.is_file():
            try:
                self.est.load_yaml(self.calibration_path)
                if not self._valid_jacobian():
                    raise ValueError('Invalid loaded Jacobian shape or values')
                self.loaded_calibration = True
                self.get_logger().info(f'Loaded Jacobian: {self.calibration_path}')
            except Exception as exc:
                self.loaded_calibration = False
                self.get_logger().error(f'Calibration rejected: {exc}')
        self.get_logger().warn('IBVS IDLE; no velocity commands until PRE_ENABLE')

    @staticmethod
    def _limit(value, name):
        arr = np.asarray(value, dtype=float)
        if arr.shape != (6,) or not np.isfinite(arr).all() or np.any(arr <= 0):
            raise ValueError(f'{name} limits require six positive finite values')
        return arr

    def _clock_ns(self):
        return self.get_clock().now().nanoseconds

    def _recent(self, stamp, now, max_age):
        return stamp is not None and 0 <= now - stamp < max_age * 1000000000.0

    def _fresh(self, now):
        return self._recent(self.last_joint_time, now, self.data_age) and self._recent(self.last_image_time, now, self.data_age)

    def _driver_fresh(self, now):
        return self._recent(self.last_driver_time, now, 1.0)

    def _valid_jacobian(self):
        j = np.asarray(self.est.J, dtype=float)
        return j.shape == (4, 6) and np.isfinite(j).all()

    def _calibration_ready(self):
        minimum_samples = int(self.cfg['min_samples'])
        minimum_rank = int(self.cfg['min_excitation_rank'])
        if self.required_cam_ibvs == 'either':
            return any(self.est.ready((cam,), minimum_samples, minimum_rank, False)
                       for cam in CAMERAS)
        cameras = CAMERAS if self.required_cam_ibvs == 'both' else (self.required_cam_ibvs,)
        return self.est.ready(cameras, minimum_samples, minimum_rank, False)


    def _jacobian_ready(self):
        if not self._valid_jacobian():
            return False
        available = tuple(cam for cam in CAMERAS if cam in self.valid_cameras)
        cameras = required_cameras(self.required_cam_ibvs, available)
        if not cameras:
            return False
        count = int(self.cfg['min_samples'])
        rank = int(self.cfg['min_excitation_rank'])
        if self.required_cam_ibvs == 'either':
            return any(self.est.ready((cam,), count, rank, self.loaded_calibration)
                       for cam in cameras)
        return self.est.ready(cameras, count, rank, self.loaded_calibration)


    def on_driver(self, msg):
        self.driver_enabled = bool(msg.data)
        self.last_driver_time = self._clock_ns()
        if not self.driver_enabled and self.phase == 'ACTIVE':
            self._begin_stop('DRIVER_DISABLED')

    def on_mode(self, msg):
        self.driver_mode = msg.data
        self.last_mode_time = self._clock_ns()
        if msg.data in ('WARMUP', 'WARMUP_STOPPING') and self.phase in ('PRE_ENABLE', 'ACTIVE'):
            self._begin_stop('DRIVER_WARMUP')

    def on_joint(self, msg):
        if len(msg.position) != 6:
            return
        stamp = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        q = np.asarray(msg.position, dtype=float)
        if stamp <= 0 or not np.isfinite(q).all() or (self.joints and stamp <= self.joints[-1][0]):
            return
        if self.joints:
            dt = (stamp - self.joints[-1][0]) * 1e-09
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
        self.tracking_valid = False
        self.consecutive_valid = 0
        self.previous = None
        self.last_tracking_error = reason
        if self.tracking_invalid_since is None:
            self.tracking_invalid_since = monotonic()

    def _update_jacobian_online(self, stamp, points):
        q = self.joint_at(stamp)
        if q is None:
            self.interpolation_failures += 1
            self.camera_previous.clear()
            return
        for cam, point in points.items():
            old = self.camera_previous.get(cam)
            if old is not None:
                old_t, old_q, old_p = old
                dt = (stamp - old_t) * 1e-09
                if 0 < dt <= self.max_gap:
                    dq = q - old_q
                    ds = np.full(4, np.nan)
                    ds[rows((cam,))] = point - old_p
                    i = CAMERAS.index(cam)
                    self.last_residual_px = float(np.linalg.norm(point - old_p - self.est.J[2 * i:2 * i + 2] @ dq))
                    if not self.loaded_calibration and self.phase == 'IDLE':
                        self.est.update(dq, ds, [c == cam for c in CAMERAS])
            self.camera_previous[cam] = (stamp, q.copy(), point.copy())
        for cam in CAMERAS:
            if cam not in points:
                self.camera_previous.pop(cam, None)

    def on_tracking(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = int(data['stamp_ns'])
            if stamp <= 0 or (self.last_tracking_stamp is not None and stamp <= self.last_tracking_stamp):
                return
            self.last_tracking_stamp = stamp
            points = parse_points(data, 'racket')
            self.cam1_found = 'cam1' in points
            self.cam2_found = 'cam2' in points
            self.valid_cameras = tuple(points)
            selected = required_cameras(self.required_cam_ibvs, self.valid_cameras)
            self.last_processing_ms = max((float(data[c].get('processing_ms', 0)) for c in CAMERAS))
            self._update_jacobian_online(stamp, points)
            if not selected:
                self.detection_failures += 1
                self._invalidate_tracking('REQUIRED_CAMERA_MISSING')
                return
            self.latest = vector(points)
            self.last_image_time = self._clock_ns()
            self.tracking_valid = True
            self.tracking_invalid_since = None
            self.consecutive_valid += 1
            self.last_tracking_error = None
        except (ValueError, KeyError, TypeError, IndexError) as exc:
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
            self.target_cameras = tuple(targets)
        except (ValueError, KeyError, TypeError) as exc:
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
            return 'STEREO_TRACKING_AGE_EXCEEDED'
        if self.latest is None:
            return 'STEREO_TRACKING_MISSING'
        if self.target is None:
            return 'TARGET_MISSING'
        if not self._jacobian_ready():
            return 'JACOBIAN_INVALID'
        if not required_cameras(self.required_cam_ibvs, set(self.valid_cameras) & set(self.target_cameras)):
            return 'CAMERA_TARGET_UNAVAILABLE'
        return None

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
        self.get_logger().warn(f'IBVS STOPPING: {reason}')
        self._request_disable()

    def _request_disable(self):
        if self.phase != 'STOPPING' or not self.disable_client.service_is_ready():
            return
        if self.disable_future is not None and (not self.disable_future.done()):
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
        self._publish_command(np.zeros(6))
        if self.driver_mode == 'DISABLED' and (not self.driver_enabled) and (self._recent(self.last_mode_time, now, 1.0) and self._driver_fresh(now)):
            self.phase = 'IDLE'
            self.get_logger().info(f'IBVS stopped; driver DISABLED: {self.reason}')
            return
        self._request_disable()
        if self.stop_started is not None and monotonic() - self.stop_started > 2.0:
            self.get_logger().error('Driver disable unconfirmed; check UR driver and emergency stop')
            self.stop_started = monotonic()

    def set_pre_enable(self, request, response):
        if not request.data:
            if self.phase != 'IDLE':
                self._begin_stop('PRE_ENABLE_CANCELED')
            response.success, response.message = (True, self.phase)
            return response
        now = self._clock_ns()
        ready = self.phase == 'IDLE' and (not self.driver_enabled) and (self.driver_mode == 'DISABLED') and self._driver_fresh(now) and self._recent(self.last_mode_time, now, 1.0) and self._fresh(now) and (self.target is not None) and (self.latest is not None) and self._jacobian_ready()
        response.success = bool(ready)
        if ready:
            self.phase = 'PRE_ENABLE'
            self.reason = 'PRE_ENABLE_REQUESTED'
            self.last_command[:] = 0
            self.last_command_ns = None
        response.message = 'PRE_ENABLE: zero heartbeat' if ready else 'Not ready: disabled driver, fresh data, target, or Jacobian'
        return response

    def set_active(self, request, response):
        if not request.data:
            if self.phase != 'IDLE':
                self._begin_stop('MANUAL_DEACTIVATION')
            response.success, response.message = (True, self.phase)
            return response
        now = self._clock_ns()
        failure = self._active_failure(now)
        ready = self.phase == 'PRE_ENABLE' and failure is None and self.tracking_valid and (self.consecutive_valid >= self.valid_recovery_frames)
        response.success = bool(ready)
        if ready:
            self.phase = 'ACTIVE'
            self.reason = 'ACTIVATED'
            self.last_command[:] = 0
            self.last_command_ns = now
        response.message = 'ACTIVE' if ready else f'Activation rejected: phase={self.phase}, reason={failure}'
        return response

    def save_calibration(self, request, response):
        if self.phase != 'IDLE':
            response.success = False
            response.message = 'IBVS must be IDLE before saving'
            return response
        counts = self.est.camera_samples.tolist()
        ranks = self.est.camera_ranks
        if not self._calibration_ready():
            response.success = False
            response.message = (f'Insufficient calibration: camera_samples={counts}, '
                                f'camera_ranks={ranks}, required={self.required_cam_ibvs}')
            return response
        try:
            self.est.save_yaml(self.calibration_path, {
                'initial_joints_rad': self.warmup_cfg.get('initial_joints_rad'),
                'required_cam_ibvs': self.required_cam_ibvs,
            })
            self.est.load_yaml(self.calibration_path)
            self.loaded_calibration = True
            response.success = True
            response.message = str(self.calibration_path)
        except Exception as exc:
            self.loaded_calibration = False
            response.success = False
            response.message = str(exc)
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
        if self.phase == 'ACTIVE':
            failure = self._active_failure(now)
            if failure is None and (not self.tracking_valid):
                failure = 'STEREO_DETECTION_LOST'
            if failure:
                if failure == 'STEREO_DETECTION_LOST' and self.tracking_invalid_since is not None and (monotonic() - self.tracking_invalid_since < self.tracking_loss_grace):
                    self._publish_command(np.zeros(6))
                    self.last_command[:] = 0
                    self.last_command_ns = now
                else:
                    self._begin_stop(failure)
            elif self.consecutive_valid < self.valid_recovery_frames:
                self._publish_command(np.zeros(6))
                self.last_command[:] = 0
                self.last_command_ns = now
            else:
                try:
                    cameras = required_cameras(self.required_cam_ibvs, set(self.valid_cameras) & set(self.target_cameras))
                    if not cameras:
                        raise ValueError('No common valid camera/target')
                    selected_rows = rows(cameras)
                    cmd, error, reached = self.controller.compute(self.latest[selected_rows], self.target[selected_rows], self.est.J[selected_rows, :])
                    self.last_error_px = float(error) if error is not None else None
                    cmd = np.asarray(cmd, dtype=float)
                    if cmd.shape != (6,) or not np.isfinite(cmd).all():
                        raise ValueError('Invalid IBVS command')
                    if reached:
                        self._begin_stop('TARGET_REACHED')
                    else:
                        cmd = np.clip(cmd, -self.velocity_limit, self.velocity_limit)
                        if self.last_command_ns is not None:
                            dt = min(max((now - self.last_command_ns) * 1e-09, 0.0), 0.1)
                            delta = self.acceleration_limit * dt
                            cmd = np.clip(cmd, self.last_command - delta, self.last_command + delta)
                        self.last_command = cmd.copy()
                        self.last_command_ns = now
                        self._publish_command(cmd)
                except Exception as exc:
                    self._begin_stop(f'CONTROL_ERROR: {exc}')
        if self.phase == 'PRE_ENABLE':
            if self.driver_mode in ('WARMUP', 'WARMUP_STOPPING'):
                self._begin_stop('DRIVER_WARMUP')
            else:
                self._publish_command(np.zeros(6))
        if self.phase == 'STOPPING':
            self._stop_tick(now)
        self.last_control_processing_ms = (perf_counter() - start) * 1000

    def publish_status(self):
        now = self._clock_ns()
        report = {'phase': self.phase, 'active': self.phase == 'ACTIVE', 'reason': self.reason, 'fresh': self._fresh(now), 'driver_enabled': self.driver_enabled, 'driver_mode': self.driver_mode, 'driver_fresh': self._driver_fresh(now), 'jacobian_ready': self._jacobian_ready(), 'required_cam_ibvs': self.required_cam_ibvs, 'valid_cameras': list(self.valid_cameras), 'camera_samples': self.est.camera_samples.tolist(), 'camera_ranks': self.est.camera_ranks, 'samples': int(self.est.samples), 'excitation_rank': int(self.est.rank), 'error_px': self.last_error_px, 'joint_velocity_filtered': self.velocity.tolist(), 'jacobian_residual_px': self.last_residual_px, 'processing_ms': self.last_processing_ms, 'control_processing_ms': getattr(self, 'last_control_processing_ms', None), 'racket_pixels': [float(x) if np.isfinite(x) else None for x in self.latest] if self.latest is not None else None, 'target_pixels': [float(x) if np.isfinite(x) else None for x in self.target] if self.target is not None else None, 'jacobian': np.asarray(self.est.J).tolist(), 'loaded_calibration': self.loaded_calibration, 'disable_accepted': self.disable_accepted, 'disable_error': self.disable_error, 'max_publish_gap_ms': self.max_publish_gap_ms, 'tracking_valid': self.tracking_valid, 'cam1_found': self.cam1_found, 'cam2_found': self.cam2_found, 'tracking_error': self.last_tracking_error, 'detection_failures': self.detection_failures, 'interpolation_failures': self.interpolation_failures, 'tracking_parse_failures': self.tracking_parse_failures, 'consecutive_valid': self.consecutive_valid, 'image_age_ms': (now - self.last_image_time) / 1000000.0 if self.last_image_time else None, 'motion_image_age_limit_ms': self.motion_image_age * 1000}
        self.status_pub.publish(String(data=json.dumps(json_safe(report), allow_nan=False)))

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
                node._publish_command(np.zeros(6))
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
if __name__ == '__main__':
    main()
