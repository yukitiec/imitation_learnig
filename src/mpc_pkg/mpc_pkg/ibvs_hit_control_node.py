"""Dual-camera hitting IBVS with prediction-gated motion and UR-driver stop handoff.

IDLE sends no commands. PRE_ENABLE sends zero velocity until explicitly
activated. ACTIVE sends bounded IBVS commands only with a fresh, accepted,
matching stereo flight prediction. STOPPING sends zeros and asynchronously
requests driver disable, then waits for DISABLED.
Never bypass the UR driver's own command watchdog or safety stop.

Prediction is authoritative: /ibvs/manual_target remains subscribed for
compatibility/diagnostics, but cannot authorize motion or replace a validated
prediction. This avoids a stale target surviving prediction rejection.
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
        self.est = OnlineJacobianEstimator(self.cfg['forgetting'],
                                           self.cfg['covariance'],
                                           self.cfg['min_joint_motion_rad'])
        self.controller = IBVSController(self.cfg['gain'], self.cfg['damping'],
                                         self.cfg['max_joint_velocity_rad_s'],
                                         self.cfg['tolerance_px'])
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

        # A target is usable only while the prediction is fresh and accepted.
        # Require at least two updates per second at this default 0.15 s age.
        self.prediction_max_age = float(ac.get('max_tracking_age_sec', 0.15))
        self.prediction_max_age = min(self.prediction_max_age, 0.20)
        # Permit small cross-node delivery lag, never a different flight history.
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
        self.previous = None
        self.latest = None
        self.target = None
        self.manual_target = None
        self.tracking_valid = False
        self.tracking_invalid_since = None
        self.consecutive_valid = 0
        self.cam1_found = self.cam2_found = False
        self.detection_failures = 0
        self.interpolation_failures = 0
        self.tracking_parse_failures = 0
        self.last_tracking_error = None
        self.driver_enabled = False
        self.driver_mode = None
        self.last_driver_time = self.last_mode_time = None
        self.last_joint_time = self.last_image_time = None
        self.last_tracking_stamp = None
        self.velocity = ZERO.copy()
        self.last_command = ZERO.copy()
        self.last_command_ns = None
        self.last_error_px = None
        self.last_residual_px = self.last_processing_ms = None
        self.last_control_processing_ms = None
        self.loaded_calibration = False
        self.stop_started = None
        self.disable_future = None
        self.disable_last_request = -1e9
        self.disable_accepted = False
        self.disable_error = None
        self.last_publish_mono = None
        self.max_publish_gap_ms = 0.0

        self.prediction_stamp = None
        self.prediction_received_mono = None
        self.prediction_accepted = False
        self.prediction_reason = 'NO_PREDICTION'
        self.prediction_times = {}
        self.prediction_target = None
        self.prediction_enabled = False

        self.pub = self.create_publisher(Float64MultiArray, '/robot_qdot_cmd', 10)
        # Separate status topic avoids confusing manual and hitting controllers.
        self.status_pub = self.create_publisher(String, '/ibvs_hit/control_status', 10)
        self.joint_sub = self.create_subscription(JointState, '/q_robot', self.on_joint, qos_profile_sensor_data)
        self.track_sub = self.create_subscription(String, cfg['runtime']['tracking_topic'], self.on_tracking, qos_profile_sensor_data)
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
        self.get_logger().warning('Hitting IBVS IDLE; prediction gate and explicit PRE_ENABLE required')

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
        return (self._recent(self.last_joint_time, now, self.data_age)
                and self._recent(self.last_image_time, now, self.data_age))

    def _driver_fresh(self, now):
        return self._recent(self.last_driver_time, now, 1.0)

    def _valid_jacobian(self):
        j = np.asarray(self.est.J, dtype=float)
        return j.shape == (4, 6) and np.isfinite(j).all()

    def _jacobian_ready(self):
        return self.loaded_calibration and self._valid_jacobian()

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
        # Keep the last valid feature only for diagnostics, never for motion.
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
                    dq, ds = q - old_q, s - old_s
                    self.last_residual_px = float(np.linalg.norm(ds - self.est.J @ dq))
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
        """Validate each synchronized prediction, rejecting both cameras together.

        The producer publishes diagnostics on every frame, even when it does
        not publish a manual target. That negative evidence must invalidate
        any previously accepted target immediately.
        """
        received = monotonic()
        try:
            data = json.loads(msg.data)
            stamp = int(data['stamp_ns'])
            # Ignore duplicate or reordered packets without invalidating a newer fit.
            if stamp <= 0 or (self.prediction_stamp is not None and stamp <= self.prediction_stamp):
                return
            self.prediction_stamp = stamp
            self.prediction_received_mono = received
            self.prediction_accepted = False
            self.prediction_target = None
            self.target = None
            self.prediction_times = {}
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
            self.target = self.prediction_target.copy()
            self.prediction_accepted = True
            self.prediction_reason = 'ACCEPTED'
        except (ValueError, TypeError, KeyError, IndexError) as exc:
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
                (self.last_tracking_stamp - self.prediction_stamp) * 1e-9 >
                self.prediction_tracking_lag_sec):
            return 'PREDICTION_NOT_CURRENT_TRACKING_FRAME'
        return None

    def _active_failure(self, now):
        # Prediction validity is independent of the generic tracking freshness.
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
        if not self._jacobian_ready():
            return 'JACOBIAN_INVALID'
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
        now = self._clock_ns()
        ready = (self.phase == 'IDLE' and not self.driver_enabled and
                 self.driver_mode == 'DISABLED' and self._driver_fresh(now) and
                 self._recent(self.last_mode_time, now, 1.0) and self._fresh(now) and
                 self.tracking_valid and self.consecutive_valid >= self.valid_recovery_frames and
                 self._jacobian_ready() and self._prediction_failure() is None)
        response.success = bool(ready)
        if ready:
            self.phase = 'PRE_ENABLE'
            self.reason = 'PRE_ENABLE_REQUESTED'
            self.last_command[:] = 0
            self.last_command_ns = None
        response.message = ('PRE_ENABLE: zero heartbeat' if ready else
                            'Not ready: disabled driver, stereo tracking, loaded Jacobian or fresh accepted prediction')
        return response

    def set_active(self, request, response):
        if not request.data:
            if self.phase != 'IDLE':
                self._begin_stop('MANUAL_DEACTIVATION')
            response.success, response.message = True, self.phase
            return response
        now = self._clock_ns()
        failure = self._active_failure(now)
        if failure is None and not self.tracking_valid:
            failure = 'STEREO_DETECTION_LOST'
        if failure is None and self.consecutive_valid < self.valid_recovery_frames:
            failure = 'TRACKING_RECOVERY_PENDING'
        ready = self.phase == 'PRE_ENABLE' and failure is None
        response.success = bool(ready)
        if ready:
            self.phase = 'ACTIVE'
            self.reason = 'ACTIVATED'
            self.last_command[:] = 0
            self.last_command_ns = now
        response.message = 'ACTIVE' if ready else f'Activation rejected: phase={self.phase}, reason={failure}'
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
            self.max_publish_gap_ms = max(self.max_publish_gap_ms,
                                          (now - self.last_publish_mono) * 1000)
        self.last_publish_mono = now

    def tick(self):
        start = perf_counter()
        now = self._clock_ns()
        self.last_error_px = None
        if self.phase == 'ACTIVE':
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
            if self.driver_mode in ('WARMUP', 'WARMUP_STOPPING'):
                self._begin_stop('DRIVER_WARMUP')
            else:
                # Keep driver fresh with zero commands; never move before ACTIVE.
                self._publish_command(ZERO)
        if self.phase == 'STOPPING':
            self._stop_tick(now)
        self.last_control_processing_ms = (perf_counter() - start) * 1000

    def publish_status(self):
        now = self._clock_ns()
        age_ms = ((monotonic() - self.prediction_received_mono) * 1000
                  if self.prediction_received_mono is not None else None)
        report = {
            'phase': self.phase, 'active': self.phase == 'ACTIVE', 'reason': self.reason,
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
            'jacobian': np.asarray(self.est.J).tolist(),
            'loaded_calibration': self.loaded_calibration,
            'disable_accepted': self.disable_accepted, 'disable_error': self.disable_error,
            'max_publish_gap_ms': self.max_publish_gap_ms,
            'tracking_valid': self.tracking_valid, 'cam1_found': self.cam1_found,
            'cam2_found': self.cam2_found, 'tracking_error': self.last_tracking_error,
            'detection_failures': self.detection_failures,
            'interpolation_failures': self.interpolation_failures,
            'tracking_parse_failures': self.tracking_parse_failures,
            'consecutive_valid': self.consecutive_valid,
            'image_age_ms': ((now - self.last_image_time) / 1e6
                             if self.last_image_time is not None else None),
            'motion_image_age_limit_ms': self.motion_image_age * 1000,
            'prediction_accepted': self.prediction_accepted,
            'prediction_reason': self.prediction_reason,
            'prediction_age_ms': age_ms,
            'prediction_max_age_ms': self.prediction_max_age * 1000,
            'prediction_stamp_ns': self.prediction_stamp,
            'prediction_time_to_target_sec': self.prediction_times,
            'prediction_gate_failure': self._prediction_failure(),
        }
        self.status_pub.publish(String(data=json.dumps(report, allow_nan=False)))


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
