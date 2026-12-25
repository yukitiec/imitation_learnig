"""Predict stereo ball flight and publish time-gated diagnostic targets.

Publishing /ibvs/manual_target is gated by explicit /ibvs/adaptive_target_enabled.
A target is not an authorization to move the robot. Both cameras must predict
an approaching ball reaching their respective selected image targets within
the configured time interval. Time is estimated from timestamped ball motion,
not from a curve fit alone; control_hz is a fallback for invalid timestamps.
"""
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import SetBool

from mpc_pkg.ibvs.trajectory_prediction import FlightPredictor
from mpc_pkg.ibvs.adjust_target import closest_point


CAMERAS = ('cam1', 'cam2')


class AdaptiveTargetNode(Node):
    def __init__(self):
        super().__init__('adaptive_target_node')
        path = Path(self.declare_parameter(
            'config_path', '/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg = yaml.safe_load(path.read_text())
        tc = cfg.get('adaptive_target', {})
        self.control_hz = float(cfg['ibvs_control']['control_hz'])
        self.time_min = float(tc.get('time_min_to_target', 0.05))
        self.time_max = float(tc.get('time_max_to_target', 2.0))
        self.max_age = float(tc.get('max_tracking_age_sec', 0.15))
        self.min_downward = float(tc.get('min_downward_velocity_px_s', 0.0))
        if (not all(math.isfinite(x) for x in (self.control_hz, self.time_min,
                self.time_max, self.max_age, self.min_downward)) or
                self.control_hz <= 0 or self.max_age <= 0 or
                self.time_min <= 0 or self.time_max <= self.time_min or self.min_downward < 0):
            raise ValueError('Invalid adaptive target timing or downward-speed limits')

        self.predictors = {
            cam: FlightPredictor(tc.get('trajectory_prediction', 'parabolic'),
                                 tc.get('num_parabolic', 10)) for cam in CAMERAS
        }
        # Recent positions are used only for time-to-target estimation.
        self.history = {cam: deque(maxlen=8) for cam in CAMERAS}
        self.enabled = False
        self.last_stamp = None
        self.pub = self.create_publisher(String, '/ibvs/adaptive_prediction', 10)
        self.target_pub = self.create_publisher(String, '/ibvs/manual_target', 10)
        self.sub = self.create_subscription(
            String, cfg['runtime']['tracking_topic'], self.on_tracking,
            qos_profile_sensor_data)
        self.enable_srv = self.create_service(
            SetBool, '/ibvs/adaptive_target_enabled', self.set_enabled)
        self.get_logger().info('Adaptive prediction available; target publication disabled')

    def set_enabled(self, request, response):
        self.enabled = bool(request.data)
        response.success = True
        response.message = 'Adaptive target publication ' + (
            'enabled' if self.enabled else 'disabled')
        return response

    def _estimate_arrival(self, cam, stamp, current, target):
        """Estimate forward time from recent measured pixel velocity.

        A curve describes geometry, not traversal speed. Project the target
        displacement onto the measured velocity and reject targets off the
        current direction or too far from the linear motion prediction.
        """
        samples = list(self.history[cam])
        if len(samples) < 3:
            return None, 'insufficient_velocity_samples'
        times = np.asarray([s[0] for s in samples], dtype=np.float64)
        points = np.stack([s[1] for s in samples])
        seconds = (times - times[-1]) * 1e-9
        if np.ptp(seconds) < 1e-4:
            # Only if timestamps are unusable, estimate from configured rate.
            seconds = (np.arange(len(samples)) - len(samples) + 1) / self.control_hz
        design = np.column_stack((seconds, np.ones_like(seconds)))
        velocity = np.linalg.lstsq(design, points, rcond=None)[0][0]
        if not np.isfinite(velocity).all():
            return None, 'invalid_velocity'
        if velocity[1] <= self.min_downward:
            return None, 'ball_not_descending'
        speed2 = float(velocity @ velocity)
        if speed2 < 1e-6:
            return None, 'ball_too_slow'
        delta = np.asarray(target, float) - np.asarray(current, float)
        time_sec = float(delta @ velocity / speed2)
        if not self.time_min <= time_sec <= self.time_max:
            return time_sec, 'arrival_outside_window'
        # Reject points requiring substantial motion perpendicular to the
        # measured velocity. This is a local approximation, not exact impact time.
        miss = float(np.linalg.norm(delta - velocity * time_sec))
        tolerance = max(12.0, 0.15 * float(np.linalg.norm(delta)))
        if miss > tolerance:
            return time_sec, 'target_not_on_forward_motion'
        return time_sec, 'accepted'

    def on_tracking(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = int(data['stamp_ns'])
            if stamp <= 0 or (self.last_stamp is not None and stamp <= self.last_stamp):
                return
            self.last_stamp = stamp
            output = {'stamp_ns': stamp, 'frame_index': data.get('frame_index'),
                      'enabled': self.enabled, 'time_min_to_target': self.time_min,
                      'time_max_to_target': self.time_max, 'cameras': {}}
            targets = {}
            for cam in CAMERAS:
                ball, racket = data[cam]['ball'], data[cam]['racket']
                predictor = self.predictors[cam]
                current = None
                if ball.get('found') and ball.get('x') is not None and ball.get('y') is not None:
                    current = np.asarray([ball['x'], ball['y']], dtype=float)
                    if np.isfinite(current).all():
                        predictor.add(stamp, *current)
                        self.history[cam].append((stamp, current))
                    else:
                        current = None
                if current is None:
                    predictor.clear()
                    self.history[cam].clear()
                fit = predictor.fit()
                target = None
                if fit and racket.get('found') and racket.get('x') is not None and racket.get('y') is not None:
                    target = closest_point(fit, [racket['x'], racket['y']])
                arrival, reason = (self._estimate_arrival(cam, stamp, current, target)
                                   if current is not None and target is not None
                                   else (None, 'missing_ball_racket_or_fit'))
                accepted = reason == 'accepted'
                output['cameras'][cam] = {
                    'model': fit, 'target': target, 'racket_found': bool(racket.get('found')),
                    'time_to_target_sec': arrival, 'target_accepted': accepted,
                    'rejection_reason': None if accepted else reason,
                }
                if accepted:
                    targets[cam] = {'x': float(target[0]), 'y': float(target[1])}
            self.pub.publish(String(data=json.dumps(output, allow_nan=False)))
            # Both camera targets must pass the time gate on the same pair.
            if self.enabled and len(targets) == len(CAMERAS):
                self.target_pub.publish(String(data=json.dumps(targets, allow_nan=False)))
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
            self.get_logger().warning(f'Adaptive prediction rejected frame: {exc}')


def main():
    rclpy.init()
    node = AdaptiveTargetNode()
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
