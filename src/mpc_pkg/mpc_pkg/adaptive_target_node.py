"""Multi-track image-space flight prediction with fail-closed target publication.

One predictor per MOT track per camera. Select the shortest valid arrival time
strictly above time_min_to_target. This node never commands robot motion.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import SetBool

from mpc_pkg.ibvs.trajectory_prediction import MultiTrackPredictor
from mpc_pkg.ibvs.adjust_target import closest_point

CAMERAS = ('cam1', 'cam2')


def json_safe(value):
    """Convert diagnostic NumPy values to strict JSON-compatible values."""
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
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int)):
        return value
    raise TypeError(f'Unsupported JSON value: {type(value).__name__}')


def finite_point(x, y):
    """Return a finite pixel vector or None."""
    if x is None or y is None:
        return None
    try:
        point = np.asarray([x, y], dtype=float)
    except (TypeError, ValueError):
        return None
    return point if point.shape == (2,) and bool(np.isfinite(point).all()) else None


class AdaptiveTargetNode(Node):
    def __init__(self):
        super().__init__('adaptive_target_node')
        config_path = Path(self.declare_parameter(
            'config_path', '/workspace/src/mpc_pkg/config/ibvs.yaml'
        ).value)
        config = yaml.safe_load(config_path.read_text())
        target_cfg = config.get('adaptive_target', {})

        self.control_hz = float(config['ibvs_control']['control_hz'])
        self.required = str(config['ibvs_control'].get('required_cam_ibvs', 'both'))
        self.time_min = float(target_cfg.get('time_min_to_target', 0.05))
        self.time_max = float(target_cfg.get('time_max_to_target', 1.0))
        self.max_age = float(target_cfg.get('max_tracking_age_sec', 0.15))
        self.min_downward = float(target_cfg.get('min_downward_velocity_px_s', 0.0))
        self.max_fit_rmse = float(target_cfg.get('max_fit_rmse_px', 25.0))
        self.min_samples = int(target_cfg.get('min_fit_samples', 4))
        self.max_tracks = int(target_cfg.get('max_tracks', 20))
        self.max_missing_frames = int(target_cfg.get('max_missing_frames', 3))
        self.max_arrival_miss_px = float(target_cfg.get('max_arrival_miss_px', 12.0))

        if self.required not in ('both', 'either', 'cam1', 'cam2'):
            raise ValueError('Invalid required_cam_ibvs')
        numeric = (self.control_hz, self.time_min, self.time_max, self.max_age,
                   self.min_downward, self.max_fit_rmse, self.max_arrival_miss_px)
        if (not all(math.isfinite(x) for x in numeric)
                or not 0 < self.time_min < self.time_max
                or self.control_hz <= 0 or self.max_age <= 0
                or self.min_downward < 0 or self.max_fit_rmse <= 0
                or self.max_arrival_miss_px <= 0 or self.min_samples < 4
                or self.max_tracks < 1 or self.max_missing_frames < 0):
            raise ValueError('Invalid adaptive_target configuration')

        self.predictors = {
            camera: MultiTrackPredictor(
                target_cfg.get('trajectory_prediction', 'parabolic'),
                int(target_cfg.get('num_parabolic', 6)),
                max_tracks=self.max_tracks,
                max_missing_frames=self.max_missing_frames,
                max_gap_sec=self.max_age,
            ) for camera in CAMERAS
        }
        self.enabled = False
        self.last_stamp = None
        self.pub = self.create_publisher(String, '/ibvs/adaptive_prediction', 10)
        self.target_pub = self.create_publisher(String, '/ibvs/manual_target', 10)
        self.sub = self.create_subscription(
            String, config['runtime']['tracking_topic'], self.on_tracking,
            qos_profile_sensor_data,
        )
        self.enable_srv = self.create_service(
            SetBool, '/ibvs/adaptive_target_enabled', self.set_enabled,
        )
        self.get_logger().info('Multi-track prediction ready; target publication disabled')

    def set_enabled(self, request, response):
        self.enabled = bool(request.data)
        response.success = True
        response.message = 'enabled' if self.enabled else 'disabled'
        return response

    def _arrival(self, history, current, target):
        """Estimate time using measured image velocity, not curve geometry alone."""
        if len(history) < 3:
            return None, 'insufficient_velocity_samples'
        times = np.asarray([item[0] for item in history], dtype=np.float64)
        positions = np.stack([item[1] for item in history])
        seconds = (times - times[-1]) * 1e-9
        if np.ptp(seconds) < 1e-4:
            return None, 'invalid_timestamps'
        design = np.column_stack([seconds, np.ones(len(seconds))])
        velocity = np.linalg.lstsq(design, positions, rcond=None)[0][0]
        if not bool(np.isfinite(velocity).all()):
            return None, 'invalid_velocity'
        if velocity[1] <= self.min_downward:
            return None, 'ball_not_descending'
        speed_squared = float(velocity @ velocity)
        if speed_squared < 1e-6:
            return None, 'ball_too_slow'
        displacement = np.asarray(target, dtype=float) - current
        arrival = float(displacement @ velocity / speed_squared)
        if not math.isfinite(arrival) or not self.time_min < arrival <= self.time_max:
            return arrival if math.isfinite(arrival) else None, 'arrival_outside_window'
        miss = float(np.linalg.norm(displacement - velocity * arrival))
        tolerance = max(self.max_arrival_miss_px, 0.15 * float(np.linalg.norm(displacement)))
        if miss > tolerance:
            return arrival, 'target_not_on_forward_motion'
        return arrival, 'accepted'

    @staticmethod
    def _fit_error(model):
        """Parabolic vertical RMSE in pixels; None for unsupported models."""
        if not model or model.get('kind') != 'parabolic':
            return None
        points = np.asarray(model.get('points', []), dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
            return None
        origin = np.asarray(model['origin'], dtype=float)
        scale = np.asarray(model['scale'], dtype=float)
        a, b, c = model['coefficients']
        x = (points[:, 0] - origin[0]) / scale[0]
        predicted_y = (a * x * x + b * x + c) * scale[1] + origin[1]
        result = float(np.sqrt(np.mean((predicted_y - points[:, 1]) ** 2)))
        return result if math.isfinite(result) else None

    def _camera_prediction(self, camera, data, stamp):
        info = data[camera]
        racket = info['racket']
        racket_point = finite_point(racket.get('x'), racket.get('y')) if racket.get('found') else None
        racket_valid = racket_point is not None

        tracks = info.get('tracks')
        if tracks is None:
            ball = info.get('ball', {})
            point = finite_point(ball.get('x'), ball.get('y')) if ball.get('found') else None
            tracks = ([{'track_id': int(ball.get('track_id') or 0),
                        'x': float(point[0]), 'y': float(point[1]),
                        'confirmed': True, 'misses': 0}]
                      if point is not None else [])

        manager = self.predictors[camera]
        seen = manager.update(stamp, tracks)
        candidates = []
        for track_id in sorted(seen):
            model = manager.fit(track_id)
            history = manager.history[track_id]
            current = history[-1][1]
            rmse = self._fit_error(model)
            target = closest_point(model, racket_point) if model and racket_valid else None
            target_point = finite_point(*target) if target is not None else None

            if model is None or model['samples'] < self.min_samples:
                arrival, reason = None, 'insufficient_fit_samples'
            elif model.get('kind') == 'parabolic' and rmse is None:
                arrival, reason = None, 'invalid_fit_residual'
            elif rmse is not None and rmse > self.max_fit_rmse:
                arrival, reason = None, 'fit_residual_exceeded'
            elif target_point is None:
                arrival, reason = None, 'missing_racket_or_target'
            else:
                arrival, reason = self._arrival(history, current, target_point)

            accepted = bool(reason == 'accepted')
            candidates.append({
                'track_id': int(track_id),
                'model': model,
                'target': target_point.tolist() if target_point is not None else None,
                'fit_rmse_px': rmse,
                'time_to_target_sec': arrival,
                'target_accepted': accepted,
                'rejection_reason': None if accepted else reason,
            })

        valid = [candidate for candidate in candidates if candidate['target_accepted']]
        best = min(valid, key=lambda candidate: (
            candidate['time_to_target_sec'], candidate['track_id'])) if valid else None
        return {
            'tracks': candidates,
            'selected_track_id': best['track_id'] if best else None,
            'model': best['model'] if best else None,
            'target': best['target'] if best else None,
            'target_accepted': bool(best),
            'time_to_target_sec': best['time_to_target_sec'] if best else None,
            'racket_found': bool(racket_valid),
            'rejection_reason': None if best else 'no_valid_track',
        }

    def on_tracking(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = int(data['stamp_ns'])
            if stamp <= 0 or (self.last_stamp is not None and stamp <= self.last_stamp):
                return
            self.last_stamp = stamp
            output = {
                'stamp_ns': stamp,
                'frame_index': data.get('frame_index'),
                'enabled': bool(self.enabled),
                'required_cam_ibvs': self.required,
                'cameras': {},
            }
            targets = {}
            for camera in CAMERAS:
                prediction = self._camera_prediction(camera, data, stamp)
                output['cameras'][camera] = prediction
                if prediction['target_accepted']:
                    x, y = prediction['target']
                    targets[camera] = {'x': float(x), 'y': float(y)}

            # Diagnostics are published even when no target is valid.
            self.pub.publish(String(data=json.dumps(json_safe(output), allow_nan=False)))

            permitted = {
                'both': len(targets) == 2,
                'either': bool(targets),
                'cam1': 'cam1' in targets,
                'cam2': 'cam2' in targets,
            }[self.required]
            if self.enabled and permitted:
                selected = (targets if self.required in ('both', 'either')
                            else {self.required: targets[self.required]})
                self.target_pub.publish(String(data=json.dumps(json_safe(selected), allow_nan=False)))
        except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
            self.get_logger().warning(f'Adaptive prediction rejected: {exc}')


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
