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
