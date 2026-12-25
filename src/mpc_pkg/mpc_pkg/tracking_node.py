"""ROS2 synchronized XIMEA pair tracker with two persistent camera workers.

The first synchronized pair initializes missing per-camera ball search ROIs.
Existing CSV entries are reused; ROI selection is never silently replaced
by full-frame ball template matching. No robot commands are published.
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from cv_bridge import CvBridge
from cam_pkg.msg import SynchronizedImages
import yaml

from mpc_pkg.ibvs.runtime_core import CameraTracker
from mpc_pkg.ibvs.search_roi import select_roi


class TrackingNode(Node):
    def __init__(self):
        super().__init__('ibvs_tracking_node')
        path = Path(self.declare_parameter(
            'config_path', '/workspace/src/mpc_pkg/config/ibvs.yaml'
        ).value)
        cfg = yaml.safe_load(path.read_text())
        self.rt = cfg['runtime']
        self.bridge = CvBridge()

        # Each camera has its own ArUco detector, ZNCC state and search ROI.
        self.trackers = [
            CameraTracker(cfg, 'cam1', path.parent),
            CameraTracker(cfg, 'cam2', path.parent),
        ]
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='ibvs_cam')
        self.lock = threading.Lock()
        self.busy = False
        self.dropped = 0
        self.roi_error_reported = False

        self.pub = self.create_publisher(
            String, self.rt['tracking_topic'],
            QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.sub = self.create_subscription(
            SynchronizedImages, self.rt['input_topic'],
            self.callback, qos_profile_sensor_data,
        )
        self.get_logger().info(
            'IBVS tracking: two workers, best effort, per-camera ball ROI, '
            'no robot commands'
        )
        for tracker in self.trackers:
            if tracker.roi is not None:
                self.get_logger().info(
                    f'{tracker.camera}: loaded ball search ROI {tracker.roi} '
                    f'from {tracker.roi_path}'
                )
            else:
                self.get_logger().warn(
                    f'{tracker.camera}: no saved ball search ROI in '
                    f'{tracker.roi_path}; selection required on first image'
                )

    def _ensure_rois(self, frames):
        """Select only missing ROIs, in camera order, before any tracking.

        cv2.selectROI is interactive and blocks this callback until completed.
        This is intentional during initialization, never during normal tracking.
        A cancelled selection or unavailable GUI must not trigger full-frame
        template matching. The already-saved camera ROI remains intact.
        """
        for tracker, frame in zip(self.trackers, frames):
            if tracker.roi is not None:
                continue
            self.get_logger().warn(
                f'Select BALL search ROI for {tracker.camera}, then press Enter/Space. '
                'Pressing Esc cancels initialization.'
            )
            roi = select_roi(frame, tracker.camera, tracker.roi_path)
            tracker.set_roi(roi)
            self.get_logger().info(
                f'{tracker.camera}: saved ball search ROI '
                f'(top,left,width,height)={roi} to {tracker.roi_path}'
            )
        return all(tracker.roi is not None for tracker in self.trackers)

    def callback(self, msg):
        if self.rt.get('require_ximea', True) and msg.source != 'ximea':
            return
        with self.lock:
            if self.busy:
                self.dropped += 1
                return
            self.busy = True
        try:
            # Convert before scheduling; each camera has independent state.
            frames = [
                self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
                for image in (msg.image1, msg.image2)
            ]
            if not self._ensure_rois(frames):
                return

            stamp = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
            idx = int(msg.frame_index)
            f1 = self.pool.submit(self.trackers[0].process, frames[0])
            f2 = self.pool.submit(self.trackers[1].process, frames[1])
            # Wait in callback to preserve temporal ordering of tracker state.
            results = [f1.result(), f2.result()]
            payload = {
                'stamp_ns': stamp,
                'frame_index': idx,
                'source': msg.source,
                'sync_error_sec': float(msg.synchronization_error_sec),
                'dropped_busy': self.dropped,
                'cam1': results[0],
                'cam2': results[1],
            }
            self.pub.publish(String(data=json.dumps(payload, allow_nan=False)))
        except Exception as exc:
            # Do not silently fall back to holistic matching if ROI selection fails.
            if any(tracker.roi is None for tracker in self.trackers):
                if not self.roi_error_reported:
                    self.get_logger().error(
                        f'ROI initialization failed: {exc}. Tracking will not '
                        'start until both ROIs are saved. Check Docker DISPLAY '
                        'and OpenCV HighGUI or pre-create search_roi.csv.'
                    )
                    self.roi_error_reported = True
            else:
                self.get_logger().error(f'Tracking error: {exc}')
        finally:
            with self.lock:
                self.busy = False

    def destroy_node(self):
        self.pool.shutdown(wait=True)
        return super().destroy_node()


def main():
    rclpy.init()
    node = None
    try:
        node = TrackingNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
