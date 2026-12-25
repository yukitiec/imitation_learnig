"""ROS2 synchronized XIMEA pair tracker with two persistent camera workers."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import cv2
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
        path=Path(self.declare_parameter('config_path','/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg=yaml.safe_load(path.read_text());self.rt=cfg['runtime'];self.bridge=CvBridge()
        self.trackers=[CameraTracker(cfg,'cam1',path.parent),CameraTracker(cfg,'cam2',path.parent)]
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='ibvs_cam')
        self.lock=threading.Lock();self.busy=False;self.dropped=0
        self.pub=self.create_publisher(String,self.rt['tracking_topic'],QoSProfile(depth=2,reliability=ReliabilityPolicy.BEST_EFFORT))
        self.sub=self.create_subscription(SynchronizedImages,self.rt['input_topic'],self.callback,qos_profile_sensor_data)
        self.get_logger().info('IBVS tracking: two workers, best effort, no robot commands')
    def callback(self,msg):
        if self.rt.get('require_ximea',True) and msg.source!='ximea':return
        with self.lock:
            if self.busy:
                self.dropped+=1;return
            self.busy=True
        try:
            # Convert before scheduling; each camera has independent state.
            frames=[self.bridge.imgmsg_to_cv2(x,desired_encoding='bgr8') for x in (msg.image1,msg.image2)]
            stamp=int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nanosec)
            idx=int(msg.frame_index)
            f1=self.pool.submit(self.trackers[0].process,frames[0])
            f2=self.pool.submit(self.trackers[1].process,frames[1])
            # Wait in callback to preserve temporal ordering of tracker state.
            results=[f1.result(),f2.result()]
            payload={'stamp_ns':stamp,'frame_index':idx,'source':msg.source,
                     'sync_error_sec':float(msg.synchronization_error_sec),
                     'dropped_busy':self.dropped,'cam1':results[0],'cam2':results[1]}
            self.pub.publish(String(data=json.dumps(payload,allow_nan=False)))
        except Exception as exc:self.get_logger().error(f'Tracking error: {exc}')
        finally:
            with self.lock:self.busy=False
    def destroy_node(self):
        self.pool.shutdown(wait=True)
        return super().destroy_node()

def main():
    rclpy.init();node=TrackingNode()
    try:rclpy.spin(node)
    finally:node.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()
