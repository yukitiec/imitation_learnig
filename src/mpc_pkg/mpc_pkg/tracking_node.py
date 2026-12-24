"""ROS2 synchronized XIMEA pair tracker with two persistent camera workers.

The ROS callback only enqueues the newest pair. Processing and publication run
in a background thread; shutdown never waits inside a subscription callback.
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

class TrackingNode(Node):
    def __init__(self):
        super().__init__('ibvs_tracking_node')
        path=Path(self.declare_parameter('config_path','/workspace/src/mpc_pkg/config/ibvs.yaml').value)
        cfg=yaml.safe_load(path.read_text());self.rt=cfg['runtime'];self.bridge=CvBridge()
        # Each camera has its own ArUcoDetector and ZNCC state; YAML is shared.
        self.trackers=[CameraTracker(cfg,'cam1',path.parent),CameraTracker(cfg,'cam2',path.parent)]
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='ibvs_cam')
        self.cv=threading.Condition();self.pending=None;self.stopping=False;self.dropped=0
        self.pub=self.create_publisher(String,self.rt['tracking_topic'],QoSProfile(depth=2,reliability=ReliabilityPolicy.BEST_EFFORT))
        self.sub=self.create_subscription(SynchronizedImages,self.rt['input_topic'],self.callback,qos_profile_sensor_data)
        self.worker=threading.Thread(target=self._loop,name='ibvs_pair_worker',daemon=True)
        self.worker.start()
        self.get_logger().info('IBVS tracking: two workers, latest-pair queue, no robot commands')
    def callback(self,msg):
        if self.rt.get('require_ximea',True) and msg.source!='ximea':return
        with self.cv:
            if self.stopping:return
            if self.pending is not None:self.dropped+=1
            self.pending=msg
            self.cv.notify()
    def _loop(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.stopping or self.pending is not None)
                if self.stopping:return
                msg=self.pending;self.pending=None
                dropped=self.dropped
            try:
                frames=[self.bridge.imgmsg_to_cv2(x,desired_encoding='bgr8') for x in (msg.image1,msg.image2)]
                stamp=int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nanosec)
                futures=[self.pool.submit(t.process,f) for t,f in zip(self.trackers,frames)]
                results=[future.result() for future in futures]
                with self.cv:
                    if self.stopping:return
                payload={'stamp_ns':stamp,'frame_index':int(msg.frame_index),'source':msg.source,
                    'sync_error_sec':float(msg.synchronization_error_sec),
                    'dropped_busy':dropped,'cam1':results[0],'cam2':results[1]}
                self.pub.publish(String(data=json.dumps(payload,allow_nan=False)))
            except Exception as exc:
                if not self.stopping:self.get_logger().error(f'Tracking error: {exc}')
    def destroy_node(self):
        with self.cv:
            self.stopping=True;self.pending=None;self.cv.notify_all()
        self.worker.join()  # allow in-flight camera processing to finish
        self.pool.shutdown(wait=True,cancel_futures=True)
        return super().destroy_node()

def main():
    rclpy.init();node=None
    try:
        node=TrackingNode();rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
