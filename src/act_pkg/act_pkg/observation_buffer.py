"""ROS sensor buffer with optional DIS optical-flow images.

The DIS baseline is exactly `baseline_frames` earlier synchronized camera
pairs. Until that history exists, inference is blocked rather than supplied
invented zero-flow observations.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from threading import RLock
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import JointState
from cam_pkg.msg import SynchronizedImages
from .optflow import DISConfig, DISProcessor

@dataclass(frozen=True)
class ObservationSnapshot:
    stamp_ns:int
    state:np.ndarray
    left_rgb:np.ndarray
    right_rgb:np.ndarray
    ee_pose:np.ndarray|None=None
    ee_twist:np.ndarray|None=None
    force_torque:np.ndarray|None=None
    image_age_sec:float=0.
    state_age_sec:float=0.
    left_flow:np.ndarray|None=None
    right_flow:np.ndarray|None=None

class ObservationBuffer:
    """Latest-state, synchronized-camera buffer; no force sensor required."""
    def __init__(self,node,*,image_size,maximum_image_age_sec,maximum_state_age_sec,
                 use_ee_pose=False,use_ee_twist=False,use_ft=False,
                 image_processing_method='none',dis_config=None,callback_group=None):
        if use_ee_pose or use_ee_twist or use_ft:
            raise ValueError('Baseline ACT runtime supports only 6D q_robot; use Touch buffer for auxiliary sensors')
        self._node=node;self._bridge=CvBridge();self._lock=RLock()
        self._width,self._height=map(int,image_size)
        if min(self._width,self._height)<=0:raise ValueError('Invalid image_size')
        self._image_age=float(maximum_image_age_sec);self._state_age=float(maximum_state_age_sec)
        if min(self._image_age,self._state_age)<=0:raise ValueError('Invalid age limits')
        if image_processing_method not in ('none','dis'):raise ValueError('image_processing_method must be none/dis')
        self._mode=image_processing_method
        self._dis=dis_config or DISConfig(enabled=image_processing_method=='dis')
        self._history=deque(maxlen=self._dis.baseline_frames+1)
        self._processors=(DISProcessor(self._dis),DISProcessor(self._dis)) if self._mode=='dis' else ()
        self._images=None;self._state=None
        qos=rclpy.qos.qos_profile_sensor_data
        self._subscriptions=[
            node.create_subscription(SynchronizedImages,'/camera/synchronized_images',self._image_callback,qos,callback_group=callback_group),
            node.create_subscription(JointState,'/q_robot',self._state_callback,qos,callback_group=callback_group)]

    @staticmethod
    def _stamp(stamp):return int(stamp.sec)*1_000_000_000+int(stamp.nanosec)

    def _image_callback(self,message):
        try:
            stamp=self._stamp(message.header.stamp)
            if stamp<=0:raise ValueError('Missing synchronized image timestamp')
            frames=[]
            for image in (message.image1,message.image2):
                rgb=self._bridge.imgmsg_to_cv2(image,desired_encoding='rgb8')
                if rgb.shape[:2]!=(self._height,self._width):
                    rgb=cv2.resize(rgb,(self._width,self._height),interpolation=cv2.INTER_AREA)
                if rgb.shape!=(self._height,self._width,3):raise ValueError('Invalid RGB image')
                frames.append(np.ascontiguousarray(rgb).copy())
            with self._lock:
                if self._images is not None and stamp<=self._images[0]:
                    self._history.clear()  # Clock discontinuity or out-of-order camera frames.
                self._history.append((stamp,*frames))
                flow=None
                if self._mode=='dis' and len(self._history)==self._history.maxlen:
                    old=self._history[0]
                    flow=(self._processors[0].process(old[1],frames[0]),
                          self._processors[1].process(old[2],frames[1]))
                self._images=(stamp,frames[0],frames[1],flow)
        except Exception as error:
            self._node.get_logger().warning(f'Camera/DIS processing failed: {error}')

    def _state_callback(self,message):
        if len(message.position)<6:return
        state=np.asarray(message.position[:6],dtype=np.float32)
        if not np.isfinite(state).all():return
        stamp=self._stamp(message.header.stamp) or self._node.get_clock().now().nanoseconds
        with self._lock:self._state=(stamp,state.copy())

    def snapshot(self):
        now=self._node.get_clock().now().nanoseconds
        with self._lock:
            image=self._images;state=self._state
            if image is None or state is None:raise RuntimeError('Waiting for camera and robot state')
            stamp,left,right,flow=image
            state_stamp,q=state
            left=left.copy();right=right.copy();q=q.copy()
            if self._mode=='dis' and flow is None:raise RuntimeError('DIS history warming up')
            lf,rf=(None,None) if flow is None else (flow[0].copy(),flow[1].copy())
        ia=(now-stamp)*1e-9;sa=(now-state_stamp)*1e-9
        if ia<0 or sa<0 or ia>self._image_age or sa>self._state_age:
            raise RuntimeError(f'Stale/future sensor data: image={ia:.3f}s state={sa:.3f}s')
        return ObservationSnapshot(max(stamp,state_stamp),q,left,right,image_age_sec=ia,
                                   state_age_sec=sa,left_flow=lf,right_flow=rf)
