"""ROS ACT runtime: optional DIS, asynchronous action chunks, raw-only output.

The separate command-filter node owns robot arming and safety limits.
"""
from __future__ import annotations
import json
from collections.abc import Sequence
from threading import Lock
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup,MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray,String
from std_srvs.srv import Trigger
from .observation_buffer import ObservationBuffer
from .policy_adapter import AsyncACTPolicyAdapter
from .optflow import DISConfig

class ACTInferenceNode(Node):
    def __init__(self):
        super().__init__('act_inference_node')
        self._sensor_group=ReentrantCallbackGroup()
        self._timer_group=MutuallyExclusiveCallbackGroup()
        self._service_group=MutuallyExclusiveCallbackGroup()
        self._lock=Lock()
        paths=self.declare_parameter('checkpoints',Parameter.Type.STRING_ARRAY).value
        if not paths:raise ValueError('checkpoints required')
        device=str(self.declare_parameter('device','cuda').value)
        self.executor_threads=int(self.declare_parameter('executor_threads',4).value)
        self.rate=float(self.declare_parameter('inference_rate_hz',60.).value)
        self._control_tick=0
        self.prefetch=int(self.declare_parameter('prefetch_remaining',0).value)
        self.max_sampling=float(self.declare_parameter('maximum_sampling_latency_sec',.15).value)
        self.physically_disabled=bool(self.declare_parameter('physically_disabled',True).value)
        image_size=tuple(int(x) for x in self.declare_parameter('image_size',[512,512]).value)
        mode=str(self.declare_parameter('image_processing_method','none').value).lower()
        dis=DISConfig(enabled=mode=='dis',
            baseline_frames=int(self.declare_parameter('dis_baseline_frames',3).value),
            preset=str(self.declare_parameter('dis_preset','ULTRAFAST').value),
            max_visual_motion_px=float(self.declare_parameter('dis_max_visual_motion_px',40.).value))
        image_age=float(self.declare_parameter('maximum_image_age_sec',.10).value)
        state_age=float(self.declare_parameter('maximum_state_age_sec',.05).value)
        if self.executor_threads<2 or self.rate<=0 or self.max_sampling<=0:raise ValueError('Invalid runtime limits')
        self.adapter=AsyncACTPolicyAdapter(paths,device=device,prefetch_remaining=self.prefetch,
                                           image_processing_method=mode,action_rate_hz=self.rate)
        self.buffer=ObservationBuffer(self,image_size=image_size,
            maximum_image_age_sec=image_age,maximum_state_age_sec=state_age,
            image_processing_method=mode,dis_config=dis,callback_group=self._sensor_group)
        self.raw_pub=self.create_publisher(Float64MultiArray,'/learned_qdot_raw',10)
        self.std_pub=self.create_publisher(Float64MultiArray,'/learning_uncertainty',10)
        self.status_pub=self.create_publisher(String,'/learning_controller/status',10)
        self.reset_srv=self.create_service(Trigger,'/act_policy/reset',self._reset,
                                           callback_group=self._service_group)
        self.last_stamp=None
        self.timer=self.create_timer(1/self.rate,self._infer,callback_group=self._timer_group)
        self._status('PREFILLING')
        self.get_logger().warning('ACT publishes raw predictions only; command filter must remain disarmed during validation')

    def _status(self,state,**extra):
        msg=String();msg.data=json.dumps({'state':state,**extra},allow_nan=False)
        self.status_pub.publish(msg)

    def _reset(self,request,response):
        del request
        with self._lock:
            self.adapter.reset();self.last_stamp=None;self._control_tick=0
        response.success=True;response.message='ACT action queues reset'
        self._status('RESET')
        return response

    def _infer(self):
        try:
            obs=self.buffer.snapshot()
            with self._lock:
                if obs.stamp_ns==self.last_stamp:return
                result=self.adapter.tick(obs,control_tick=self._control_tick)
                self._control_tick+=1
                self.last_stamp=obs.stamp_ns
            if result.sampling_latency_sec is not None and result.sampling_latency_sec>self.max_sampling:
                self._status('SAMPLING_OVERRUN',latency_ms=result.sampling_latency_sec*1000)
            if result.action is None:
                self._status('HANDOFF_MISSED' if result.handoff_missed else 'PREFILLING',
                             remaining=result.remaining,worker_running=result.worker_running)
                return
            for publisher,value in ((self.raw_pub,result.action),(self.std_pub,result.uncertainty)):
                vector=np.asarray(value,dtype=np.float64)
                if vector.shape!=(6,) or not np.isfinite(vector).all():raise ValueError('Invalid output vector')
                msg=Float64MultiArray();msg.data=vector.tolist();publisher.publish(msg)
            self._status('INFERENCE_OK_DISABLED' if self.physically_disabled else 'INFERENCE_OK_RAW_ONLY',
                         remaining=result.remaining,skipped_stale=result.skipped_stale,image_age_ms=obs.image_age_sec*1000,
                         state_age_ms=obs.state_age_sec*1000)
        except Exception as exc:
            self._status('INFERENCE_BLOCKED',reason=str(exc))
            self.get_logger().warning(f'Inference blocked: {exc}')

    def destroy_node(self):
        with self._lock:self.adapter.close()
        return super().destroy_node()

def main(args:Sequence[str]|None=None):
    rclpy.init(args=args);node=None;executor=None
    try:
        node=ACTInferenceNode()
        executor=MultiThreadedExecutor(num_threads=node.executor_threads)
        executor.add_node(node);executor.spin()
    except KeyboardInterrupt:pass
    finally:
        if executor is not None:executor.shutdown(timeout_sec=5.)
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':main()
