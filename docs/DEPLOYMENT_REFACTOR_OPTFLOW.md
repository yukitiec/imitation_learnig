# Update for Runtime (Deployment) Files
- I need to update runtime files to reflect the Asynchronous ACT scheduling by mimicking the design of AsyncDP. Please fully refactor runtime `act_pkg` and `touch_pkg`
- First, I will update `flow_pkg`.
- Please refer to referential implementations and diffusion pkg.
- Please leave original and meaningful comments.
- Please maintain the human-readable format.

## Normalization tips
- ACT 	: MEAN_STD for every information.
- DP 	: MIN_MAX for state/action, and MEAN_STD for vision.
	- Force also should be MEAN_STD ?

### LeRobot
- in dataset creation, stats are saved in meta data.
- ACT adopts MEAN_STD for action normalization following the original paper.
- in runtime, preprocessing and post processing should be applied after select_actions.
- → State, vision, action → MEAN_STD
```text
Why MEAN_STD Works Best for ACT

Equal gradient weighting. ACT minimizes L1 reconstruction loss across all action joints simultaneously. Scaling every joint to zero mean and unit variance (σ = 1) prevents large-range joints (like shoulder rotation) from dominating the loss over small-range joints (like fine gripper fingers).
Outlier resilience. Unlike MIN_MAX, a single noisy spike or extreme joint limit in your teleoperation dataset won't squish the rest of your normal motion data into a tiny numerical band.
Architectural alignment. The CVAE encoder and Transformer layers in ACT expect inputs and targets centered around 0 with standard normal variance, making weight initialization and KL-divergence regularization behave predictably.
```

- **Diffusion Policy**
- Unlike ACT, Diffusion Policy in LeRobot uses MIN_MAX normalization by default for both actions and states, while keeping MEAN_STD for visual inputs.
- check compatibility with flow matching implementations.
- STATE, action → MIN_MAX
- vision → MEAN_STD
- force will be → MEAN_STD because it may be noisier than proprioception? (check in DP.) this would be bettes considering denoising sampling steps.
```text
Why MIN_MAX Is Used for Diffusion Policy

Bounded denoising range. Diffusion models iteratively add and remove Gaussian noise (typically \(\mathcal{N}(0, 1)\)) over a fixed number of steps. Scaling actions and states strictly to \([-1, 1]\) via MIN_MAX matches the expected signal-to-noise ratio of the DDPM/DDIM noise schedulers.
Sample clipping. By default, DiffusionConfig sets clip_sample: true and clip_sample_range: 1.0. During inference, the denoiser clips predicted action values to \([-1, 1]\) at each reverse step to prevent divergence—which only works cleanly when ground-truth actions live in \([-1, 1]\). [1, 2]
```

## Files

### `/act_pkg/act_pkg/inference_node.py`
```python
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

```

### `/act_pkg/act_pkg/observation_buffer.py`
```python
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

```

### `/act_pkg/act_pkg/policy_adapter.py`
```python
"""LeRobot ACT v0.4.x async inference with explicit pre/postprocessing.

Only the GPU worker touches policy state. Standard ACT _action_queue is used;
temporal ensembling is rejected because it requires a different scheduler.
"""
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter
import numpy as np
import torch

@dataclass(frozen=True)
class TickResult:
    action: np.ndarray | None
    uncertainty: np.ndarray | None
    remaining: int
    worker_running: bool
    sampling_latency_sec: float | None
    handoff_missed: bool
    generation: int
    skipped_stale: int = 0


def resolve_checkpoint(value):
    p=Path(value).expanduser().resolve()
    for candidate in (p,p/'pretrained_model'):
        if candidate.is_dir() and any((candidate/n).is_file() for n in
            ('model.safetensors','pytorch_model.bin','model.pt','model.pth')):
            return candidate
    raise FileNotFoundError(value)

class AsyncACTPolicyAdapter:
    """Chunk sampling and monotonic-clock-aligned handoff.

    The source timestamp is converted to a monotonic timestamp by the ROS node
    at observation receipt; raw ROS timestamps must never be subtracted from
    perf_counter timestamps.
    """
    def __init__(self,checkpoints,*,device='cuda',prefetch_remaining=0,
                 image_processing_method='none',action_rate_hz=60.0):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        self.device=torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        self.items=[]
        for path in checkpoints:
            p=resolve_checkpoint(path)
            policy=ACTPolicy.from_pretrained(p).to(self.device).eval()
            if getattr(policy.config,'temporal_ensemble_coeff',None) is not None:
                raise ValueError('Async chunking requires temporal_ensemble_coeff=None')
            pre,post=make_pre_post_processors(policy.config,p)
            policy.reset()
            self.items.append((policy,pre,post))
        if not self.items:raise ValueError('At least one checkpoint required')
        self.n_action_steps=int(self.items[0][0].config.n_action_steps)
        self.expected_state_dim=int(self.items[0][0].config.input_features['observation.state'].shape[0])
        self.image_keys=tuple(self.items[0][0].config.image_features)
        expected={'observation.images.left','observation.images.right'}
        if image_processing_method=='dis':expected.update(('observation.images.left_flow','observation.images.right_flow'))
        if set(self.image_keys)!=expected:raise ValueError(f'Image feature mismatch: {self.image_keys}')
        for policy,_,_ in self.items:
            if int(policy.config.n_action_steps)!=self.n_action_steps or tuple(policy.config.image_features)!=self.image_keys:
                raise ValueError('Ensemble checkpoint mismatch')
        if not 0<=int(prefetch_remaining)<self.n_action_steps:raise ValueError('Invalid prefetch')
        if not np.isfinite(action_rate_hz) or action_rate_hz<=0:raise ValueError('Invalid action rate')
        self.prefetch_remaining=int(prefetch_remaining)
        self.period=1/float(action_rate_hz)
        self._executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='act-gpu')
        self._lock=RLock();self._future=None;self._pending=None
        self._actions=deque();self._std=deque();self._generation=0
        self._latest=None;self._last_latency=None;self._closed=False;self._executed=False
        self._last_tick=None

    def _frame(self,obs):
        state=np.asarray(obs.state,dtype=np.float32)
        if state.shape!=(self.expected_state_dim,) or not np.isfinite(state).all():raise ValueError('Invalid state')
        frame={'observation.state':torch.from_numpy(state.copy()).unsqueeze(0)}
        for key,attr in (('observation.images.left','left_rgb'),('observation.images.right','right_rgb'),
                         ('observation.images.left_flow','left_flow'),('observation.images.right_flow','right_flow')):
            if key not in self.image_keys:continue
            image=getattr(obs,attr,None)
            if image is None or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:
                raise ValueError(f'Missing/invalid {key}')
            frame[key]=torch.from_numpy(np.ascontiguousarray(image).copy()).permute(2,0,1).float().div_(255).unsqueeze(0)
        return frame

    @staticmethod
    def _vector(value):
        a=torch.as_tensor(value).detach().cpu().numpy().reshape(-1).astype(np.float64)
        if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError('Invalid physical action')
        return a.copy()

    def _sample(self,frame,source_tick,generation):
        started=perf_counter();members=[]
        with torch.inference_mode():
            for policy,pre,post in self.items:
                policy.reset()
                processed=pre({k:v.clone() for k,v in frame.items()})
                processed={k:v.to(self.device) if torch.is_tensor(v) else v for k,v in processed.items()}
                first=policy.select_action(processed)
                queue=getattr(policy,'_action_queue',None)
                if not isinstance(queue,deque) or len(queue)!=self.n_action_steps-1:
                    raise RuntimeError('ACT _action_queue layout incompatible with expected v0.4.x behavior')
                # Both first action and queued actions are normalized here.
                # Postprocess each action exactly once before CPU conversion.
                actions=[self._vector(post(first))]
                actions.extend(self._vector(post(queue.popleft())) for _ in range(self.n_action_steps-1))
                members.append(np.stack(actions))
            if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        stacked=np.stack(members)
        mean=stacked.mean(axis=0)
        std=stacked.std(axis=0,ddof=1) if len(members)>1 else np.zeros_like(mean)
        return generation,source_tick,mean,std,perf_counter()-started

    def _submit(self):
        if self._future is None and self._pending is None and self._latest is not None:
            frame,tick=self._latest
            self._future=self._executor.submit(self._sample,frame,tick,self._generation)

    def tick(self,observation,*,control_tick:int):
        """control_tick is a monotonically increasing 60 Hz action tick index."""
        with self._lock:
            if self._closed:raise RuntimeError('Adapter closed')
            if self._last_tick is not None and control_tick<=self._last_tick:
                raise ValueError('control_tick must strictly increase')
            self._last_tick=control_tick
            self._latest=(self._frame(observation),control_tick)
            if self._future is not None and self._future.done():
                future=self._future;self._future=None
                generation,source,actions,std,latency=future.result()
                if generation==self._generation:self._pending=(source,actions,std);self._last_latency=latency
            skipped=0
            if self._pending is not None and not self._actions:
                source,actions,std=self._pending
                # Discard predictions for control ticks that have already elapsed.
                skipped=max(0,control_tick-source)
                self._pending=None
                if skipped<len(actions):
                    self._actions=deque(actions[skipped:]);self._std=deque(std[skipped:])
                elif not self._actions:
                    self._actions.clear();self._std.clear()
            if not self._actions:
                self._submit()
                return TickResult(None,None,0,self._future is not None,self._last_latency,self._executed,self._generation,skipped)
            if self.prefetch_remaining and len(self._actions)<=self.prefetch_remaining:self._submit()
            action=self._actions.popleft();uncertainty=self._std.popleft();self._executed=True
            return TickResult(action,uncertainty,len(self._actions),self._future is not None,
                              self._last_latency,False,self._generation,skipped)

    def reset(self):
        with self._lock:
            if self._future is not None:self._future.result();self._future=None
            self._generation+=1;self._pending=None;self._latest=None
            self._actions.clear();self._std.clear();self._executed=False;self._last_tick=None
            for policy,_,_ in self.items:policy.reset()

    def close(self):
        with self._lock:self._closed=True
        self._executor.shutdown(wait=True,cancel_futures=True)

ACTPolicyAdapter=AsyncACTPolicyAdapter

```

### `/act_pkg/config/deploy_act.yaml`
```yaml
act_inference_node:
  ros__parameters:
    # ACT best links directly to pretrained_model; last links to numbered directory.
    checkpoints:
      - /workspace/outputs/act/batting_v1/seed_0/checkpoints/best
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0 # Timer rate, not guaranteed achieved control frequency.
    prefetch_remaining: 1 # 0 = no overlap; 3 = start next chunk with 3 actions remaining.
    maximum_sampling_latency_sec: 0.15
    image_size: [512, 512] # [width, height]
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    # Match the actual dataset conversion and checkpoint image features.
    image_processing_method: dis # none = two RGB; dis = two RGB + two DIS RGB.
    dis_baseline_frames: 3 # 50 ms at 60 Hz
    dis_preset: ULTRAFAST
    dis_max_visual_motion_px: 40.0
    physically_disabled: true

act_command_filter_node:
  ros__parameters:
    control_rate_hz: 100.0
    command_timeout_sec: 0.30 # Watchdog for command publication gaps.
    action_lowpass_hz: 15.0
    maximum_joint_velocity: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
    maximum_joint_acceleration: [4.71, 4.71, 4.71, 4.71, 4.71, 4.71]
    # Keep false until the complete command path has been verified.
    start_armed: false

```

## Reference

### `diffusion_pkg/config/deploy_diffusion_async_baseline.yaml`
```yaml
diffusion_inference_node:
  ros__parameters:
    policy_mode: baseline
    checkpoints:
      - /workspace/outputs/diffusion/baseline/seed_0/checkpoints/best/pretrained_model
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0
    prefetch_remaining: 8 # Start no later than 8 remaining actions.
    expected_sampling_latency_sec: 0.11 # Initial estimate, replaced by measured P95.
    prefetch_margin_sec: 0.02
    # Smoothstep transition from old to timestamp-aligned new action plan.
    blend_steps: 3 # 50 ms at 60 Hz; experimental starting value.
    max_transition_jump: 0.5 # Maximum 6D joint-velocity L2 difference [rad/s].
    maximum_sampling_latency_sec: 0.15
    maximum_plan_age_sec: 0.25
    image_processing_method: dis # Set none for RGB-only checkpoints.
    dis_baseline_frames: 3
    dis_preset: ULTRAFAST
    dis_max_visual_motion_px: 40.0 # Must match dataset conversion.
    image_size: [512, 512]
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    physically_disabled: true

```

### `diffusion_pkg/diffusion_pkg/observation_buffer.py`
```python
"""Select baseline or calibrated-force observations with optional DIS images."""
from act_pkg.observation_buffer import ObservationBuffer
from touch_pkg.observation_buffer import ForceObservationBuffer

POLICY_MODES = ('baseline', 'force_conditioned', 'force_dreaming')

def make_observation_buffer(node, *, state_mode, image_size,
                            maximum_image_age_sec, maximum_state_age_sec,
                            wrench_topic, calibration, image_processing_method='none',
                            dis_config=None, callback_group=None):
    if state_mode not in POLICY_MODES:
        raise ValueError(f'Invalid policy mode: {state_mode}')
    common = dict(image_size=image_size,
                  maximum_image_age_sec=maximum_image_age_sec,
                  maximum_state_age_sec=maximum_state_age_sec,
                  image_processing_method=image_processing_method,
                  dis_config=dis_config, callback_group=callback_group)
    if state_mode == 'baseline':
        return ObservationBuffer(node, use_ee_pose=False, use_ee_twist=False,
                                 use_ft=False, **common)
    return ForceObservationBuffer(node, calibration=calibration,
                                  wrench_topic=wrench_topic, **common)

```

### `diffusion_pkg/diffusion_pkg/async_core.py` 
```python
"""ROS-independent AsyncDP observation history and smoothstep plan handoffs.

All scheduler timestamps use monotonic nanoseconds. Never subtract ROS source
stamps from monotonic time. The command filter remains the safety authority.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any
import numpy as np

@dataclass(frozen=True)
class TimedObservation:
    sensor_stamp_ns: int
    receipt_ns: int
    features: dict[str, Any]

class ObservationHistory:
    def __init__(self, steps: int, max_gap_ns: int):
        if steps < 1 or max_gap_ns <= 0:
            raise ValueError('Invalid observation history configuration')
        self.steps = steps
        self.max_gap_ns = max_gap_ns
        self._frames = deque(maxlen=steps)

    def clear(self):
        self._frames.clear()

    def append(self, frame: TimedObservation):
        if self._frames:
            gap = frame.sensor_stamp_ns - self._frames[-1].sensor_stamp_ns
            if gap <= 0:
                self.clear()
                raise ValueError('Non-increasing observation timestamp')
            if gap > self.max_gap_ns:
                self.clear()
        self._frames.append(frame)

    @property
    def ready(self):
        return len(self._frames) == self.steps

    def window(self):
        if not self.ready:
            raise RuntimeError('Observation history warming up')
        return tuple(self._frames)

@dataclass(frozen=True)
class ActionPlan:
    source_ns: int
    actions: np.ndarray
    uncertainty: np.ndarray
    sampling_latency_sec: float
    generation: int

    def __post_init__(self):
        if (self.source_ns < 0 or self.actions.ndim != 2 or self.actions.shape[1] != 6
                or self.uncertainty.shape != self.actions.shape or not len(self.actions)
                or not np.isfinite(self.actions).all() or not np.isfinite(self.uncertainty).all()):
            raise ValueError('Invalid action plan')

@dataclass(frozen=True)
class ScheduleResult:
    action: np.ndarray | None
    uncertainty: np.ndarray | None
    remaining: int
    active: bool
    pending: bool
    handoff: bool
    discarded_prefix: int
    missed: bool
    blending: bool = False
    blend_alpha: float = 0.0
    jump_norm: float = 0.0

class ActionScheduler:
    """Timestamp-aligned replacement with short smoothstep transition.

    A completed pending plan is eligible for replacement immediately. During
    blending, old/new actions are evaluated at the SAME monotonic time slot.
    No old action is held beyond its valid horizon. A transition cannot be
    restarted by another plan until it finishes or either plan expires.
    """
    def __init__(self, rate_hz: float, max_plan_age_sec: float, *,
                 blend_steps: int = 3, max_transition_jump: float = 0.5):
        if not isfinite(rate_hz) or rate_hz <= 0 or not isfinite(max_plan_age_sec) or max_plan_age_sec <= 0:
            raise ValueError('Invalid scheduler settings')
        if not isinstance(blend_steps, int) or blend_steps < 1:
            raise ValueError('blend_steps must be a positive integer')
        if not isfinite(max_transition_jump) or max_transition_jump <= 0:
            raise ValueError('max_transition_jump must be positive')
        self.period_ns = round(1e9 / rate_hz)
        self.max_age_ns = round(max_plan_age_sec * 1e9)
        self.blend_steps = blend_steps
        self.max_transition_jump = max_transition_jump
        self.active: ActionPlan | None = None
        self.pending: ActionPlan | None = None
        self._old: ActionPlan | None = None
        self._transition_start: int | None = None
        self._last_tick = -1
        self.total_discarded = 0
        self.handoff_count = 0
        self.rejected_jumps = 0

    def reset(self):
        self.active = None
        self.pending = None
        self._old = None
        self._transition_start = None
        self._last_tick = -1
        self.total_discarded = 0
        self.handoff_count = 0
        self.rejected_jumps = 0

    def _index(self, plan: ActionPlan, now_ns: int) -> int:
        return max(0, (now_ns - plan.source_ns) // self.period_ns)

    def _valid(self, plan: ActionPlan, now_ns: int) -> bool:
        return (plan.source_ns <= now_ns and now_ns - plan.source_ns < self.max_age_ns
                and self._index(plan, now_ns) < len(plan.actions))

    def offer(self, plan: ActionPlan):
        # A newer completed plan replaces a pending plan, never an active one
        # while a smoothstep transition is already in progress.
        if self.pending is None or plan.source_ns > self.pending.source_ns:
            self.pending = plan

    def remaining(self, now_ns: int) -> int:
        if self.active is None or not self._valid(self.active, now_ns):
            return 0
        return max(0, len(self.active.actions) - self._index(self.active, now_ns))

    def _begin_replacement(self, now_ns: int) -> tuple[bool, int, float]:
        if self.pending is None or self._old is not None:
            return False, 0, 0.0
        candidate = self.pending
        self.pending = None
        if not self._valid(candidate, now_ns):
            return False, 0, 0.0
        if self.active is not None and candidate.source_ns <= self.active.source_ns:
            return False, 0, 0.0
        skipped = int(self._index(candidate, now_ns))
        jump = 0.0
        if self.active is not None and self._valid(self.active, now_ns):
            old_action = self.active.actions[self._index(self.active, now_ns)]
            new_action = candidate.actions[skipped]
            jump = float(np.linalg.norm(new_action - old_action))
            if jump > self.max_transition_jump:
                # Fail closed for a large disagreement. Keep the valid old plan.
                self.rejected_jumps += 1
                return False, 0, jump
            self._old = self.active
            self._transition_start = now_ns
        self.active = candidate
        self.total_discarded += skipped
        self.handoff_count += 1
        return True, skipped, jump

    def pop(self, now_ns: int) -> ScheduleResult:
        if now_ns < 0:
            raise ValueError('Invalid monotonic time')
        # Never publish the same control slot twice.
        tick = now_ns // self.period_ns
        if tick <= self._last_tick:
            return ScheduleResult(None, None, self.remaining(now_ns), self.active is not None,
                                  self.pending is not None, False, 0, False)
        self._last_tick = tick
        if self.active is not None and not self._valid(self.active, now_ns):
            self.active = None
            self._old = None
            self._transition_start = None
        handoff, skipped, jump = self._begin_replacement(now_ns)
        if self.active is None or not self._valid(self.active, now_ns):
            return ScheduleResult(None, None, 0, False, self.pending is not None,
                                  handoff, skipped, True, jump_norm=jump)
        index = self._index(self.active, now_ns)
        action = self.active.actions[index].copy()
        variance = np.square(self.active.uncertainty[index])
        blending = False
        alpha = 1.0
        if self._old is not None and self._transition_start is not None:
            elapsed = (now_ns - self._transition_start) / (self.blend_steps * self.period_ns)
            s = float(np.clip(elapsed, 0.0, 1.0))
            alpha = 3 * s * s - 2 * s * s * s
            if s < 1.0 and self._valid(self._old, now_ns):
                old_index = self._index(self._old, now_ns)
                action = (1 - alpha) * self._old.actions[old_index] + alpha * action
                # Independent ensemble uncertainty approximation; does not
                # include between-plan disagreement.
                variance = ((1 - alpha) ** 2 * np.square(self._old.uncertainty[old_index])
                            + alpha ** 2 * variance)
                blending = True
            else:
                # Old plan has expired or transition is complete. Never reuse it.
                self._old = None
                self._transition_start = None
        remaining = max(0, len(self.active.actions) - index - 1)
        return ScheduleResult(action, np.sqrt(variance), remaining, True,
                              self.pending is not None, handoff, skipped, False,
                              blending, alpha, jump)

    def should_prefetch(self, now_ns: int, threshold: int,
                        estimated_latency_sec: float, margin_sec: float = 0.0) -> bool:
        if self.pending is not None:
            return False
        if not isfinite(estimated_latency_sec) or estimated_latency_sec < 0 or margin_sec < 0:
            raise ValueError('Invalid sampling latency or margin')
        if self.active is None:
            return True
        needed = ceil((estimated_latency_sec + margin_sec) * 1e9 / self.period_ns)
        return self.remaining(now_ns) <= max(threshold, needed)

```
### `diffusion_pkg/diffusion_pkg/inference_node.py`
```python
"""ROS 2 AsyncDP inference: sensor callbacks, GPU worker, and timer are separate.

Only publishes raw learned velocity. The independent command filter owns arming,
velocity/acceleration limits and the command watchdog.
"""
from __future__ import annotations
import json
from collections.abc import Sequence
from threading import Lock
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger
from act_pkg.optflow import DISConfig
from touch_pkg.observation_buffer import ForceCalibrationConfig
from .observation_buffer import make_observation_buffer
from .policy_adapter import AsyncDiffusionPolicyAdapter

class DiffusionInferenceNode(Node):
    def __init__(self):
        super().__init__('diffusion_inference_node')
        self._sensor_group = ReentrantCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._lock = Lock()
        paths = self.declare_parameter('checkpoints', Parameter.Type.STRING_ARRAY).value
        if not paths:
            raise ValueError('At least one checkpoint required')
        mode = str(self.declare_parameter('policy_mode', 'baseline').value)
        device = str(self.declare_parameter('device', 'cuda').value)
        self.executor_threads = int(self.declare_parameter('executor_threads', 4).value)
        rate = float(self.declare_parameter('inference_rate_hz', 60.).value)
        prefetch = int(self.declare_parameter('prefetch_remaining', 8).value)
        max_sampling = float(self.declare_parameter('maximum_sampling_latency_sec', .15).value)
        image_age = float(self.declare_parameter('maximum_image_age_sec', .10).value)
        state_age = float(self.declare_parameter('maximum_state_age_sec', .05).value)
        self.physically_disabled = bool(self.declare_parameter('physically_disabled', True).value)
        size = tuple(int(v) for v in self.declare_parameter('image_size', [512, 512]).value)
        image_mode = str(self.declare_parameter('image_processing_method', 'none').value).lower()
        dis = DISConfig(enabled=image_mode == 'dis',
                        baseline_frames=int(self.declare_parameter('dis_baseline_frames', 3).value),
                        preset=str(self.declare_parameter('dis_preset', 'ULTRAFAST').value),
                        max_visual_motion_px=float(self.declare_parameter('dis_max_visual_motion_px', 40.).value))
        if self.executor_threads < 2 or rate <= 0 or max_sampling <= 0:
            raise ValueError('Invalid runtime limits')
        calibration = ForceCalibrationConfig(
            samples=int(self.declare_parameter('ft_calibration_samples', 60).value),
            clip_force_newton=float(self.declare_parameter('clip_force_newton', 200.).value),
            clip_torque_newton_meter=float(self.declare_parameter('clip_torque_newton_meter', 20.).value),
            maximum_std_force_newton=float(self.declare_parameter('calibration_max_force_std', .5).value),
            maximum_std_torque_newton_meter=float(self.declare_parameter('calibration_max_torque_std', .05).value))
        self.adapter = AsyncDiffusionPolicyAdapter(
            paths, policy_mode=mode, device=device, prefetch_remaining=prefetch,
            image_processing_method=image_mode, action_rate_hz=rate,
            maximum_plan_age_sec=float(self.declare_parameter('maximum_plan_age_sec', .25).value),
            expected_sampling_latency_sec=float(self.declare_parameter('expected_sampling_latency_sec', .08).value),
            prefetch_margin_sec=float(self.declare_parameter('prefetch_margin_sec', .02).value),
            blend_steps=int(self.declare_parameter('blend_steps', 3).value),
            max_transition_jump=float(self.declare_parameter('max_transition_jump', .5).value))
        self.buffer = make_observation_buffer(
            self, state_mode=mode, image_size=size,
            maximum_image_age_sec=image_age, maximum_state_age_sec=state_age,
            wrench_topic=str(self.declare_parameter('wrench_topic', '/ur_ft').value),
            calibration=calibration, image_processing_method=image_mode,
            dis_config=dis, callback_group=self._sensor_group)
        self.raw_pub = self.create_publisher(Float64MultiArray, '/learned_qdot_raw', 10)
        self.uncertainty_pub = self.create_publisher(Float64MultiArray, '/learning_uncertainty', 10)
        self.status_pub = self.create_publisher(String, '/learning_controller/status', 10)
        self.reset_srv = self.create_service(Trigger, '/diffusion_policy/reset', self._reset,
                                             callback_group=self._service_group)
        self.timer = self.create_timer(1 / rate, self._infer, callback_group=self._timer_group)
        self.get_logger().warning('AsyncDP publishes raw actions only; keep command filter disarmed during tests')

    def _status(self, state, **fields):
        msg = String()
        msg.data = json.dumps({'state': state, **fields}, allow_nan=False)
        self.status_pub.publish(msg)

    def _reset(self, request, response):
        del request
        with self._lock:
            self.adapter.reset()
            if hasattr(self.buffer, 'reset_calibration'):
                self.buffer.reset_calibration()
        response.success = True
        response.message = 'AsyncDP plans, history and calibration reset'
        self._status('RESET')
        return response

    def _infer(self):
        try:
            # Continue scheduling even if no new sensor frame arrived.
            # Stale observations are not supplied as fresh observations.
            try:
                observation = self.buffer.snapshot()
            except RuntimeError:
                observation = None
            with self._lock:
                result = self.adapter.tick(observation)
            action = result['action']
            if action is None:
                self._status('PREFILLING_OR_HANDOFF_MISSED', **{k: v for k, v in result.items()
                    if k not in ('action', 'uncertainty')})
                return
            for publisher, value in ((self.raw_pub, action),
                                     (self.uncertainty_pub, result['uncertainty'])):
                vector = np.asarray(value, dtype=np.float64)
                if vector.shape != (6,) or not np.isfinite(vector).all():
                    raise ValueError('Invalid action or uncertainty')
                message = Float64MultiArray()
                message.data = vector.tolist()
                publisher.publish(message)
            fields = {k: v for k, v in result.items() if k not in ('action', 'uncertainty')}
            self._status('INFERENCE_OK_DISABLED' if self.physically_disabled
                         else 'INFERENCE_OK_RAW_ONLY', **fields)
        except Exception as error:
            self._status('INFERENCE_BLOCKED', reason=str(error))
            self.get_logger().warning(f'Inference blocked: {error}')

    def destroy_node(self):
        with self._lock:
            self.adapter.close()
        return super().destroy_node()

def main(args: Sequence[str] | None = None):
    rclpy.init(args=args)
    node = None
    executor = None
    try:
        node = DiffusionInferenceNode()
        executor = MultiThreadedExecutor(num_threads=node.executor_threads)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=5.)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()

```

### `diffusion_pkg/diffusion_pkg/policy_adapter.py`

```python
"""AsyncDP adapter with direct observation-queue population and one DDIM pass.

Requires the supplied LeRobot v0.4.3 populate_queues/predict_action_chunk contract.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock
from time import monotonic_ns, perf_counter
import numpy as np
import torch
from .async_core import ActionPlan, ActionScheduler, ObservationHistory, TimedObservation

POLICY_MODES = ('baseline', 'force_conditioned', 'force_dreaming')

def resolve_pretrained_model(value):
    root = Path(value).expanduser().resolve()
    for candidate in (root, root / 'pretrained_model'):
        if candidate.is_dir() and any((candidate / n).is_file() for n in
                                      ('model.safetensors', 'pytorch_model.bin', 'model.pt')):
            return candidate
    raise FileNotFoundError(value)

class AsyncDiffusionPolicyAdapter:
    def __init__(self, checkpoints, *, policy_mode, device='cuda', prefetch_remaining=3,
                 image_processing_method='none', action_rate_hz=60.0,
                 maximum_plan_age_sec=0.25, expected_sampling_latency_sec=0.08,
                 prefetch_margin_sec=0.02, blend_steps=3,
                 max_transition_jump=0.5):
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors
        if policy_mode not in POLICY_MODES:
            raise ValueError('Unknown policy_mode')
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        self.items = []
        for value in checkpoints:
            checkpoint = resolve_pretrained_model(value)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            pre, post = make_pre_post_processors(policy.config, checkpoint)
            self.items.append((policy, pre, post))
        if not self.items:
            raise ValueError('No checkpoints')
        config = self.items[0][0].config
        self.n_action_steps = int(config.n_action_steps)
        self.n_obs_steps = int(config.n_obs_steps)
        self.num_inference_steps = int(config.num_inference_steps)
        self.image_keys = tuple(config.image_features)
        self.expected_state_dim = int(config.input_features['observation.state'].shape[0])
        expected = {'observation.images.left', 'observation.images.right'}
        if image_processing_method == 'dis':
            expected |= {'observation.images.left_flow', 'observation.images.right_flow'}
        if image_processing_method not in ('none', 'dis') or set(self.image_keys) != expected:
            raise ValueError('Image mode and checkpoint features disagree')
        if self.expected_state_dim != (6 if policy_mode == 'baseline' else 12):
            raise ValueError('Invalid state dimension')
        if not 0 <= prefetch_remaining < self.n_action_steps:
            raise ValueError('Invalid prefetch_remaining')
        for policy, _, _ in self.items:
            c = policy.config
            if (int(c.n_obs_steps), int(c.n_action_steps), tuple(c.image_features)) != (
                    self.n_obs_steps, self.n_action_steps, self.image_keys):
                raise ValueError('Incompatible ensemble')
        self.prefetch_remaining = prefetch_remaining
        self.estimated_latency = expected_sampling_latency_sec
        self.prefetch_margin_sec = prefetch_margin_sec
        self.history = ObservationHistory(self.n_obs_steps, round(2e9 / action_rate_hz))
        self.scheduler = ActionScheduler(
            action_rate_hz, maximum_plan_age_sec,
            blend_steps=blend_steps, max_transition_jump=max_transition_jump)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dp-gpu')
        self._lock = RLock()
        self._future = None
        self._generation = 0
        self._last_sensor_stamp = None
        self._last_submitted_stamp = None
        self._closed = False
        self._latencies = []

    def _frame(self, observation):
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.expected_state_dim,) or not np.isfinite(state).all():
            raise ValueError('Invalid state')
        features = {'observation.state': torch.from_numpy(state.copy()).unsqueeze(0)}
        for key, attribute in (
            ('observation.images.left', 'left_rgb'),
            ('observation.images.right', 'right_rgb'),
            ('observation.images.left_flow', 'left_flow'),
            ('observation.images.right_flow', 'right_flow'),
        ):
            if key not in self.image_keys:
                continue
            image = getattr(observation, attribute, None)
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f'Missing or invalid {key}')
            features[key] = (torch.from_numpy(np.ascontiguousarray(image).copy())
                             .permute(2, 0, 1).float().div_(255).unsqueeze(0))
        return features

    @staticmethod
    def _vector(value):
        result = torch.as_tensor(value).detach().cpu().numpy().reshape(-1).astype(np.float64)
        if result.shape != (6,) or not np.isfinite(result).all():
            raise ValueError('Invalid physical action')
        return result.copy()

    @staticmethod
    def _normalized_chunk(policy, preprocessor, window, device):
        """Populate the exact LeRobot observation queues without warmup DDIM.

        This is deliberately version-specific: the supplied LeRobot implementation
        exposes populate_queues, OBS_STATE, OBS_IMAGES and predict_action_chunk.
        We never fabricate repeated observations or manipulate the action deque.
        """
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import OBS_STATE, OBS_IMAGES, ACTION

        policy.reset()
        required = {OBS_STATE}
        if policy.config.image_features:
            required.add(OBS_IMAGES)
        for frame in window:
            raw = {key: value.clone() for key, value in frame.features.items()}
			#normalize input states
            processed = preprocessor(raw)
            processed = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in processed.items()
            }
            if policy.config.image_features:
                # Same image stacking as DiffusionPolicy.select_action().
                processed = dict(processed)
                processed[OBS_IMAGES] = torch.stack(
                    [processed[key] for key in policy.config.image_features], dim=-4
                )
            if not required.issubset(processed):
                raise RuntimeError(f'Missing preprocessed observation keys: {required - set(processed)}')
            # populate_queues updates only recognized keys and pads early history
            # in LeRobot; here we require a complete real history window.
            policy._queues = populate_queues(policy._queues, processed)

        for key in required:
            if len(policy._queues[key]) != int(policy.config.n_obs_steps):
                raise RuntimeError(f'Incomplete observation queue: {key}')
        if len(policy._queues[ACTION]) != 0:
            raise RuntimeError('Action queue unexpectedly populated before sampling')
        # One and only one diffusion generation per policy member.
        chunk = policy.predict_action_chunk({key: None for key in required})
        expected = (1, int(policy.config.n_action_steps), 6)
        if tuple(chunk.shape) != expected or not torch.isfinite(chunk).all():
            raise RuntimeError(f'Invalid normalized chunk {tuple(chunk.shape)}; expected {expected}')
        return chunk

    def _sample(self, window, generation):
        started = perf_counter()
        members = []
        with torch.inference_mode():
            for policy, pre, post in self.items:
                normalized = self._normalized_chunk(policy, pre, window, self.device)
                # Postprocess each chronological action exactly once. LeRobot's
                # raw predict_action_chunk output is still normalized.
                actions = [self._vector(post(normalized[:, index]))
                           for index in range(self.n_action_steps)]
                members.append(np.stack(actions))
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
        stack = np.stack(members)
        return ActionPlan(window[-1].receipt_ns, stack.mean(axis=0),
                          stack.std(axis=0, ddof=1) if len(stack) > 1 else np.zeros_like(stack[0]),
                          perf_counter() - started, generation)

    def tick(self, observation=None, *, now_ns=None):
        now_ns = monotonic_ns() if now_ns is None else now_ns
        with self._lock:
            if self._closed:
                raise RuntimeError('Adapter closed')
            if observation is not None and observation.stamp_ns != self._last_sensor_stamp:
                self.history.append(TimedObservation(observation.stamp_ns, now_ns, self._frame(observation)))
                self._last_sensor_stamp = observation.stamp_ns
            if self._future is not None and self._future.done():
                completed = self._future
                self._future = None
                plan = completed.result()
                if plan.generation == self._generation:
                    self.scheduler.offer(plan)
                    self._latencies.append(plan.sampling_latency_sec)
                    self._latencies = self._latencies[-64:]
            result = self.scheduler.pop(now_ns)
            # P95 measured latency plus margin prevents systematic late starts.
            estimate = (float(np.percentile(self._latencies, 95)) if self._latencies
                        else self.estimated_latency)
            should_start = self.scheduler.should_prefetch(
                now_ns, self.prefetch_remaining, estimate, self.prefetch_margin_sec)
            if self.history.ready and self._future is None and should_start:
                window = self.history.window()
                if window[-1].sensor_stamp_ns != self._last_submitted_stamp:
                    self._last_submitted_stamp = window[-1].sensor_stamp_ns
                    self._future = self._pool.submit(self._sample, window, self._generation)
            return {'action': result.action, 'uncertainty': result.uncertainty,
                    'remaining': result.remaining, 'worker_running': self._future is not None,
                    'sampling_latency_sec': estimate, 'history_ready': self.history.ready,
                    'pending': result.pending, 'handoff': result.handoff,
                    'discarded_prefix': result.discarded_prefix, 'missed': result.missed,
                    'total_discarded': self.scheduler.total_discarded,
                    'blending': result.blending, 'blend_alpha': result.blend_alpha,
                    'handoff_jump_norm': result.jump_norm,
                    'rejected_jumps': self.scheduler.rejected_jumps}

    def reset(self):
        with self._lock:
            if self._future is not None:
                self._future.result()
                self._future = None
            self._generation += 1
            self.history.clear()
            self.scheduler.reset()
            self._last_sensor_stamp = None
            self._last_submitted_stamp = None
            self._latencies.clear()
            for policy, _, _ in self.items:
                policy.reset()

    def close(self):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)

```