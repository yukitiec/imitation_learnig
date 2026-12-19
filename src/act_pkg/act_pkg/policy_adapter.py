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
