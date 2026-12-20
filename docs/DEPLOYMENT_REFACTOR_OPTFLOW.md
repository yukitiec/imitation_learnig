# Update for Runtime (Deployment) Files
- I need to update runtime files to accomodate optical flow-image including or not according to yaml file settings.
- Additionally, as revealed in `act_pkg` implementations, preprocessing and postprocessing should be separately performed.
- I will update runtime and evaluation files for `flow_pkg`.
	- I also check training pipeline to check whehter training properly handles data.
	- I guess `flow_pkg` already handles normalizeation and denormalization is properly handled, but just for censorships.
- Fourth, I will update `flow_pkg`.
- Regarding `flow_pkg`, not only optical flow computation but also refactoring of AsyncDP modules do I need in the same way as `diffusion_pkg`.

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
### `/flow_pkg/config/deploy_baseline.yaml`
```yaml
flow_inference_node:
  ros__parameters:
    policy_mode: baseline
    checkpoints:
    - /workspace/outputs/flow/baseline/seed_0/checkpoints/last/pretrained_model
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0 # 60 Hz
    prefetch_remaining: 4 # how many action is enough to compensate for sampling time. 110 ms -> 8 for action_steps _ 12
    maximum_sampling_latency_sec: 0.15
    image_size:
    - 512
    - 512
    maximum_image_age_sec: 0.1
    maximum_state_age_sec: 0.05
    physically_disabled: true

```
### `/flow_pkg/config/deploy_force_dreaming.yaml`
```yaml
flow_inference_node:
  ros__parameters:
    policy_mode: force_dreaming
    checkpoints:
    - /workspace/outputs/flow/force_dreaming/seed_0/checkpoints/last/pretrained_model
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0
    prefetch_remaining: 4 # how many action is enough to compensate for sampling time. 110 ms -> 8 for action_steps _ 12
    maximum_sampling_latency_sec: 0.15
    image_size:
    - 512
    - 512
    maximum_image_age_sec: 0.1
    maximum_state_age_sec: 0.05
    physically_disabled: true

```

### `/flow_pkg/config/deploy_force.yaml`
```yaml
flow_inference_node:
  ros__parameters:
    policy_mode: force_conditioned
    checkpoints:
    - /workspace/outputs/flow/force/seed_0/checkpoints/last/pretrained_model
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0 # how many action is enough to compensate for sampling time. 110 ms -> 8 for action_steps _ 12
    prefetch_remaining: 4 # p99 latency = 62 ms for ODE steps = 8. 
    # n_action_steps = 8 and prefetch_remainng=4. how many action is enough to compensate for sampling time. 110 ms -> 8 for action_steps _ 12
    maximum_sampling_latency_sec: 0.15
    image_size:
    - 512
    - 512
    maximum_image_age_sec: 0.1
    maximum_state_age_sec: 0.05
    physically_disabled: true

```

### `/flow_pkg/flow_pkg/evaluate_figures.py`
```python
"""Two-protocol Flow Matching evaluation with optional force-dreaming diagnostics.

Teacher-forced: independently resample each frame. Chunked replay: sample
once per execution block and consume the same chunk. Both use recorded
observations, so neither constitutes closed-loop robot evaluation.
"""
from __future__ import annotations
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .evaluation_references import References,raw_trajectories,derivative,filtered_velocity,integrate
from .evaluation_conditions import read_mapping,condition,hit_frames
from .evaluation_metrics import stats,fk_errors
from .evaluation_plots import boxplot, wrench_series_plot, wrench_error_boxplots
from .evaluation_wrench import evaluate_wrench


def write_csv(path,rows):
    if not rows:raise ValueError(f'No results: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def model_path(path):
    p=Path(path).expanduser().resolve()
    for candidate in (p,p/'pretrained_model'):
        if (candidate/'model.pt').is_file() and (candidate/'config.json').is_file():return candidate
    raise FileNotFoundError(f'Flow checkpoint not found: {p}')

def as_observation(sample,device,mode):
    keys=['state','left','right']+(['left_flow','right_flow'] if mode=='dis' else [])
    missing=[k for k in keys if k not in sample]
    if missing:raise KeyError(f'Missing observations: {missing}')
    return {k:sample[k].unsqueeze(0).to(device) for k in keys}

def sample_plan(model,obs,seed):
    generator=torch.Generator(device=obs['state'].device).manual_seed(seed)
    noise=torch.randn((1,model.config.horizon,6),device=obs['state'].device,generator=generator)
    return model.sample(obs['state'],obs['left'],obs['right'],noise=noise,
        left_flow=obs.get('left_flow'),right_flow=obs.get('right_flow'),
        return_force=model.config.force_dreaming)

def evaluate_with_figures(args):
    from .runner import read_config,dataset_from_config
    from .model import FlowPolicy
    cfg=read_config(args.config);ev=cfg['evaluation'];ds=cfg['dataset']
    references=References.from_dict(ev.get('references'))
    paths=ev['checkpoints']
    if len(paths)!=1:raise ValueError('Use one checkpoint per evaluation to avoid mixing policy trajectories')
    device=torch.device(ev.get('device','cuda'))
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    model=FlowPolicy.load(model_path(paths[0]),device).eval()
    if int(model.config.n_action_steps)<int(ev.get('execution_steps',8)):
        raise ValueError('execution_steps exceeds checkpoint n_action_steps')
    execution=int(ev.get('execution_steps',8));fps=float(ds.get('fps',60))
    seeds=[int(s) for s in ev.get('noise_seeds',[0,1,2,3,4])]
    if not seeds:raise ValueError('At least one noise seed required')
    dataset=dataset_from_config(cfg,model.config)
    grouped=defaultdict(list)
    for i in range(len(dataset)):
        item=dataset[i]
        if 'episode_index' not in item or 'frame_index' not in item:
            raise ValueError('FlowDataset must provide episode_index and frame_index')
        grouped[int(torch.as_tensor(item['episode_index']).item())].append(item)
    if len(grouped)!=24:raise ValueError(f'Expected 24 validation episodes, got {len(grouped)}')
    mapping=read_mapping(ev['positions_csv']);hits=hit_frames(ev['hit_csv'])
    output=Path(ev['output']).expanduser().resolve();root=output.parent
    if output.exists() and not ev.get('overwrite',False):raise FileExistsError(output)
    rows=[];episodes=[];distributions=defaultdict(list);episode_means=defaultdict(list)
    force_rows=[];latencies=[];impact_times={};wrench_reports=[]
    with torch.inference_mode():
      for raw_episode,internal in zip(range(101,125),sorted(grouped),strict=True):
        samples=sorted(grouped[internal],key=lambda s:int(torch.as_tensor(s['frame_index']).item()))
        frame_ids=[int(torch.as_tensor(s['frame_index']).item()) for s in samples]
        if frame_ids!=list(range(len(samples))):raise ValueError(f'Nonconsecutive frame indices: {raw_episode}')
        times,sources=raw_trajectories(Path(ds['raw_root']),raw_episode)
        if len(times)!=len(samples):raise ValueError(f'Raw/converted frame count mismatch: {raw_episode}')
        hit=hits[raw_episode]
        if hit not in frame_ids:raise ValueError(f'Impact frame absent: {raw_episode}')
        t_hit=times[hit];impact_times[raw_episode]=float(t_hit);group=condition(raw_episode);sub=f'{group}_{mapping[raw_episode]}'
        target_v=derivative(sources[references.action_prediction],times)
        accel_v=filtered_velocity(sources[references.acceleration],times,
                                  ev.get('target_velocity_lowpass_hz',5.0))
        target_acc=derivative(accel_v,times)
        for protocol in ('teacher_forced','chunked_replay'):
          predictions=[];wrench=[];wrench_predictions=[];wrench_targets=[];wrench_times=[]
          for i,sample in enumerate(samples):
            obs=as_observation(sample,device,model.config.image_processing_method)
            if protocol=='teacher_forced' or i%execution==0:
              plans=[];force_plans=[]
              for seed in seeds:
                if device.type=='cuda':torch.cuda.synchronize(device)
                start=time.perf_counter()
                output_plan=sample_plan(model,obs,seed+raw_episode*100003+i)
                if device.type=='cuda':torch.cuda.synchronize(device)
                latencies.append({'episode':raw_episode,'protocol':protocol,'frame':i,'seed':seed,
                                  'latency_ms':(time.perf_counter()-start)*1000})
                action,ft=output_plan if isinstance(output_plan,tuple) else (output_plan,None)
                plans.append(action[0].detach().cpu().numpy())
                if ft is not None:force_plans.append(ft[0].detach().cpu().numpy())
              action_plan=np.mean(plans,axis=0)
              ft_plan=np.mean(force_plans,axis=0) if force_plans else None
            # LeRobot-style action chunk extraction begins after observation history.
            offset=int(model.config.n_obs_steps)-1
            j=offset if protocol=='teacher_forced' else offset+i%execution
            if j>=len(action_plan):raise ValueError('Action chunk index exceeds horizon')
            predictions.append(action_plan[j])
            if ft_plan is not None:
              # A queued force forecast belongs to its original plan time.
              # Only score forecasts made at the current observation.
              wrench.append(ft_plan[0] if protocol=='teacher_forced' or i%execution==0 else None)
          velocity=np.asarray(predictions)
          if velocity.shape!=(len(times),6):raise ValueError('Invalid predicted velocities')
          reconstructed=integrate(sources[references.joint_angle_reconstruction][0],velocity,times)
          ee_pos,ee_ori=fk_errors(reconstructed,sources[references.joint_angle_reconstruction])
          measures={
            'action_velocity_mae_rad_s':np.mean(np.abs(velocity-target_v),axis=1),
            'joint_angle_mae_rad':np.mean(np.abs(reconstructed-sources[references.joint_angle_reconstruction]),axis=1),
            'ee_position_mm':ee_pos,'ee_orientation_deg':ee_ori,
            'acceleration_mae_rad_s2':np.mean(np.abs(derivative(velocity,times)-target_acc),axis=1),
            'gello_robot_tracking_mae_rad':np.mean(np.abs(sources['q_gello']-sources['q_robot']),axis=1)}
          if model.config.force_dreaming:
            if len(wrench)!=len(times):raise ValueError('Missing force forecasts')
            # Future wrench must be aligned at t+1, never compared with current t.
            for i in range(len(times)-1):
              if 'future_ft' not in samples[i]:raise ValueError('Missing force-dreaming future_ft')
              actual=torch.as_tensor(samples[i]['future_ft']).numpy()[0]
              if wrench[i] is None:continue
              predicted=np.asarray(wrench[i])
              if not np.isfinite(predicted).all():raise ValueError('Nonfinite wrench forecast')
              wrench_predictions.append(predicted)
              wrench_targets.append(actual)
              wrench_times.append(float(times[i+1]))
              force_rows.append({'episode':raw_episode,'protocol':protocol,'condition':group,
                'subsetting':sub,'target_frame':i+1,'time_s':float(times[i+1]),'hit_time_s':float(t_hit),
                **{f'{name}_error':float(predicted[k]-actual[k]) for k,name in enumerate(('fx','fy','fz','tx','ty','tz'))},
                'force_error_N':float(np.linalg.norm(predicted[:3]-actual[:3])),
                'torque_error_Nm':float(np.linalg.norm(predicted[3:]-actual[3:]))})
          if model.config.force_dreaming:
            if not wrench_times:
                raise ValueError(f'No valid force forecasts for {raw_episode} {protocol}')
            wt=np.asarray(wrench_times);wp=np.asarray(wrench_predictions);wy=np.asarray(wrench_targets)
            # Peak timing is only meaningful when the impact window is sampled.
            # Chunked replay produces sparse fresh forecasts (every 8 frames).
            wrench_reports.append({'episode':raw_episode,'protocol':protocol,
                'condition':group,'subsetting':sub,
                'metrics':evaluate_wrench(wt,wp,wy,float(t_hit))})
            wrench_series_plot(wt,wp,wy,float(t_hit),
                root/'figures'/'wrench'/f'episode_{raw_episode:06d}_{protocol}.png',
                f'Episode {raw_episode}: {protocol} future wrench at t+1')
          for window,mask in (('overall',np.ones(len(times),bool)),
                              ('impact_pm2s',np.abs(times-t_hit)<=2)):
            for metric,values in measures.items():
              selected=values[mask];s=stats(selected)
              episodes.append({'episode':raw_episode,'protocol':protocol,'condition':group,
                  'subsetting':sub,'window':window,'metric':metric,**s})
              for index in np.where(mask)[0]:
                rows.append({'episode':raw_episode,'protocol':protocol,'condition':group,
                    'subsetting':sub,'window':window,'metric':metric,'frame':int(index),
                    'time_s':float(times[index]),'value':float(values[index])})
              for key in ('holistic',group,sub):
                distributions[(protocol,window,metric,key)].extend(selected.tolist())
                episode_means[(protocol,window,metric,key)].append(float(selected.mean()))
          print(f'[Flow evaluation] {protocol} episode={raw_episode}',flush=True)
    write_csv(root/'frame_metrics.csv',rows);write_csv(root/'episode_metrics.csv',episodes)
    write_csv(root/'latency.csv',latencies)
    write_csv(root/'frame_distribution_summary.csv',[
        {'protocol':p,'window':w,'metric':m,'group':g,**stats(v)}
        for (p,w,m,g),v in sorted(distributions.items())])
    write_csv(root/'episode_balanced_summary.csv',[
        {'protocol':p,'window':w,'metric':m,'group':g,**stats(v)}
        for (p,w,m,g),v in sorted(episode_means.items())])
    if force_rows:
      write_csv(root/'wrench_frame_metrics.csv',force_rows)
      (root/'wrench_episode_metrics.json').write_text(
          json.dumps(wrench_reports,indent=2)+'\n',encoding='utf-8')
      wrench_error_boxplots(force_rows,root/'figures'/'wrench')
      fgroups=defaultdict(list)
      for r in force_rows:
        for window,inside in [('overall',True),('impact_pm0p5s',abs(r['time_s']-impact_times[r['episode']])<=.5)]:
          if inside:
            for metric in ('force_error_N','torque_error_Nm'):
              for group in ('holistic',r['condition'],r['subsetting']):fgroups[(r['protocol'],window,metric,group)].append(r[metric])
      write_csv(root/'wrench_group_summary.csv',[{'protocol':p,'window':w,'metric':m,'group':g,**stats(v)}
          for (p,w,m,g),v in sorted(fgroups.items())])
    for protocol in ('teacher_forced','chunked_replay'):
      for window in ('overall','impact_pm2s'):
        for metric,unit in [('joint_angle_mae_rad','rad'),('ee_position_mm','mm'),('ee_orientation_deg','deg')]:
          names=('seen_dark','unseen_normal','unseen_dark')
          boxplot({n:distributions[(protocol,window,metric,n)] for n in names},
                  f'{protocol} {window} {metric}',unit,root/'figures'/f'{protocol}_{window}_{metric}.png')
          subs=[f'{c}_{p}' for c,letters in zip(names,('abcd','efgh','efgh')) for p in letters]
          boxplot({n:distributions[(protocol,window,metric,n)] for n in subs},
                  f'{protocol} {window} 12 subsettings',unit,
                  root/'figures'/f'{protocol}_{window}_{metric}_12_subsettings.png')
    report={'episodes':24,'protocols':['teacher_forced','chunked_replay'],
       'references':vars(references),'execution_steps':execution,'noise_seeds':seeds,
       'checkpoint':str(model_path(paths[0])),'force_dreaming':bool(model.config.force_dreaming),
       'warning':'Offline recorded-observation evaluation, not closed-loop dynamics'}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report

```

### `/flow_pkg/flow_pkg/inference_node.py`
```python
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from touch_pkg.observation_buffer import ForceCalibrationConfig
from .observation_buffer import make_observation_buffer
from .policy_adapter import AsyncFlowPolicyAdapter, POLICY_MODES

DOF = 6


class FlowInferenceNode(Node):
    """Asynchronous flow inference with independent sensor/timer/service groups."""

    def __init__(self) -> None:
        super().__init__("flow_inference_node")
        self._sensor_group = ReentrantCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._service_group = MutuallyExclusiveCallbackGroup()
        self._policy_lock = Lock()

        self.checkpoint_paths = self._declare_checkpoint_paths()
        self.policy_mode = str(self.declare_parameter("policy_mode", "baseline").value)
        self.device = str(self.declare_parameter("device", "cuda").value)
        self.executor_threads = int(self.declare_parameter("executor_threads", 4).value)
        self.inference_rate_hz = float(self.declare_parameter("inference_rate_hz", 20.0).value)
        self.prefetch_remaining = int(self.declare_parameter("prefetch_remaining", 3).value)
        self.maximum_sampling_latency_sec = float(
            self.declare_parameter("maximum_sampling_latency_sec", 0.15).value
        )
        maximum_image_age = float(self.declare_parameter("maximum_image_age_sec", 0.10).value)
        maximum_state_age = float(self.declare_parameter("maximum_state_age_sec", 0.05).value)
        self.physically_disabled = bool(self.declare_parameter("physically_disabled", True).value)
        image_size = self._declare_image_size()
        wrench_topic = str(self.declare_parameter("wrench_topic", "/ur_ft").value)
        calibration = self._declare_calibration()
        self._validate(maximum_image_age, maximum_state_age, wrench_topic)

        self.adapter = AsyncFlowPolicyAdapter(
            self.checkpoint_paths,
            policy_mode=self.policy_mode,
            device=self.device,
            prefetch_remaining=self.prefetch_remaining,
        )
        self.buffer = make_observation_buffer(
            self,
            state_mode=self.policy_mode,
            image_size=image_size,
            maximum_image_age_sec=maximum_image_age,
            maximum_state_age_sec=maximum_state_age,
            wrench_topic=wrench_topic,
            calibration=calibration,
            callback_group=self._sensor_group,
        )
        self.raw_publisher = self.create_publisher(Float64MultiArray, "/learned_qdot_raw", 10)
        self.uncertainty_publisher = self.create_publisher(Float64MultiArray, "/learning_uncertainty", 10)
        self.status_publisher = self.create_publisher(String, "/learning_controller/status", 10)
        self.reset_service = self.create_service(
            Trigger,
            "/flow_policy/reset",
            self._reset,
            callback_group=self._service_group,
        )
        self.last_snapshot_stamp_ns: int | None = None
        self.timer = self.create_timer(
            1.0 / self.inference_rate_hz,
            self._infer,
            callback_group=self._timer_group,
        )

        margin_ms = self.prefetch_remaining / self.inference_rate_hz * 1000.0
        self._publish_status("PREFILLING")
        self.get_logger().warning(
            "Flow publishes /learned_qdot_raw only; keep the command filter disarmed during profiling."
        )
        self.get_logger().info(
            f"mode={self.policy_mode}, executor_threads={self.executor_threads}, "
            f"prefetch_remaining={self.prefetch_remaining}, "
            f"handoff_margin_ms={margin_ms:.1f}, ODE_steps={self.adapter.num_inference_steps}"
        )

    def _declare_checkpoint_paths(self) -> tuple[str, ...]:
        parameter = self.declare_parameter(
            "checkpoints",
            Parameter.Type.STRING_ARRAY,
            descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING_ARRAY),
        )
        values = tuple(str(value).strip() for value in parameter.value)
        if not values or any(not value for value in values):
            raise ValueError("checkpoints must contain non-empty paths")
        missing = [value for value in values if not Path(value).expanduser().resolve().is_dir()]
        if missing:
            raise FileNotFoundError("Missing checkpoints: " + ", ".join(missing))
        return values

    def _declare_image_size(self) -> tuple[int, int]:
        values = list(self.declare_parameter("image_size", [512, 512]).value)
        if len(values) != 2 or any(int(value) <= 0 for value in values):
            raise ValueError("image_size must be [width, height]")
        return int(values[0]), int(values[1])

    def _declare_calibration(self) -> ForceCalibrationConfig:
        return ForceCalibrationConfig(
            samples=int(self.declare_parameter("ft_calibration_samples", 60).value),
            clip_force_newton=float(self.declare_parameter("clip_force_newton", 200.0).value),
            clip_torque_newton_meter=float(self.declare_parameter("clip_torque_newton_meter", 20.0).value),
            maximum_std_force_newton=float(self.declare_parameter("calibration_max_force_std", 0.5).value),
            maximum_std_torque_newton_meter=float(self.declare_parameter("calibration_max_torque_std", 0.05).value),
        )

    def _validate(self, image_age: float, state_age: float, wrench_topic: str) -> None:
        if self.policy_mode not in POLICY_MODES:
            raise ValueError(f"Invalid policy_mode: {self.policy_mode}")
        if self.executor_threads < 2:
            raise ValueError("executor_threads must be at least 2")
        for name, value in {
            "inference_rate_hz": self.inference_rate_hz,
            "maximum_sampling_latency_sec": self.maximum_sampling_latency_sec,
            "maximum_image_age_sec": image_age,
            "maximum_state_age_sec": state_age,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not wrench_topic.startswith("/"):
            raise ValueError("wrench_topic must be absolute")
        margin = self.prefetch_remaining / self.inference_rate_hz
        if self.maximum_sampling_latency_sec > margin:
            self.get_logger().warning(
                f"Sampling limit {self.maximum_sampling_latency_sec:.3f}s exceeds "
                f"look-ahead margin {margin:.3f}s; handoff gaps are possible."
            )

    def _publish_status(self, state: str, **fields: Any) -> None:
        message = String()
        message.data = json.dumps(
            {"state": state, "policy_mode": self.policy_mode, **fields},
            sort_keys=True,
            allow_nan=False,
        )
        self.status_publisher.publish(message)

    def _reset(self, request: Trigger.Request, response: Trigger.Response):
        del request
        with self._policy_lock:
            self.adapter.reset()
            self.last_snapshot_stamp_ns = None
            if hasattr(self.buffer, "reset_calibration"):
                self.buffer.reset_calibration()
        response.success = True
        response.message = "Asynchronous flow queues and calibration reset"
        self._publish_status("RESET")
        return response

    @staticmethod
    def _vector(value: Any, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (DOF,) or not np.isfinite(vector).all():
            raise RuntimeError(f"Invalid {name}: {vector.shape}")
        return vector

    def _infer(self) -> None:
        try:
            observation = self.buffer.snapshot()
            with self._policy_lock:
                if observation.stamp_ns == self.last_snapshot_stamp_ns:
                    return
                result = self.adapter.tick(observation)
                self.last_snapshot_stamp_ns = observation.stamp_ns

            latency = result.sampling_latency_sec
            if latency is not None and latency > self.maximum_sampling_latency_sec:
                self._publish_status(
                    "SAMPLING_OVERRUN",
                    sampling_latency_ms=latency * 1000.0,
                    queue_remaining=result.remaining,
                    worker_running=result.worker_running,
                )
            if result.action is None:
                self._publish_status(
                    "HANDOFF_MISSED" if result.handoff_missed else "PREFILLING",
                    queue_remaining=0,
                    worker_running=result.worker_running,
                    sampling_latency_ms=None if latency is None else latency * 1000.0,
                )
                return

            action = self._vector(result.action, "action")
            uncertainty = self._vector(result.uncertainty, "uncertainty")
            raw = Float64MultiArray()
            sigma = Float64MultiArray()
            raw.data = action.tolist()
            sigma.data = uncertainty.tolist()
            self.raw_publisher.publish(raw)
            self.uncertainty_publisher.publish(sigma)
            self._publish_status(
                "INFERENCE_OK_DISABLED" if self.physically_disabled else "INFERENCE_OK_RAW_ONLY",
                queue_remaining=result.remaining,
                worker_running=result.worker_running,
                sampling_latency_ms=None if latency is None else latency * 1000.0,
                image_age_ms=float(observation.image_age_sec) * 1000.0,
                state_age_ms=float(observation.state_age_sec) * 1000.0,
            )
        except Exception as error:
            fields: dict[str, Any] = {"reason": str(error)}
            if hasattr(self.buffer, "calibration_progress"):
                count, required = self.buffer.calibration_progress
                fields["calibration"] = f"{count}/{required}"
            self._publish_status("INFERENCE_BLOCKED", **fields)
            self.get_logger().warning(f"Inference blocked: {error}")

    def destroy_node(self):
        with self._policy_lock:
            self.adapter.close()
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: FlowInferenceNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        node = FlowInferenceNode()
        executor = MultiThreadedExecutor(num_threads=node.executor_threads)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=5.0)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

```

### `/flow_pkg/flow_pkg/model.py`
```python
"""Conditional flow matching with separate LeRobot RGB encoders and temporal U-Net."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import torch
from torch import nn
import torch.nn.functional as F
from .normalization import MeanStdNormalizer
from .lerobot_vision import LeRobotVisionEncoder
from .lerobot_backbone import LeRobotConditionalUNet

@dataclass
class FlowConfig:
    state_dim: int = 6
    action_dim: int = 6
    horizon: int = 32
    n_obs_steps: int = 2
    n_action_steps: int = 6
    hidden_dim: int = 256
    image_dim: int = 128  # legacy compatibility
    layers: int = 4  # legacy compatibility
    ode_steps: int = 16
    force_dreaming: bool = False
    architecture: str = 'lerobot_conditional_unet1d'
    unet_down_dims: tuple[int, ...] = (128, 256, 512)
    unet_kernel_size: int = 5
    unet_groups: int = 8
    time_embed_dim: int = 128
    force_hidden_dim: int = 256
    force_action_detach: bool = False  # legacy compatibility; unused
    normalization_mode: str = 'MIN_MAX'
    vision_backbone: str = 'resnet18'
    image_size: tuple[int, int] = (512, 512)
    separate_rgb_encoders: bool = False
    shared_image_encoder: bool = True
    image_processing_method: str = "none"
    pretrained_backbone_weights: str | None = 'ResNet18_Weights.IMAGENET1K_V1'
    use_group_norm: bool = False
    spatial_softmax_num_keypoints: int = 32

    def validate(self):
        if self.state_dim not in (6, 12) or self.action_dim != 6:
            raise ValueError('Expected 6D/12D state and 6D actions')
        if self.architecture != 'lerobot_conditional_unet1d':
            raise ValueError('Only LeRobot temporal U-Net is supported')
        if not (1 <= self.n_action_steps <= self.horizon) or self.n_obs_steps < 1:
            raise ValueError('Invalid action/observation horizons')
        if self.ode_steps < 1 or self.hidden_dim < 1 or self.force_hidden_dim < 1:
            raise ValueError('Invalid model dimensions')
        if self.normalization_mode.upper() != 'MIN_MAX':
            raise ValueError('This parity configuration requires MIN_MAX state/action')
        if self.image_processing_method not in ('none', 'dis'):
            raise ValueError('image_processing_method must be none or dis')
        if self.shared_image_encoder == self.separate_rgb_encoders:
            raise ValueError('Choose shared_image_encoder or separate_rgb_encoders')
        if len(self.unet_down_dims) < 2 or any(d % self.unet_groups for d in self.unet_down_dims):
            raise ValueError('Invalid U-Net channels')

class ObservationForceHead(nn.Module):
    """Future wrench is predicted only from current observation conditioning."""
    def __init__(self, condition_dim, horizon, hidden):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(nn.Linear(condition_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, horizon*6))

    def forward(self, condition):
        return self.net(condition).reshape(-1, self.horizon, 6)

class FlowPolicy(nn.Module):
    def __init__(self, config: FlowConfig):
        super().__init__()
        config.validate()
        self.config = config
        # Diagnostic values are overwritten on every training forward.
        self.last_R_F = torch.tensor(0.0)
        self.last_weighted_force = torch.tensor(0.0)
        self.normalizer = MeanStdNormalizer(config.state_dim, config.action_dim,
                                            mode=config.normalization_mode)
        vision_kwargs = dict(image_size=tuple(config.image_size), backbone=config.vision_backbone,
                             pretrained_backbone_weights=config.pretrained_backbone_weights,
                             use_group_norm=config.use_group_norm,
                             spatial_softmax_num_keypoints=config.spatial_softmax_num_keypoints)
        self.left_image_encoder = LeRobotVisionEncoder(**vision_kwargs)
        self.right_image_encoder = (self.left_image_encoder if config.shared_image_encoder
                                    else LeRobotVisionEncoder(**vision_kwargs))
        self.left_flow_encoder = (self.left_image_encoder if config.shared_image_encoder
                                  else LeRobotVisionEncoder(**vision_kwargs)) if config.image_processing_method == 'dis' else None
        self.right_flow_encoder = (self.left_image_encoder if config.shared_image_encoder
                                   else LeRobotVisionEncoder(**vision_kwargs)) if config.image_processing_method == 'dis' else None
        visual_dim = self.left_image_encoder.feature_dim
        if visual_dim != self.right_image_encoder.feature_dim:
            raise ValueError('Camera feature dimensions differ')
        raw_dim = config.n_obs_steps*(config.state_dim + (4 if config.image_processing_method == "dis" else 2)*visual_dim)
        self.observation_encoder = nn.Sequential(nn.Linear(raw_dim, config.hidden_dim), nn.SiLU())
        self.unet = LeRobotConditionalUNet(
            action_dim=config.action_dim, global_cond_dim=config.hidden_dim,
            horizon=config.horizon, n_obs_steps=config.n_obs_steps,
            n_action_steps=config.n_action_steps, down_dims=tuple(config.unet_down_dims),
            kernel_size=config.unet_kernel_size, n_groups=config.unet_groups,
            time_embed_dim=config.time_embed_dim)
        self.force_head = (ObservationForceHead(config.hidden_dim, config.horizon,
                                               config.force_hidden_dim)
                           if config.force_dreaming else None)

    def encode(self, state, left, right, left_flow=None, right_flow=None):
        if state.ndim != 3 or state.shape[1:] != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(f'Invalid state history {tuple(state.shape)}')
        b, s, _ = state.shape
        features = [state]
        pairs = [(left, self.left_image_encoder), (right, self.right_image_encoder)]
        if self.config.image_processing_method == 'dis':
            if left_flow is None or right_flow is None:
                raise ValueError('DIS requires both optical flow cameras')
            pairs.extend(((left_flow, self.left_flow_encoder), (right_flow, self.right_flow_encoder)))
        for image, encoder in pairs:
            if image.ndim != 5 or image.shape[:3] != (b, s, 3):
                raise ValueError(f'Invalid RGB history {tuple(image.shape)}')
            features.append(encoder(image.reshape(-1, *image.shape[-3:])).reshape(b, s, -1))
        return self.observation_encoder(torch.cat(features, dim=-1).reshape(b, -1))

    def velocity(self, x, t, condition):
        return self.unet(x, t, condition)

    def predict_force(self, condition):
        if self.force_head is None:
            raise RuntimeError('Force head is disabled')
        return self.normalizer.denormalize_force(self.force_head(condition))

    def forward(self, state, left, right, action, *, future_ft=None, force_weight=0., left_flow=None, right_flow=None,
                action_mask=None, force_mask=None):
        self.normalizer.require_fitted()
        target = self.normalizer.normalize_action(action)
        condition = self.encode(self.normalizer.normalize_state(state), left, right, left_flow, right_flow)
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        xt = (1-t[:, None, None])*noise+t[:, None, None]*target
        loss_elements = (self.velocity(xt, t, condition)-(target-noise)).square()
        if action_mask is None:
            flow_loss = loss_elements.mean()
        else:
            mask = action_mask.to(loss_elements.dtype).unsqueeze(-1)
            flow_loss = (loss_elements*mask).sum()/(mask.sum()*target.shape[-1]).clamp_min(1)
        force_loss = flow_loss.new_zeros(())
        if self.force_head is None and force_weight != 0:
            raise ValueError('force_weight must be zero when force dreaming is disabled')
        if self.force_head is not None:
            if future_ft is None:
                raise ValueError('future_ft is required for force dreaming')
            forecast = self.force_head(condition)
            target_ft = self.normalizer.normalize_force(future_ft)
            element = F.smooth_l1_loss(forecast, target_ft, reduction='none')
            if force_mask is None:
                force_loss = element.mean()
            else:
                mask = force_mask.to(element.dtype).unsqueeze(-1)
                force_loss = (element*mask).sum()/(mask.sum()*6).clamp_min(1)
        weighted_force = float(force_weight) * force_loss
        self.last_R_F = (weighted_force.detach() / flow_loss.detach().abs().clamp_min(1e-8))
        self.last_weighted_force = weighted_force.detach()
        return flow_loss + weighted_force, flow_loss.detach(), force_loss.detach()

    def loss(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def sample(self, state, left, right, *, steps=None, noise=None, return_force=False, left_flow=None, right_flow=None):
        self.normalizer.require_fitted()
        condition = self.encode(self.normalizer.normalize_state(state), left, right, left_flow, right_flow)
        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        x = torch.randn(shape, dtype=state.dtype, device=state.device) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f'Invalid noise shape {tuple(x.shape)}')
        count = self.config.ode_steps if steps is None else int(steps)
        if count < 1:
            raise ValueError('ODE steps must be positive')
        for i in range(count):
            t = torch.full((shape[0],), i/count, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, condition)/count
        actions = self.normalizer.denormalize_action(x)
        if return_force:
            return actions, self.predict_force(condition)
        return actions

    def save(self, directory):
        self.normalizer.require_fitted()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory/'model.pt')
        (directory/'config.json').write_text(json.dumps(asdict(self.config), indent=2))

    @classmethod
    def load(cls, directory, device='cpu'):
        directory = Path(directory)
        config = FlowConfig(**json.loads((directory/'config.json').read_text()))
        model = cls(config)
        model.load_state_dict(torch.load(directory/'model.pt', map_location='cpu', weights_only=True), strict=True)
        model.normalizer.require_fitted()
        return model.to(device).eval()

```

### `/flow_pkg/flow_pkg/normalization.py`
```python
"""Checkpoint-persistent LeRobot-style MIN_MAX state/action scaling."""
from __future__ import annotations
import torch
from torch import nn

class MeanStdNormalizer(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, mode: str = 'MIN_MAX', epsilon: float = 1e-6):
        super().__init__()
        self.mode = mode.upper()
        self.epsilon = epsilon
        if self.mode not in ('MIN_MAX', 'MEAN_STD'):
            raise ValueError(self.mode)
        for name, size in [('state', state_dim), ('action', action_dim), ('force', 6)]:
            for field, fill in [('mean', 0.), ('std', 1.), ('min', 0.), ('max', 1.)]:
                self.register_buffer(f'{name}_{field}', torch.full((size,), fill))
        self.register_buffer('fitted', torch.tensor(False))

    @torch.no_grad()
    def fit(self, *, state_mean, state_std, action_mean, action_std, force_mean=None,
            force_std=None, state_min=None, state_max=None, action_min=None,
            action_max=None, force_min=None, force_max=None):
        values = {'state_mean': state_mean, 'state_std': state_std,
                  'action_mean': action_mean, 'action_std': action_std,
                  'force_mean': force_mean, 'force_std': force_std,
                  'state_min': state_min, 'state_max': state_max,
                  'action_min': action_min, 'action_max': action_max,
                  'force_min': force_min, 'force_max': force_max}
        if self.mode == 'MIN_MAX':
            for key in ('state_min', 'state_max', 'action_min', 'action_max'):
                if values[key] is None:
                    raise ValueError(f'Missing required MIN_MAX statistic: {key}')
        for name, value in values.items():
            if value is None:
                continue
            target = getattr(self, name)
            tensor = torch.as_tensor(value, dtype=target.dtype, device=target.device)
            if tensor.shape != target.shape or not torch.isfinite(tensor).all():
                raise ValueError(f'Invalid {name}: {tuple(tensor.shape)}')
            if name.endswith('_std'):
                tensor = tensor.clamp_min(self.epsilon)
            target.copy_(tensor)
        for name in ('state', 'action'):
            if torch.any(getattr(self, name+'_max') < getattr(self, name+'_min')):
                raise ValueError(f'{name} maximum below minimum')
        self.fitted.fill_(True)

    def require_fitted(self):
        if not bool(self.fitted.item()):
            raise RuntimeError('Normalization statistics not fitted')

    def _transform(self, x, name, inverse=False):
        self.require_fitted()
        if name == 'force' or self.mode == 'MEAN_STD':
            mean, std = getattr(self, name+'_mean'), getattr(self, name+'_std')
            return x * std + mean if inverse else (x-mean)/std
        lo, hi = getattr(self, name+'_min'), getattr(self, name+'_max')
        span = hi-lo
        if inverse:
            return (x+1)*span/2+lo
        return torch.where(span > self.epsilon,
                           2*(x-lo)/span.clamp_min(self.epsilon)-1,
                           torch.zeros_like(x))

    def normalize_state(self, x): return self._transform(x, 'state')
    def normalize_action(self, x): return self._transform(x, 'action')
    def denormalize_action(self, x): return self._transform(x, 'action', True)
    def normalize_force(self, x): return self._transform(x, 'force')
    def denormalize_force(self, x): return self._transform(x, 'force', True)

```

### `/flow_pkg/flow_pkg/observation_buffer.py`
```python
from __future__ import annotations

from typing import Protocol, runtime_checkable

from act_pkg.observation_buffer import ObservationBuffer, ObservationSnapshot
from touch_pkg.observation_buffer import ForceCalibrationConfig, ForceObservationBuffer

POLICY_MODES = ("baseline", "force_conditioned", "force_dreaming")


@runtime_checkable
class DiffusionObservationBuffer(Protocol):
    def snapshot(self) -> ObservationSnapshot: ...


def make_observation_buffer(
    node,
    *,
    state_mode: str,
    image_size: tuple[int, int],
    maximum_image_age_sec: float,
    maximum_state_age_sec: float,
    wrench_topic: str,
    calibration: ForceCalibrationConfig,
    callback_group=None,
) -> DiffusionObservationBuffer:
    if state_mode not in POLICY_MODES:
        raise ValueError(f"state_mode must be one of {POLICY_MODES}")
    if state_mode == "baseline":
        return ObservationBuffer(
            node,
            image_size=image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            use_ee_pose=False,
            use_ee_twist=False,
            use_ft=False,
            callback_group=callback_group,
        )
    return ForceObservationBuffer(
        node,
        image_size=image_size,
        maximum_image_age_sec=maximum_image_age_sec,
        maximum_state_age_sec=maximum_state_age_sec,
        calibration=calibration,
        wrench_topic=wrench_topic,
        callback_group=callback_group,
    )

```

### `/flow_pkg/flow_pkg/policy_adapter.py`
```python
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np
import torch
from act_pkg.observation_buffer import ObservationSnapshot
from .model import FlowPolicy

POLICY_MODES = ('baseline', 'force_conditioned', 'force_dreaming')


@dataclass(frozen=True)
class TickResult:
    action: np.ndarray | None
    uncertainty: np.ndarray | None
    remaining: int
    worker_running: bool
    sampling_latency_sec: float | None
    handoff_missed: bool
    generation: int


class AsyncFlowPolicyAdapter:
    def __init__(self, checkpoints, *, policy_mode, device='cuda', prefetch_remaining=3):
        if policy_mode not in POLICY_MODES:
            raise ValueError(policy_mode)
        self.device = torch.device(device)
        self.items = [FlowPolicy.load(p, self.device) for p in checkpoints]
        if not self.items:
            raise ValueError('No flow checkpoints')
        configs = [m.config for m in self.items]
        if any(c != configs[0] for c in configs):
            raise ValueError('Ensemble model configurations differ')
        self.config = configs[0]
        if self.config.state_dim != (6 if policy_mode == 'baseline' else 12):
            raise ValueError('Checkpoint state dimension does not match policy mode')
        self.n_action_steps = self.config.n_action_steps
        self.num_inference_steps = self.config.ode_steps
        if not 1 <= prefetch_remaining < self.n_action_steps:
            raise ValueError('Invalid prefetch_remaining')
        self.prefetch_remaining = prefetch_remaining
        self._history = deque(maxlen=self.config.n_obs_steps)
        self._actions = deque()
        self._uncertainties = deque()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='flow-gpu')
        self._future = None
        self._pending = None
        self._generation = 0
        self._latency = None
        self._has_executed = False
        self._lock = RLock()

    def _frame(self, observation):
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.config.state_dim,):
            raise ValueError('Invalid state shape')
        images = []
        for image in (observation.left_rgb, observation.right_rgb):
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError('Invalid RGB image')
            images.append(torch.from_numpy(np.ascontiguousarray(image).copy()).permute(2, 0, 1).float() / 255)
        return torch.from_numpy(state.copy()), images[0], images[1]

    def _worker(self, history, stamp, generation):
        started = perf_counter()
        state = torch.stack([f[0] for f in history])[None].to(self.device)
        left = torch.stack([f[1] for f in history])[None].to(self.device)
        right = torch.stack([f[2] for f in history])[None].to(self.device)
        with torch.inference_mode():
            predictions = [model.sample(state, left, right)[:, :self.n_action_steps].cpu().numpy()[0]
                           for model in self.items]
        samples = np.stack(predictions)
        return (samples.mean(axis=0), samples.std(axis=0), perf_counter() - started, generation)

    def _submit(self, stamp):
        if self._future is not None or self._pending is not None:
            return
        history = list(self._history)
        while len(history) < self.config.n_obs_steps:
            history.insert(0, history[0])
        self._future = self._executor.submit(self._worker, history, stamp, self._generation)

    def tick(self, observation: ObservationSnapshot):
        with self._lock:
            self._history.append(self._frame(observation))
            if self._future is not None and self._future.done():
                result = self._future.result()
                self._future = None
                if result[3] == self._generation:
                    self._pending = result
                    self._latency = result[2]
            if not self._actions and self._pending is not None:
                actions, uncertainty, _, _ = self._pending
                self._actions.extend(actions.copy())
                self._uncertainties.extend(uncertainty.copy())
                self._pending = None
            if not self._actions:
                self._submit(observation.stamp_ns)
                return TickResult(None, None, 0, self._future is not None,
                                  self._latency, self._has_executed, self._generation)
            if len(self._actions) <= self.prefetch_remaining:
                self._submit(observation.stamp_ns)
            action = self._actions.popleft()
            uncertainty = self._uncertainties.popleft()
            self._has_executed = True
            return TickResult(action, uncertainty, len(self._actions),
                              self._future is not None, self._latency, False, self._generation)

    def reset(self):
        with self._lock:
            self._generation += 1
            self._history.clear()
            self._actions.clear()
            self._uncertainties.clear()
            self._pending = None
            if self._future is not None:
                self._future.cancel()
            self._future = None
            self._has_executed = False

    def close(self):
        self._executor.shutdown(wait=True, cancel_futures=True)

```

### `/flow_pkg/flow_pkg/runner.py`
```python
"""Flow Matching training, checkpoint management, and offline evaluation.

The custom PyTorch loop owns its output directory. Best checkpoint selection
uses rolling training loss at saved steps; it is NOT validation selection.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from .data import FlowDataset
from .model import FlowConfig, FlowPolicy
from .statistics import fit_training_stats, write_stats


def read_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError('YAML root must be a mapping')
    return value


def policy_from_config(cfg: dict[str, Any]) -> FlowConfig:
    policy = dict(cfg['policy'])
    processing = cfg['dataset'].get('image_processing', {})
    mode = processing.get('method', 'none') if processing.get('enabled', False) else 'none'
    if mode not in ('none', 'dis'):
        raise ValueError('Only none and dis are supported')
    policy['image_processing_method'] = mode
    shared = bool(policy.get('shared_image_encoder', not policy.get('separate_rgb_encoders', False)))
    policy['shared_image_encoder'] = shared
    policy['separate_rgb_encoders'] = not shared
    config = FlowConfig(**policy)
    config.validate()
    return config


def dataset_from_config(cfg, model_config):
    data = cfg['dataset']
    return FlowDataset(data['repo_id'], data['root'], model_config, fps=int(data.get('fps', 60)))


def initialize_wandb(cfg, seed, root):
    training = cfg['training']
    enabled = training.get('wandb', False)
    if not isinstance(enabled, bool):
        raise ValueError('training.wandb must be boolean')
    if not enabled:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError('Install wandb or set training.wandb=false') from exc
    mode = training.get('wandb_mode', 'online')
    if mode not in ('online', 'offline', 'disabled'):
        raise ValueError('wandb_mode must be online/offline/disabled')
    return wandb.init(project=training.get('wandb_project', 'ur5e_flow'),
                      entity=training.get('wandb_entity'),
                      name=training.get('wandb_run_name') or f'{root.parent.name}_seed_{seed}',
                      mode=mode, dir=str(root), config={**cfg, 'seed': seed})


def prepare_training_batch(batch, device, force_dreaming, mode):
    keys = ('state', 'left', 'right', 'action')
    missing = [key for key in keys if key not in batch]
    if missing:
        raise KeyError(f'Missing training keys: {missing}')
    data = {key: batch[key].to(device, non_blocking=True) for key in keys}
    if mode == 'dis':
        for key in ('left_flow', 'right_flow'):
            if key not in batch:
                raise KeyError(f'Missing DIS image key: {key}')
            data[key] = batch[key].to(device, non_blocking=True)
    if force_dreaming:
        if 'future_ft' not in batch:
            raise KeyError('force_dreaming requires future_ft')
        data['future_ft'] = batch['future_ft'].to(device, non_blocking=True)
    for key in ('action_valid', 'force_valid'):
        if key in batch:
            data[key] = batch[key].to(device, non_blocking=True)
    return data


def checkpoint_path(root: Path, step: int) -> Path:
    if step < 1:
        raise ValueError('Checkpoint step must be positive')
    return root / 'checkpoints' / f'{step:06d}'


def save_checkpoint(model, root, step):
    """Save a numbered checkpoint before making it eligible for selection."""
    destination = checkpoint_path(root, step) / 'pretrained_model'
    destination.mkdir(parents=True, exist_ok=False)
    model.save(destination)
    if not any(destination.iterdir()):
        raise RuntimeError(f'Model save produced no files: {destination}')
    print(f'[Checkpoint] {destination}', flush=True)


def update_checkpoint_link(root: Path, name: str, step: int) -> None:
    """Atomically repoint a symlink to an existing numbered checkpoint."""
    if name not in ('best', 'last'):
        raise ValueError('Only best and last checkpoint links are supported')
    checkpoints = root / 'checkpoints'
    numbered = checkpoint_path(root, step)
    if not (numbered / 'pretrained_model').is_dir():
        raise FileNotFoundError(f'Incomplete numbered checkpoint: {numbered}')
    link = checkpoints / name
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f'Refusing to replace non-symlink: {link}')
    pending = checkpoints / f'{name}_pending'
    if pending.is_symlink():
        pending.unlink()
    elif pending.exists():
        raise FileExistsError(f'Unexpected pending checkpoint path: {pending}')
    pending.symlink_to(numbered.name, target_is_directory=True)
    os.replace(pending, link)


def save_best_checkpoint(model, root: Path, step: int, score: float, metric: str,
                         window_steps: int = 100) -> None:
    """Select an existing checkpoint without saving duplicate model weights.

    The model parameter is retained for compatibility with existing callers.
    Scores are rolling training losses, not held-out validation metrics.
    """
    if not math.isfinite(score) or window_steps < 1:
        raise ValueError('Invalid best checkpoint score/window')
    update_checkpoint_link(root, 'best', step)
    report = {'step': step, 'metric': metric, 'score': score,
              'window_steps': window_steps,
              'selection_source': 'rolling_training_loss',
              'warning': 'Not a validation-selected checkpoint'}
    checkpoints = root / 'checkpoints'
    pending = checkpoints / 'best_metric.pending.json'
    pending.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    os.replace(pending, checkpoints / 'best_metric.json')
    print(f'[Best] step={step} {metric}={score:.6f}', flush=True)


def prepare_output(root: Path, seed: int, overwrite: bool, dry_run: bool) -> None:
    """Reject unsafe output paths and avoid modifying disk on dry runs."""
    if seed < 0 or root.name != f'seed_{seed}' or root.is_symlink():
        raise ValueError(f'Unsafe output directory: {root}')
    if root.exists():
        if dry_run:
            print(f'[Dry run] Preserving {root}')
            return
        if not overwrite:
            raise FileExistsError(f'{root} exists; use --overwrite')
        if not root.is_dir():
            raise ValueError(f'Output is not a directory: {root}')
        shutil.rmtree(root)
    if not dry_run:
        root.mkdir(parents=True, exist_ok=False)


def train(args):
    if args.seed < 0:
        raise ValueError('Seed must be nonnegative')
    cfg = read_config(args.config)
    policy_config = policy_from_config(cfg)
    training = cfg['training']
    steps = int(args.max_steps if args.max_steps is not None else training['steps'])
    batch_size = int(training.get('batch_size', 16))
    workers = int(training.get('num_workers', 2))
    lr = float(training.get('lr', 1e-4))
    # CLI lambda takes precedence without modifying the original YAML file.
    weight = float(args.lambda_force if args.lambda_force is not None else
                   training.get('lambda_force', 0.001 if policy_config.force_dreaming else 0.0))
    if args.lambda_force is not None and not policy_config.force_dreaming:
        raise ValueError('--lambda-force requires policy.force_dreaming=true')
    cfg['training']['lambda_force'] = weight
    grad_clip = float(training.get('grad_clip_norm', 1.0))
    # Prefer primary action/flow loss over auxiliary force loss for selection.
    best_metric = str(training.get('best_metric', 'flow_loss'))
    if best_metric not in ('flow_loss', 'total_loss'):
        raise ValueError('training.best_metric must be flow_loss or total_loss')
    selection_window = int(training.get('best_window_steps', 100))
    log_every = int(training.get('log_every_steps', 100))
    checkpoint_every = int(training.get('checkpoint_every_steps', 5000))
    if min(steps, batch_size, selection_window, log_every, checkpoint_every) < 1 or workers < 0:
        raise ValueError('Invalid training counts')
    if not all(math.isfinite(v) and v > 0 for v in (lr, grad_clip)):
        raise ValueError('Invalid optimizer parameters')
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('lambda_force must be finite and nonnegative')
    device = torch.device(training.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    output_base = Path(cfg['output']['directory']).expanduser().resolve()
    # Force-dreaming lambda sweeps must never overwrite one another.
    if policy_config.force_dreaming:
        output_base = output_base / f'lambda_{weight:g}'
    root = output_base / f'seed_{args.seed}'
    # A true dry run must not initialize the dataset, train, or remove outputs.
    if getattr(args, 'dry_run', False):
        prepare_output(root, args.seed, args.overwrite, True)
        print(f'[Dry run] Output: {root}; steps={steps}; batch_size={batch_size}')
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dataset = dataset_from_config(cfg, policy_config)
    if len(dataset) < batch_size:
        raise ValueError('Dataset smaller than batch size')
    prepare_output(root, args.seed, args.overwrite, False)
    # Record effective lambda and all training settings for reproducibility.
    with (root / 'training_config.yaml').open('w', encoding='utf-8') as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False)
    model = FlowPolicy(policy_config)
    if policy_config.shared_image_encoder:
        assert model.left_image_encoder is model.right_image_encoder
        if policy_config.image_processing_method == 'dis':
            assert model.left_flow_encoder is model.left_image_encoder
            assert model.right_flow_encoder is model.left_image_encoder
    stats = fit_training_stats(model, dataset)
    write_stats(root / 'training_normalization_stats.json', stats)
    model = model.to(device).train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == 'cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_window = deque(maxlen=selection_window)
    best_score = float('inf')
    run = initialize_wandb(cfg, args.seed, root)
    start = time.perf_counter()
    interval = start
    seen = 0
    iterator = iter(loader)
    try:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            data = prepare_training_batch(batch, device, policy_config.force_dreaming,
                                          policy_config.image_processing_method)
            seen += data['state'].shape[0]
            optimizer.zero_grad(set_to_none=True)
            total, flow, force = model(
                data['state'], data['left'], data['right'], data['action'],
                left_flow=data.get('left_flow'), right_flow=data.get('right_flow'),
                future_ft=data.get('future_ft'), force_weight=weight,
                action_mask=data.get('action_valid'), force_mask=data.get('force_valid'))
            if not all(bool(torch.isfinite(x).all()) for x in (total, flow, force)):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip,
                                                  error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % log_every == 0 or step == steps:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                weighted = float(model.last_weighted_force.item())
                ratio = float(model.last_R_F.item())
                metrics = {'train/loss': float(total.detach().item()),
                    'train/flow_loss': float(flow.detach().item()),
                    'train/force_loss': float(force.detach().item()),
                    'loss/weighted_force': weighted, 'loss/R_F': ratio,
                    'train/lambda_force': weight, 'train/grad_norm': float(norm.item()),
                    'train/learning_rate': lr,
                    'train/samples_per_second': seen / max(now - interval, 1e-9),
                    'train/elapsed_seconds': now - start}
                print(f'step={step}/{steps} flow={metrics["train/flow_loss"]:.6f} '
                      f'force={metrics["train/force_loss"]:.6f} R_F={ratio:.6f} '
                      f'grad={metrics["train/grad_norm"]:.4f}', flush=True)
                if run is not None:
                    run.log(metrics, step=step)
                interval, seen = time.perf_counter(), 0
            # Observe each minibatch but select only fully saved checkpoints.
            score = float(flow.detach().item()) if best_metric == 'flow_loss' else float(total.detach().item())
            if not math.isfinite(score):
                raise FloatingPointError(f'Nonfinite selection loss at step {step}')
            loss_window.append(score)
            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(model, root, step)
                rolling_score = float(np.mean(loss_window))
                if rolling_score < best_score:
                    save_best_checkpoint(model, root, step, rolling_score,
                                         best_metric, selection_window)
                    best_score = rolling_score
                    if run is not None:
                        run.summary['best_step'] = step
                        run.summary['best_score'] = best_score
                        run.summary['best_metric'] = best_metric
                # Update last after each complete save, including interrupted runs.
                update_checkpoint_link(root, 'last', step)
        if run is not None:
            run.summary['completed_steps'] = steps
    finally:
        if run is not None:
            run.finish()


def evaluate(args):
    from .evaluate_figures import evaluate_with_figures
    evaluate_with_figures(args)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='flow_runner')
    subs = parser.add_subparsers(dest='command', required=True)
    training = subs.add_parser('train')
    training.add_argument('--config', required=True)
    training.add_argument('--seed', type=int, default=0)
    training.add_argument('--max-steps', type=int)
    training.add_argument('--lambda-force', type=float, default=None,
                          help='Override training.lambda_force for force dreaming')
    training.add_argument('--overwrite', action='store_true')
    training.add_argument('--dry-run', action='store_true')
    training.set_defaults(func=train)
    evaluation = subs.add_parser('evaluate')
    evaluation.add_argument('--config', required=True)
    evaluation.set_defaults(func=evaluate)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()

```

### `/flow_pkg/flow_pkg/statistics.py`
```python
"""Training-only per-channel statistics with optional padding masks."""
from __future__ import annotations
import json
from pathlib import Path
import torch

class RunningStats:
    def __init__(self, channels):
        self.count = 0
        self.mean = torch.zeros(channels, dtype=torch.float64)
        self.m2 = torch.zeros(channels, dtype=torch.float64)
        self.minimum = torch.full((channels,), float('inf'), dtype=torch.float64)
        self.maximum = torch.full((channels,), float('-inf'), dtype=torch.float64)

    def update(self, values, valid=None):
        x = torch.as_tensor(values, dtype=torch.float64).reshape(-1, self.mean.numel())
        if valid is not None:
            mask = torch.as_tensor(valid, dtype=torch.bool).reshape(-1)
            if mask.numel() != len(x):
                raise ValueError('Validity mask shape mismatch')
            x = x[mask]
        if not len(x):
            return
        if not torch.isfinite(x).all():
            raise ValueError('Nonfinite dataset feature')
        n = len(x)
        batch_mean = x.mean(0)
        delta = batch_mean-self.mean
        total = self.count+n
        self.m2 += (x-batch_mean).square().sum(0) + delta.square()*(self.count*n/total)
        self.mean += delta*n/total
        self.minimum = torch.minimum(self.minimum, x.min(0).values)
        self.maximum = torch.maximum(self.maximum, x.max(0).values)
        self.count = total

    def result(self):
        if not self.count:
            raise ValueError('Empty statistics')
        return self.mean.float(), (self.m2/self.count).sqrt().clamp_min(1e-6).float()


def fit_training_stats(model, dataset):
    state = RunningStats(model.config.state_dim)
    action = RunningStats(model.config.action_dim)
    force = RunningStats(6)
    for index in range(len(dataset)):
        row = dataset[index]
        state.update(row['state'], row.get('state_valid'))
        action.update(row['action'], row.get('action_valid'))
        if model.config.force_dreaming:
            if 'future_ft' not in row:
                raise ValueError('Missing future_ft for force dreaming')
            force.update(row['future_ft'], row.get('force_valid'))
    sm, ss = state.result()
    am, ast = action.result()
    fm, fs = force.result() if model.config.force_dreaming else (torch.zeros(6), torch.ones(6))
    model.normalizer.fit(state_mean=sm, state_std=ss, action_mean=am, action_std=ast,
                         state_min=state.minimum.float(), state_max=state.maximum.float(),
                         action_min=action.minimum.float(), action_max=action.maximum.float(),
                         force_mean=fm, force_std=fs)
    return {'normalization_mode': model.normalizer.mode,
            'state_mean': sm.tolist(), 'state_std': ss.tolist(),
            'state_min': state.minimum.tolist(), 'state_max': state.maximum.tolist(),
            'action_mean': am.tolist(), 'action_std': ast.tolist(),
            'action_min': action.minimum.tolist(), 'action_max': action.maximum.tolist(),
            'force_mean': fm.tolist(), 'force_std': fs.tolist(),
            'state_count': state.count, 'action_count': action.count, 'force_count': force.count}


def write_stats(path, stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding='utf-8')

```

## Reference

### `act_pkg/act_pkg/optflow.py`
```python
"""DIS dense optical flow. Stateless pair API for offline and online pipelines.

Inputs/outputs are RGB uint8 HWC. Output is a 3-channel RGB flow visualization;
raw displacement vectors are available via compute_vectors().
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass(frozen=True)
class DISConfig:
    enabled: bool = False
    baseline_frames: int = 3
    preset: str = 'MEDIUM'
    max_visual_motion_px: float = 20.0

    @classmethod
    def from_mapping(cls, data):
        cfg = cls(**data)
        if cfg.baseline_frames < 1 or cfg.preset.upper() not in ('ULTRAFAST','FAST','MEDIUM') or cfg.max_visual_motion_px <= 0:
            raise ValueError('Invalid DIS optical flow settings')
        return cfg

class DISProcessor:
    def __init__(self, config: DISConfig):
        self.config = config
        preset = getattr(cv2, 'DISOPTICAL_FLOW_PRESET_' + config.preset.upper())
        self.engine = cv2.DISOpticalFlow_create(preset)

    def compute_vectors(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        if baseline_rgb.shape != current_rgb.shape or baseline_rgb.ndim != 3 or baseline_rgb.shape[2] != 3:
            raise ValueError('RGB images must share [H,W,3] shape')
        if baseline_rgb.dtype != np.uint8 or current_rgb.dtype != np.uint8:
            raise ValueError('RGB images must be uint8')
        a = cv2.cvtColor(baseline_rgb, cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
        return self.engine.calc(a, b, None)

    def process(self, baseline_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
        flow = self.compute_vectors(baseline_rgb, current_rgb)
        magnitude, angle = cv2.cartToPolar(flow[...,0], flow[...,1], angleInDegrees=True)
        hsv = np.empty((*magnitude.shape,3), dtype=np.uint8)
        hsv[...,0] = np.mod(angle / 2, 180).astype(np.uint8)
        hsv[...,1] = 255
        hsv[...,2] = np.clip(magnitude / self.config.max_visual_motion_px * 255, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def resolve_image_processing(dataset_config):
    """Single config contract for converter, evaluation and ROS runtime."""
    mapping = dataset_config.get('image_processing', {})
    method = str(mapping.get('method', 'none')).lower()
    if not mapping.get('enabled', False):
        method = 'none'
    if method not in ('none', 'dis'):
        raise ValueError('ACT model input supports image_processing.method none or dis')
    config = DISConfig.from_mapping(mapping.get('dis', {}))
    return method, config


def flow_feature_names():
    return ('observation.images.left_flow', 'observation.images.right_flow')

```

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