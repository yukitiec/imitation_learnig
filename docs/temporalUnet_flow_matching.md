## Implementation Details
- **Important architectural distinction**

- The model follows the same general conditional temporal U-Net design as LeRobot Diffusion Policy, 
- **but it is not a weight-compatible copy of LeRobot's implementation**.

- deliberately avoided depending on private LeRobot model internals.
- The image encoder also remains **smaller than LeRobot's ResNet-based visual encoder**.

- Consequently, this implementation is suitable for a temporal U-Net Flow Matching experiment, 
- but it does not yet establish a perfectly parameter-matched comparison against Diffusion Policy.

- The updated design should use:

Component	Implementation
Left camera	Independent LeRobot ResNet18 encoder
Right camera	Independent LeRobot ResNet18 encoder
Temporal backbone	LeRobot conditional 1D U-Net
Flow objective	Conditional Flow Matching
Sampling	Euler ODE
State normalization	MIN_MAX
Action normalization	MIN_MAX
Future F/T normalization	MEAN_STD
Force head	Observation-conditioned MLP
Force loss	Masked Smooth L1

## Architecture

```text
Left RGB ──┐
           ├── LeRobot ResNet18 encoder
Right RGB ─┘
                     │
q_robot ──────────────┤
                     │
Calibrated F/T ───────┘
                     │
              Observation features
                     │
                     ▼
             Global conditioning
                     │
Gaussian trajectory ─┼── Flow time
                     │
                     ▼
       LeRobot conditional temporal U-Net
                     │
                     ▼
           Flow velocity prediction
                     │
                     ▼
              ODE integration
                     │
                     ▼
          Denormalized action chunk
```
- The conditional U-Net contains:
	- temporal convolution blocks;
	- GroupNorm;
	- SiLU activations;
	- FiLM conditioning;
	- temporal downsampling;
	- bottleneck processing;
	- temporal upsampling;
	- skip connections.

- **Training Objective**
$$
\mathcal L_{\mathrm{CFM}}
=
\mathbb E
\left[
\|v_\theta(x_t,t,o)-(x_1-x_0)\|^2
\right]
$$

- The force head uses:
$$
\boxed{
\hat F=g_\phi(o,\hat A)
}
$$
where:

- $o$ is the encoded visual and robot-state observation;
- $\hat{A}$ is an estimated action trajectory;
- $\hat{F}$ is the predicted future six-dimensional wrench trajectory.

- **Training**

- Rather than conditioning directly on ground-truth future actions, 
- the implementation estimates the action from the current flow state:

$$
\hat{x}_{1} = x_{t} + (1-t) \cdot v_{\theta(x_t,t,o)}
$$

The force head then receives this estimated action trajectory.

- This reduces the mismatch between training and inference, 
- where ground-truth future actions are unavailable.

- The combined objective is:
$$
\boxed{
\mathcal L
=
\mathcal L_{\mathrm{FM}}
+
\lambda_F\mathcal L_{\mathrm{force}}
}
$$

- The force loss uses Smooth L1.

- **Inference**

- At inference:
	- Generate an action trajectory using the Flow Matching ODE.
	- Combine the generated trajectory with observation features.
	- Predict the corresponding future F/T trajectory.

- The refactored FlowPolicy.sample() supports:
```python
actions, predicted_ft = model.sample(
    state,
    left,
    right,
    return_force=True,
)
```

- For ordinary action deployment:
```Python
actions = model.sample(
    state,
    left,
    right,
)
```

- The default return type therefore remains compatible with your existing asynchronous policy adapter.


## Question
I guess implementing temporal U-net based flow matching is good idea, because I have implemented ACT with transformer backbone and U-net based DP. So, I should focus on cnn-based U-net backbone rather than transformer-based architecture. Additionally, If I use I guess I can use LeRobot implementation with small amount of modification, which is good to minimize implementation mismatch. 

I think force/torque prediction which is caused by both observation and action is beneficial, so please follow this.

Both are legitimate prediction tasks, but they are not equivalent.
If your research goal is to predict contact forces associated with the planned swing, I recommend conditioning the force head on both:
observation features;
action-trajectory features.

- Please fully refactor the current implementation by referring to diffusion_pkg implementations and curren flow_pkg implementations

## Reference

### flow_pkg/flow_pkg/model.py

```python
"""Image/state conditioned flow matching with checkpoint-owned normalization."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .normalization import MeanStdNormalizer


@dataclass
class FlowConfig:
    state_dim: int = 6
    action_dim: int = 6
    horizon: int = 30
    n_obs_steps: int = 2
    n_action_steps: int = 12
    hidden_dim: int = 256
    image_dim: int = 128
    layers: int = 4
    ode_steps: int = 8
    force_dreaming: bool = False

    def validate(self):
        if self.state_dim not in (6, 12) or self.action_dim != 6:
            raise ValueError("Expected state_dim=6/12 and action_dim=6")
        if not (1 <= self.n_action_steps <= self.horizon):
            raise ValueError("Invalid horizon or n_action_steps")
        if min(self.n_obs_steps, self.hidden_dim, self.image_dim, self.layers, self.ode_steps) < 1:
            raise ValueError("All network dimensions and ODE steps must be positive")


class ImageEncoder(nn.Module):
    def __init__(self, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.layers(x))


class FlowPolicy(nn.Module):
    """Public API accepts raw physical state/action and [0,1] RGB tensors."""
    def __init__(self, config: FlowConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.normalizer = MeanStdNormalizer(config.state_dim, config.action_dim)
        self.image_encoder = ImageEncoder(config.image_dim)
        cond_size = config.n_obs_steps * (config.state_dim + 2 * config.image_dim)
        self.condition = nn.Sequential(nn.Linear(cond_size, config.hidden_dim), nn.SiLU())
        self.input = nn.Linear(config.horizon * config.action_dim + config.hidden_dim + 1,
                               config.hidden_dim)
        self.blocks = nn.Sequential(*(ResidualBlock(config.hidden_dim) for _ in range(config.layers)))
        self.output = nn.Linear(config.hidden_dim, config.horizon * config.action_dim)
        self.force_head = (nn.Sequential(nn.Linear(config.hidden_dim, 512), nn.SiLU(),
                                         nn.Linear(512, 512), nn.SiLU(),
                                         nn.Linear(512, config.horizon * 6))
                           if config.force_dreaming else None)

    def encode(self, state, left, right):
        b, s, d = state.shape
        if (s, d) != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(f"Unexpected state shape {tuple(state.shape)}")
        if left.shape[:2] != (b, s) or right.shape[:2] != (b, s):
            raise ValueError("Image history and state history disagree")
        features = [state]
        for image in (left, right):
            if image.ndim != 5 or image.shape[2] != 3:
                raise ValueError(f"Expected [B,S,3,H,W], got {tuple(image.shape)}")
            features.append(self.image_encoder(image.reshape(-1, *image.shape[-3:])).reshape(b, s, -1))
        return self.condition(torch.cat(features, -1).reshape(b, -1))

    def velocity(self, x, t, cond):
        b = x.shape[0]
        h = self.input(torch.cat((x.reshape(b, -1), cond, t.reshape(b, 1)), -1))
        h = self.blocks(h)
        return self.output(h).reshape(b, self.config.horizon, self.config.action_dim)

    def forward(self, state, left, right, action, *, future_ft=None,
                force_weight=0.0, action_mask=None, force_mask=None):
        self.normalizer.require_fitted()
        action = self.normalizer.normalize_action(action)
        cond = self.encode(self.normalizer.normalize_state(state), left, right)
        x0 = torch.randn_like(action)
        t = torch.rand(action.shape[0], device=action.device, dtype=action.dtype)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * action
        sq = (self.velocity(xt, t, cond) - (action - x0)).square()
        if action_mask is None:
            flow_loss = sq.mean()
        else:
            mask = action_mask.to(sq.dtype).unsqueeze(-1)
            flow_loss = (sq * mask).sum() / (mask.sum() * sq.shape[-1]).clamp_min(1)
        force_loss = flow_loss.new_zeros(())
        if self.force_head is not None:
            if future_ft is None:
                raise ValueError("Force-dreaming requires future_ft targets")
            pred = self.force_head(cond).reshape(-1, self.config.horizon, 6)
            target = self.normalizer.normalize_force(future_ft)
            element_loss = F.smooth_l1_loss(pred, target, reduction="none")
            if force_mask is None:
                force_loss = element_loss.mean()
            else:
                mask = force_mask.to(element_loss.dtype).unsqueeze(-1)
                force_loss = (element_loss * mask).sum() / (mask.sum() * 6).clamp_min(1)
        return flow_loss + float(force_weight) * force_loss, flow_loss.detach(), force_loss.detach()

    def loss(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def sample(self, state, left, right, *, steps=None, noise=None):
        self.normalizer.require_fitted()
        cond = self.encode(self.normalizer.normalize_state(state), left, right)
        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        x = torch.randn(shape, device=state.device, dtype=state.dtype) if noise is None else noise.clone()
        if x.shape != shape:
            raise ValueError(f"Noise shape {tuple(x.shape)} != {shape}")
        count = self.config.ode_steps if steps is None else int(steps)
        if count < 1:
            raise ValueError("ODE steps must be positive")
        for i in range(count):
            t = torch.full((shape[0],), i / count, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, cond) / count
        return self.normalizer.denormalize_action(x)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.normalizer.require_fitted()
        torch.save(self.state_dict(), directory / "model.pt")
        (directory / "config.json").write_text(json.dumps(asdict(self.config), indent=2))

    @classmethod
    def load(cls, directory, device="cpu"):
        directory = Path(directory)
        config = FlowConfig(**json.loads((directory / "config.json").read_text()))
        model = cls(config)
        model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True), strict=True)
        model.normalizer.require_fitted()
        return model.to(device).eval()
```

### flow_pkg/flow_pkg/inference_node.py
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

### flow_pkg/flow_pkg/policy_adapter.py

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

### `flow_pkg/config/train_baseline.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_ximea_train
  root: /workspace/datasets/lerobot/ur5e_batting_ximea_train
  fps: 60
policy:
  state_dim: 6 
  action_dim: 6
  horizon: 32 # effective horizon : 32 ~ 0.53 sec: until hitting, 0.5~1.0 sec
  n_obs_steps: 2
  n_action_steps: 6 # 6 would be sufficient enough. 0.1 sec. actually exectuable step : 0.15 sec
  hidden_dim: 256
  image_dim: 128
  layers: 4
  ode_steps: 16 # ODE steps: 4, 8, 16
  force_dreaming: false
training:
  device: cuda
  batch_size: 16
  num_workers: 2
  steps: 20000
  lr: 0.0001
  checkpoint_every_steps: 10000
  # W&B configuration
  wandb: true
  wandb_project: ur5e_flow_baseline_batting
  wandb_entity: null
  wandb_run_name: null
  wandb_mode: online
output:
  directory: /workspace/outputs/flow/baseline
```

### `flow_pkg/config/deploy_baseline.yaml`
```yaml
flow_inference_node:
  ros__parameters:
    policy_mode: baseline
    checkpoints:
    - /workspace/outputs/flow/baseline/seed_0/checkpoints/last/pretrained_model
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0 # 60 Hz
    prefetch_remaining: 1 # sampling time is so fast. ~5 ms  # how many action is enough to compensate for sampling time. 110 ms -> 8 for action_steps _ 12
    maximum_sampling_latency_sec: 0.15
    image_size:
    - 512
    - 512
    maximum_image_age_sec: 0.1
    maximum_state_age_sec: 0.05
    physically_disabled: true
```

### diffusion_pkg/diffusion_pkg/force_dreaming_mode.py

```python
from __future__ import annotations

import torch
from torch import nn, Tensor
import torch.nn.functional as F


class ForceDreamingDiffusion(nn.Module):
    """LeRobot DP plus a future-F/T head on shared global conditioning.

    This deliberately uses DiffusionModel._prepare_global_conditioning from the
    pinned LeRobot commit. The auxiliary loss updates state/image encoders; the
    training-only head is omitted from deployment.
    """

    def __init__(self, policy: nn.Module, horizon: int, force_dim: int = 6):
        super().__init__()
        self.policy = policy
        self.horizon = horizon
        self.force_head = nn.Sequential(
            nn.LazyLinear(512), nn.Mish(), nn.Linear(512, horizon * force_dim)
        )

    def forward(
        self,
        batch: dict[str, Tensor],
        future_ft: Tensor,
        future_pad: Tensor,
        lambda_force: float,
    ):
        diffusion_loss, _ = self.policy(batch)
        work = dict(batch)
        if self.policy.config.image_features:
            for k in self.policy.config.image_features:
                if self.policy.config.n_obs_steps == 1 and work[k].ndim == 4:
                    work[k] = work[k].unsqueeze(1)
            work["observation.images"] = torch.stack(
                [work[k] for k in self.policy.config.image_features], dim=-4
            )
        cond = self.policy.diffusion._prepare_global_conditioning(work)
        pred = self.force_head(cond).reshape(cond.shape[0], self.horizon, 6)
        h = min(self.horizon, future_ft.shape[1])
        pred = pred[:, :h]
        target = future_ft[:, :h]
        valid = (~future_pad[:, :h]).unsqueeze(-1).expand_as(pred)
        raw = F.smooth_l1_loss(pred, target, reduction="none")
        force = (raw * valid).sum() / valid.sum().clamp_min(1)
        return (
            diffusion_loss + lambda_force * force,
            {"diffusion": diffusion_loss.detach(), "force": force.detach()},
            pred,
        )

```

### diffusion_pkg/diffusion_pkg/inference_node.py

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
from .policy_adapter import AsyncDiffusionPolicyAdapter, POLICY_MODES

DOF = 6


class DiffusionInferenceNode(Node):
    """Asynchronous DP inference with independent sensor/timer/service groups."""

    def __init__(self) -> None:
        super().__init__("diffusion_inference_node")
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

        self.adapter = AsyncDiffusionPolicyAdapter(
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
            "/diffusion_policy/reset",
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
            "DP publishes /learned_qdot_raw only; keep the command filter disarmed during profiling."
        )
        self.get_logger().info(
            f"mode={self.policy_mode}, executor_threads={self.executor_threads}, "
            f"prefetch_remaining={self.prefetch_remaining}, "
            f"handoff_margin_ms={margin_ms:.1f}, DDIM_steps={self.adapter.num_inference_steps}"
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
        response.message = "Asynchronous DP queues and calibration reset"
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
    node: DiffusionInferenceNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        node = DiffusionInferenceNode()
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

### diffusion_pkg/diffusion_pkg/policy_adapter.py

```python
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import torch

from act_pkg.observation_buffer import ObservationSnapshot

MODEL_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)
POLICY_MODES = ("baseline", "force_conditioned", "force_dreaming")
ACTION_QUEUE_KEY = "action"
ACTION_DIM = 6


def resolve_pretrained_model(path: str | Path) -> Path:
    """Resolve a local LeRobot policy directory without Hub fallback."""
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if directory.is_dir() and any(
            (directory / filename).is_file() for filename in MODEL_FILENAMES
        ):
            return directory
    raise FileNotFoundError(
        f"No local LeRobot pretrained policy under {candidate}; "
        f"expected one of {MODEL_FILENAMES}"
    )


@dataclass(frozen=True)
class ChunkResult:
    actions: np.ndarray
    uncertainty: np.ndarray
    sampling_latency_sec: float
    source_stamp_ns: int
    generation: int


@dataclass(frozen=True)
class TickResult:
    action: np.ndarray | None
    uncertainty: np.ndarray | None
    remaining: int
    worker_running: bool
    sampling_latency_sec: float | None
    handoff_missed: bool
    generation: int


class AsyncDiffusionPolicyAdapter:
    """Double-buffered online LeRobot Diffusion Policy adapter.

    The ROS executor stores the newest observation, polls the worker, and pops
    CPU NumPy actions. One worker owns all policy/preprocessor/postprocessor
    calls and CUDA work. It invokes LeRobot's public ``select_action`` entry
    point once per generated chunk. That call appends the current observation,
    maintains ``n_obs_steps``, runs DDIM when the internal action queue is empty,
    and returns the first action. The adapter then drains the already-generated
    remaining actions from LeRobot's internal action deque without adding fake
    duplicate observations.
    """

    def __init__(
        self,
        checkpoints: Iterable[str | Path],
        *,
        policy_mode: str,
        device: str = "cuda",
        prefetch_remaining: int = 3,
    ) -> None:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        checkpoint_list = list(checkpoints)
        if not checkpoint_list:
            raise ValueError("At least one checkpoint is required")
        if policy_mode not in POLICY_MODES:
            raise ValueError(f"policy_mode must be one of {POLICY_MODES}")

        self.policy_mode = policy_mode
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")

        self.items: list[tuple[Any, Any, Any, Path]] = []
        for raw_path in checkpoint_list:
            checkpoint = resolve_pretrained_model(raw_path)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config, checkpoint
            )
            policy.reset()
            self.items.append((policy, preprocessor, postprocessor, checkpoint))

        state_dims = {self._state_dim(item[0]) for item in self.items}
        action_dims = {self._action_dim(item[0]) for item in self.items}
        action_steps = {int(item[0].config.n_action_steps) for item in self.items}
        observation_steps = {int(item[0].config.n_obs_steps) for item in self.items}
        inference_steps = {
            int(item[0].config.num_inference_steps) for item in self.items
        }
        image_keys = {
            tuple(str(key) for key in item[0].config.image_features)
            for item in self.items
        }

        expected_state_dim = 6 if policy_mode == "baseline" else 12
        if state_dims != {expected_state_dim}:
            raise ValueError(
                f"mode={policy_mode} requires state [{expected_state_dim}], "
                f"checkpoints use {sorted(state_dims)}"
            )
        if action_dims != {ACTION_DIM}:
            raise ValueError(
                f"UR deployment requires {ACTION_DIM} actions; "
                f"checkpoints use {sorted(action_dims)}"
            )
        for name, values in {
            "n_action_steps": action_steps,
            "n_obs_steps": observation_steps,
            "num_inference_steps": inference_steps,
            "image_features": image_keys,
        }.items():
            if len(values) != 1:
                raise ValueError(
                    f"Ensemble checkpoints disagree on {name}: {sorted(values)}"
                )

        self.n_action_steps = action_steps.pop()
        self.n_obs_steps = observation_steps.pop()
        self.num_inference_steps = inference_steps.pop()
        self.image_keys = image_keys.pop()
        if not 1 <= int(prefetch_remaining) < self.n_action_steps:
            raise ValueError(
                "prefetch_remaining must be in [1, n_action_steps - 1]"
            )
        self.prefetch_remaining = int(prefetch_remaining)

        self._latest_frame: dict[str, torch.Tensor] | None = None
        self._actions: deque[np.ndarray] = deque()
        self._uncertainties: deque[np.ndarray] = deque()
        self._pending: ChunkResult | None = None
        self._future: Future[ChunkResult] | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dp-gpu"
        )
        self._lock = RLock()
        self._generation = 0
        self._last_sampling_latency: float | None = None
        self._closed = False
        self._has_executed_action = False
        self._cuda_stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )

    @staticmethod
    def _feature_dim(policy: Any, collection_name: str, feature_name: str) -> int:
        collection = getattr(policy.config, collection_name)
        feature = collection.get(feature_name)
        if feature is None:
            raise ValueError(f"Checkpoint lacks {feature_name}")
        shape = tuple(int(value) for value in feature.shape)
        if len(shape) != 1:
            raise ValueError(f"{feature_name} must be one-dimensional; got {shape}")
        return shape[0]

    @classmethod
    def _state_dim(cls, policy: Any) -> int:
        return cls._feature_dim(policy, "input_features", "observation.state")

    @classmethod
    def _action_dim(cls, policy: Any) -> int:
        return cls._feature_dim(policy, "output_features", "action")

    @property
    def expected_state_dim(self) -> int:
        return self._state_dim(self.items[0][0])

    @property
    def ensemble_size(self) -> int:
        return len(self.items)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            future = self._future
        if future is not None:
            future.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def reset(self) -> None:
        """Invalidate pending work and clear policy observation/action queues."""
        with self._lock:
            self._generation += 1
            self._latest_frame = None
            self._actions.clear()
            self._uncertainties.clear()
            self._pending = None
            self._has_executed_action = False
            if self._future is not None:
                self._future.cancel()
            self._future = None
            self._last_sampling_latency = None
            for policy, _, _, _ in self.items:
                policy.reset()

    def _frame(self, observation: ObservationSnapshot) -> dict[str, torch.Tensor]:
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (self.expected_state_dim,) or not np.isfinite(state).all():
            raise RuntimeError(
                f"Observation state {state.shape} does not match "
                f"({self.expected_state_dim},) or contains non-finite values"
            )

        left = np.asarray(observation.left_rgb)
        right = np.asarray(observation.right_rgb)
        for name, image in (("left", left), ("right", right)):
            if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
                raise RuntimeError(f"Invalid {name} RGB image shape: {image.shape}")

        frame = {
            "observation.state": torch.from_numpy(state.copy()).unsqueeze(0),
            "observation.images.left": (
                torch.from_numpy(np.ascontiguousarray(left).copy())
                .permute(2, 0, 1)
                .contiguous()
                .float()
                .div_(255.0)
                .unsqueeze(0)
            ),
            "observation.images.right": (
                torch.from_numpy(np.ascontiguousarray(right).copy())
                .permute(2, 0, 1)
                .contiguous()
                .float()
                .div_(255.0)
                .unsqueeze(0)
            ),
        }
        missing = [key for key in self.image_keys if key not in frame]
        if missing:
            raise RuntimeError(
                f"Checkpoint expects unavailable image features: {missing}; "
                f"adapter provides {sorted(frame)}"
            )
        return frame

    @staticmethod
    def _to_action_vector(action: Any) -> np.ndarray:
        vector = (
            torch.as_tensor(action)
            .reshape(-1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
        if vector.shape != (ACTION_DIM,) or not np.isfinite(vector).all():
            raise RuntimeError(f"Invalid diffusion action: {vector.shape}")
        return vector.copy()

    @staticmethod
    def _drain_member_chunk(
        policy: Any,
        first_action: Any,
        postprocessor: Any,
        n_action_steps: int,
    ) -> np.ndarray:
        actions = [AsyncDiffusionPolicyAdapter._to_action_vector(first_action)]
        queues = getattr(policy, "_queues", None)
        if not isinstance(queues, dict) or ACTION_QUEUE_KEY not in queues:
            raise RuntimeError(
                "Loaded LeRobot DiffusionPolicy does not expose the expected "
                "internal action queue after select_action()"
            )
        action_queue = queues[ACTION_QUEUE_KEY]
        needed = n_action_steps - 1
        if len(action_queue) < needed:
            raise RuntimeError(
                f"LeRobot action queue contains {len(action_queue)} remaining "
                f"actions; expected at least {needed}"
            )
        for _ in range(needed):
            queued_action = action_queue.popleft()
            actions.append(
                AsyncDiffusionPolicyAdapter._to_action_vector(
                    postprocessor(queued_action)
                )
            )
        chunk = np.stack(actions, axis=0)
        if chunk.shape != (n_action_steps, ACTION_DIM):
            raise RuntimeError(f"Invalid member chunk shape: {chunk.shape}")
        return chunk

    def _sample_worker(
        self,
        frame: dict[str, torch.Tensor],
        source_stamp_ns: int,
        generation: int,
    ) -> ChunkResult:
        started = perf_counter()
        member_chunks: list[np.ndarray] = []
        stream_context = (
            torch.cuda.stream(self._cuda_stream)
            if self._cuda_stream is not None
            else torch.no_grad()
        )

        with torch.inference_mode(), stream_context:
            for policy, preprocessor, postprocessor, _ in self.items:
                local = {
                    key: value.clone() if torch.is_tensor(value) else value
                    for key, value in frame.items()
                }
                processed = preprocessor(local)
                processed = {
                    key: (
                        value.to(self.device, non_blocking=True)
                        if torch.is_tensor(value)
                        else value
                    )
                    for key, value in processed.items()
                }

                # This is the supported online entry point. It consolidates
                # camera keys, appends the observation to LeRobot's history,
                # generates a DDIM chunk when the action queue is empty, and
                # returns the first post-normalized action.
                first_raw = policy.select_action(processed)
                first_action = postprocessor(first_raw)
                member_chunks.append(
                    self._drain_member_chunk(
                        policy,
                        first_action,
                        postprocessor,
                        self.n_action_steps,
                    )
                )

            if self._cuda_stream is not None:
                self._cuda_stream.synchronize()

        stacked = np.stack(member_chunks, axis=0)
        mean = stacked.mean(axis=0)
        uncertainty = (
            stacked.std(axis=0, ddof=1)
            if len(member_chunks) > 1
            else np.zeros_like(mean)
        )
        expected_shape = (self.n_action_steps, ACTION_DIM)
        if mean.shape != expected_shape or uncertainty.shape != expected_shape:
            raise RuntimeError(
                f"Invalid ensemble chunk shapes: {mean.shape}, {uncertainty.shape}"
            )
        if not np.isfinite(mean).all() or not np.isfinite(uncertainty).all():
            raise RuntimeError("Non-finite diffusion chunk")
        return ChunkResult(
            actions=mean,
            uncertainty=uncertainty,
            sampling_latency_sec=perf_counter() - started,
            source_stamp_ns=source_stamp_ns,
            generation=generation,
        )

    def _submit_locked(self, source_stamp_ns: int) -> None:
        if self._closed or self._future is not None or self._pending is not None:
            return
        if self._latest_frame is None:
            raise RuntimeError("Cannot submit diffusion sampling without an observation")
        frame = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in self._latest_frame.items()
        }
        generation = self._generation
        self._future = self._executor.submit(
            self._sample_worker, frame, source_stamp_ns, generation
        )

    def _poll_locked(self) -> None:
        if self._future is None or not self._future.done():
            return
        future = self._future
        self._future = None
        result = future.result()
        if result.generation == self._generation:
            self._pending = result
            self._last_sampling_latency = result.sampling_latency_sec

    def tick(self, observation: ObservationSnapshot) -> TickResult:
        with self._lock:
            if self._closed:
                raise RuntimeError("Diffusion adapter is closed")
            self._latest_frame = self._frame(observation)
            self._poll_locked()

            if not self._actions and self._pending is not None:
                self._actions.extend(row.copy() for row in self._pending.actions)
                self._uncertainties.extend(
                    row.copy() for row in self._pending.uncertainty
                )
                self._pending = None

            if not self._actions:
                self._submit_locked(observation.stamp_ns)
                return TickResult(
                    action=None,
                    uncertainty=None,
                    remaining=0,
                    worker_running=self._future is not None,
                    sampling_latency_sec=self._last_sampling_latency,
                    handoff_missed=self._has_executed_action,
                    generation=self._generation,
                )

            if len(self._actions) <= self.prefetch_remaining:
                self._submit_locked(observation.stamp_ns)

            action = self._actions.popleft()
            uncertainty = self._uncertainties.popleft()
            self._has_executed_action = True
            return TickResult(
                action=action,
                uncertainty=uncertainty,
                remaining=len(self._actions),
                worker_running=self._future is not None,
                sampling_latency_sec=self._last_sampling_latency,
                handoff_missed=False,
                generation=self._generation,
            )
```