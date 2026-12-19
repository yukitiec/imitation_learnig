# Update for Runtime (Deployment) Files
- I need to update runtime files to accomodate optical flow-image including or not according to yaml file settings.
- Thus, I will update runtime fils for `act_pkg`, `touch_pkg`, `diffusion_pkg` and `flow_pkg`.
- First I will update `act_pkg`.
- Regarding `act_pkg`, not only optical flow computation but also AsyncACT modules do I need in the same way as `diffusion_pkg` and `flow_pkg` to reduce the impact of inference latency.
	- If I do not need to run AsyncACT, I just turn off this by setting `prefetch_remaining=0`, which is very easy to switch to normal AsyncACT. I know small difference and overhead should be considered, but for now I will ignore this part.
- What I need to revise would be `act_pkg/act_pkg/{observation_buffer.py, policy_adapter.py, inference_node.py, runner.py (optional)}` and `act_pkg/config/deploy_act.yaml`.
- Please refer to `act_pkg/act_pkg/{optflow.py, test_img_process.py}` for optical flow computation, `act_pkg/config/dataset.yaml` for optical flow settings, and `diffusion_pkg/diffusion_pkg/ {observation_buffer.py, policy_adapter.py, inference_node.py}`, `diffusion_pkg/config/deploy_async_baseline.yaml` for AsyncACT.
- Please leave original and meaningful comments.
- Please maintain the human-readable format.

## Files

### `act_pkg/act_pkg/observation_buffer.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from cam_pkg.msg import SynchronizedImages

DOF = 6


@dataclass(frozen=True)
class ObservationSnapshot:
    stamp_ns: int
    state: np.ndarray
    left_rgb: np.ndarray
    right_rgb: np.ndarray
    ee_pose: np.ndarray | None
    ee_twist: np.ndarray | None
    force_torque: np.ndarray | None
    image_age_sec: float
    state_age_sec: float


@dataclass(frozen=True)
class _TimedValue:
    stamp_ns: int
    value: np.ndarray


@dataclass(frozen=True)
class _TimedImages:
    stamp_ns: int
    left_rgb: np.ndarray
    right_rgb: np.ndarray


class ObservationBuffer:
    """Thread-safe latest-value ACT buffer with freshness validation."""

    def __init__(
        self,
        node: rclpy.node.Node,
        *,
        image_size: tuple[int, int],
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        use_ee_pose: bool,
        use_ee_twist: bool,
        use_ft: bool,
        callback_group=None,
    ) -> None:
        width, height = map(int, image_size)
        if width <= 0 or height <= 0:
            raise ValueError("image_size must be positive (width, height)")
        for name, value in {
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        self._node = node
        self._bridge = CvBridge()
        self._width = width
        self._height = height
        self._maximum_image_age_sec = float(maximum_image_age_sec)
        self._maximum_state_age_sec = float(maximum_state_age_sec)
        self._use_ee_pose = bool(use_ee_pose)
        self._use_ee_twist = bool(use_ee_twist)
        self._use_ft = bool(use_ft)
        self._lock = RLock()
        self._images: _TimedImages | None = None
        self._state: _TimedValue | None = None
        self._pose: _TimedValue | None = None
        self._twist: _TimedValue | None = None
        self._wrench: _TimedValue | None = None
        self._last_image_error_ns = 0

        sensor_qos = rclpy.qos.qos_profile_sensor_data
        subscriptions = [
            node.create_subscription(
                SynchronizedImages,
                "/camera/synchronized_images",
                self._image_callback,
                sensor_qos,
                callback_group=callback_group,
            ),
            node.create_subscription(
                JointState,
                "/q_robot",
                self._state_callback,
                sensor_qos,
                callback_group=callback_group,
            ),
        ]
        if self._use_ee_pose:
            subscriptions.append(
                node.create_subscription(
                    PoseStamped,
                    "/robot_ee_pose",
                    self._pose_callback,
                    sensor_qos,
                    callback_group=callback_group,
                )
            )
        if self._use_ee_twist:
            subscriptions.append(
                node.create_subscription(
                    TwistStamped,
                    "/robot_ee_twist",
                    self._twist_callback,
                    sensor_qos,
                    callback_group=callback_group,
                )
            )
        if self._use_ft:
            subscriptions.append(
                node.create_subscription(
                    Float64MultiArray,
                    "/ur_ft",
                    self._wrench_callback,
                    sensor_qos,
                    callback_group=callback_group,
                )
            )
        self._subscriptions = tuple(subscriptions)

    @staticmethod
    def _stamp_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    @staticmethod
    def _age_sec(now_ns: int, stamp_ns: int, name: str) -> float:
        age = (now_ns - stamp_ns) * 1.0e-9
        if not np.isfinite(age) or age < 0.0:
            raise RuntimeError(f"{name} has invalid age: {age:.6f} s")
        return age

    def _valid_stamp_or_receive_time(self, stamp: Any, name: str) -> int:
        stamp_ns = self._stamp_ns(stamp)
        if stamp_ns > 0:
            return stamp_ns
        receive_ns = self._node.get_clock().now().nanoseconds
        self._node.get_logger().warning(
            f"{name} has no source timestamp; using callback receipt time"
        )
        return receive_ns

    def _image_callback(self, message: SynchronizedImages) -> None:
        try:
            stamp_ns = self._stamp_ns(message.header.stamp)
            if stamp_ns <= 0:
                raise ValueError("synchronized image stamp is not positive")
            left = self._bridge.imgmsg_to_cv2(message.image1, desired_encoding="rgb8")
            right = self._bridge.imgmsg_to_cv2(message.image2, desired_encoding="rgb8")
            if left.size == 0 or right.size == 0:
                raise ValueError("empty synchronized image")
            if left.shape[:2] != (self._height, self._width):
                left = cv2.resize(left, (self._width, self._height), interpolation=cv2.INTER_AREA)
            if right.shape[:2] != (self._height, self._width):
                right = cv2.resize(right, (self._width, self._height), interpolation=cv2.INTER_AREA)
            expected = (self._height, self._width, 3)
            if left.shape != expected or right.shape != expected:
                raise ValueError(
                    f"invalid RGB image shapes: {left.shape}, {right.shape}; expected {expected}"
                )
            with self._lock:
                self._images = _TimedImages(
                    stamp_ns,
                    np.ascontiguousarray(left).copy(),
                    np.ascontiguousarray(right).copy(),
                )
        except Exception as error:
            now_ns = self._node.get_clock().now().nanoseconds
            if now_ns - self._last_image_error_ns >= 1_000_000_000:
                self._last_image_error_ns = now_ns
                self._node.get_logger().error(f"Image conversion failed: {error}")

    def _state_callback(self, message: JointState) -> None:
        if len(message.position) < DOF:
            return
        value = np.asarray(message.position[:DOF], dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "q_robot")
        with self._lock:
            self._state = _TimedValue(stamp_ns, value.copy())

    def _pose_callback(self, message: PoseStamped) -> None:
        p, q = message.pose.position, message.pose.orientation
        value = np.asarray([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float32)
        if not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "EE pose")
        with self._lock:
            self._pose = _TimedValue(stamp_ns, value.copy())

    def _twist_callback(self, message: TwistStamped) -> None:
        linear, angular = message.twist.linear, message.twist.angular
        value = np.asarray(
            [linear.x, linear.y, linear.z, angular.x, angular.y, angular.z],
            dtype=np.float32,
        )
        if not np.isfinite(value).all():
            return
        stamp_ns = self._valid_stamp_or_receive_time(message.header.stamp, "EE twist")
        with self._lock:
            self._twist = _TimedValue(stamp_ns, value.copy())

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) != DOF:
            return
        value = np.asarray(message.data, dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        with self._lock:
            self._wrench = _TimedValue(self._node.get_clock().now().nanoseconds, value.copy())

    def _required_value(
        self,
        sample: _TimedValue | None,
        required: bool,
        now_ns: int,
        name: str,
    ) -> tuple[np.ndarray | None, float | None]:
        if not required:
            return None, None
        if sample is None:
            raise RuntimeError(f"{name} unavailable")
        age = self._age_sec(now_ns, sample.stamp_ns, name)
        if age > self._maximum_state_age_sec:
            raise RuntimeError(f"{name} stale: {age:.4f} s")
        return sample.value.copy(), age

    def snapshot(self) -> ObservationSnapshot:
        now_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            images = self._images
            state = self._state
            pose = self._pose
            twist = self._twist
            wrench = self._wrench
            if images is None:
                image_stamp_ns = 0
                left = right = None
            else:
                image_stamp_ns = images.stamp_ns
                left = images.left_rgb.copy()
                right = images.right_rgb.copy()
            state_copy = None if state is None else state.value.copy()
            state_stamp_ns = 0 if state is None else state.stamp_ns

        if left is None or right is None:
            raise RuntimeError("camera pair unavailable")
        if state_copy is None:
            raise RuntimeError("robot state unavailable")
        image_age = self._age_sec(now_ns, image_stamp_ns, "camera pair")
        state_age = self._age_sec(now_ns, state_stamp_ns, "robot state")
        if image_age > self._maximum_image_age_sec:
            raise RuntimeError(f"camera pair stale: {image_age:.4f} s")
        if state_age > self._maximum_state_age_sec:
            raise RuntimeError(f"robot state stale: {state_age:.4f} s")

        pose_value, pose_age = self._required_value(pose, self._use_ee_pose, now_ns, "EE pose")
        twist_value, twist_age = self._required_value(twist, self._use_ee_twist, now_ns, "EE twist")
        wrench_value, wrench_age = self._required_value(wrench, self._use_ft, now_ns, "wrench")
        ages = [state_age]
        ages.extend(age for age in (pose_age, twist_age, wrench_age) if age is not None)
        return ObservationSnapshot(
            stamp_ns=max(image_stamp_ns, state_stamp_ns),
            state=state_copy,
            left_rgb=left,
            right_rgb=right,
            ee_pose=pose_value,
            ee_twist=twist_value,
            force_torque=wrench_value,
            image_age_sec=image_age,
            state_age_sec=max(ages),
        )

```

### `act_pkg/act_pkg/policy_adapter.py`
```python
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .observation_buffer import ObservationSnapshot

DOF = 6


class ACTPolicyAdapter:
    """LeRobot ACT inference adapter for a single policy or seed ensemble."""

    def __init__(self, checkpoints: Iterable[str | Path], device: str = "cuda") -> None:
        from lerobot.policies.act.modeling_act import ACTPolicy

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.policies = []
        for value in checkpoints:
            checkpoint = self._resolve_checkpoint(Path(value))
            policy = ACTPolicy.from_pretrained(checkpoint)
            policy.eval().to(self.device)
            policy.reset()
            self.policies.append(policy)
        if not self.policies:
            raise ValueError("At least one ACT checkpoint is required")

    @staticmethod
    def _resolve_checkpoint(path: Path) -> Path:
        path = path.expanduser().resolve()
        candidates = (path, path / "pretrained_model")
        names = ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")
        for candidate in candidates:
            if candidate.is_dir() and any((candidate / name).is_file() for name in names):
                return candidate
        raise FileNotFoundError(f"No ACT weights under {path}")

    def reset(self) -> None:
        for policy in self.policies:
            policy.reset()

    def _image_tensor(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(
            self.device, dtype=torch.float32
        )
        return tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0)

    def _batch(self, observation: ObservationSnapshot) -> dict[str, torch.Tensor]:
        batch = {
            "observation.state": torch.as_tensor(
                observation.state, dtype=torch.float32, device=self.device
            ).unsqueeze(0),
            "observation.images.left": self._image_tensor(observation.left_rgb),
            "observation.images.right": self._image_tensor(observation.right_rgb),
        }
        if observation.ee_pose is not None:
            batch["observation.ee_pose"] = torch.as_tensor(
                observation.ee_pose, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        if observation.ee_twist is not None:
            batch["observation.ee_twist"] = torch.as_tensor(
                observation.ee_twist, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        if observation.force_torque is not None:
            batch["observation.ft"] = torch.as_tensor(
                observation.force_torque, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        return batch

    @torch.inference_mode()
    def predict(self, observation: ObservationSnapshot) -> tuple[np.ndarray, np.ndarray]:
        batch = self._batch(observation)
        predictions = []
        for policy in self.policies:
            action = policy.select_action(batch)
            action = action.detach().float().cpu().numpy().reshape(-1)
            if action.shape != (DOF,) or not np.all(np.isfinite(action)):
                raise RuntimeError(f"Invalid ACT action: shape={action.shape}")
            predictions.append(action)
        stacked = np.stack(predictions)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros(DOF)
        return mean.astype(np.float64), std.astype(np.float64)

```

### `act_pkg/act_pkg/inference_node.py`
```python
from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String
from rclpy.parameter import Parameter

from .observation_buffer import ObservationBuffer
from .policy_adapter import ACTPolicyAdapter


DOF = 6
DEFAULT_IMAGE_SIZE = (512, 512)


class ACTInferenceNode(Node):
    """Publish validated raw ACT predictions without commanding the robot.

    This node publishes only ``/learned_qdot_raw`` and uncertainty estimates.
    The separate command-filter node remains responsible for arming, watchdogs,
    filtering, acceleration limiting, and publishing ``/robot_qdot_cmd``.
    """

    def __init__(self) -> None:
        super().__init__("act_inference_node")

        self.checkpoint_paths = self._declare_checkpoint_paths()
        self.device = str(self.declare_parameter("device", "cuda").value)
        self.inference_rate_hz = float(
            self.declare_parameter("inference_rate_hz", 20.0).value
        )
        self.image_size = self._declare_image_size()
        self.maximum_inference_age_sec = float(
            self.declare_parameter("maximum_inference_age_sec", 0.10).value
        )
        maximum_image_age_sec = float(
            self.declare_parameter("maximum_image_age_sec", 0.10).value
        )
        maximum_state_age_sec = float(
            self.declare_parameter("maximum_state_age_sec", 0.05).value
        )
        self.physically_disabled = bool(
            self.declare_parameter("physically_disabled", True).value
        )
        use_ee_pose = bool(self.declare_parameter("use_ee_pose", False).value)
        use_ee_twist = bool(self.declare_parameter("use_ee_twist", False).value)
        use_ft = bool(self.declare_parameter("use_ft", False).value)

        self._validate_configuration(
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
        )

        self.adapter = ACTPolicyAdapter(
            [str(path) for path in self.checkpoint_paths], self.device
        )
        self.buffer = ObservationBuffer(
            self,
            image_size=self.image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            use_ee_pose=use_ee_pose,
            use_ee_twist=use_ee_twist,
            use_ft=use_ft,
        )

        self.raw_publisher = self.create_publisher(
            Float64MultiArray, "/learned_qdot_raw", 10
        )
        self.uncertainty_publisher = self.create_publisher(
            Float64MultiArray, "/learning_uncertainty", 10
        )
        self.status_publisher = self.create_publisher(
            String, "/learning_controller/status", 10
        )

        self.last_snapshot_stamp_ns: int | None = None
        self.timer = self.create_timer(
            1.0 / self.inference_rate_hz, self._infer
        )

        initial_state = (
            "READY_PHYSICALLY_DISABLED"
            if self.physically_disabled
            else "READY_RAW_OUTPUT_ONLY"
        )
        self._publish_status(initial_state)
        self.get_logger().warning(
            "ACT inference publishes /learned_qdot_raw only. "
            "It never publishes /robot_qdot_cmd."
        )
        self.get_logger().info(
            f"Loaded {len(self.checkpoint_paths)} checkpoint(s) on "
            f"device '{self.device}' at {self.inference_rate_hz:.2f} Hz."
        )

    def _declare_checkpoint_paths(self) -> tuple[Path, ...]:
        descriptor = ParameterDescriptor(
            type=ParameterType.PARAMETER_STRING_ARRAY,
            description="Ordered list of ACT checkpoint directories.",
        )

        parameter = self.declare_parameter(
            "checkpoints",
            Parameter.Type.STRING_ARRAY,
            descriptor=descriptor,
        )

        raw_checkpoints = list(parameter.value)

        if not raw_checkpoints:
            raise ValueError(
                "Parameter 'checkpoints' must contain at least one "
                "checkpoint directory."
            )

        checkpoint_paths: list[Path] = []
        missing_paths: list[str] = []

        for raw_path in raw_checkpoints:
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError(
                    "Every entry in parameter 'checkpoints' must be "
                    "a non-empty string."
                )

            checkpoint_path = Path(raw_path).expanduser().resolve()
            checkpoint_paths.append(checkpoint_path)

            if not checkpoint_path.is_dir():
                missing_paths.append(str(checkpoint_path))

        if missing_paths:
            raise FileNotFoundError(
                "The following checkpoint directories do not exist: "
                + ", ".join(missing_paths)
            )

        return tuple(checkpoint_paths)

    def _declare_image_size(self) -> tuple[int, int]:
        parameter = self.declare_parameter(
            "image_size",
            [512, 512],
            descriptor=ParameterDescriptor(
                description="Inference image size as [width, height].",
            ),
        )

        values = list(parameter.value)

        if len(values) != 2:
            raise ValueError(
                "Parameter 'image_size' must contain exactly "
                "two integers: [width, height]."
            )

        width, height = int(values[0]), int(values[1])

        if width <= 0 or height <= 0:
            raise ValueError(
                "Both values in parameter 'image_size' must be positive."
            )

        return width, height

    def _validate_configuration(
        self,
        *,
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
    ) -> None:
        finite_positive = {
            "inference_rate_hz": self.inference_rate_hz,
            "maximum_inference_age_sec": self.maximum_inference_age_sec,
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }
        for name, value in finite_positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"Parameter '{name}' must be finite and positive.")

        if not self.device.strip():
            raise ValueError("Parameter 'device' must not be empty.")

    def _publish_status(self, state: str, **fields: Any) -> None:
        message = String()
        message.data = json.dumps(
            {"state": state, **fields}, sort_keys=True, allow_nan=False
        )
        self.status_publisher.publish(message)

    @staticmethod
    def _validated_vector(value: Any, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (DOF,):
            raise RuntimeError(
                f"{name} must have shape ({DOF},), received {vector.shape}"
            )
        if not np.all(np.isfinite(vector)):
            raise RuntimeError(f"{name} contains non-finite values")
        return vector

    def _infer(self) -> None:
        try:
            observation = self.buffer.snapshot()
            if observation.stamp_ns == self.last_snapshot_stamp_ns:
                return

            started = time.perf_counter()
            action, uncertainty = self.adapter.predict(observation)
            latency_sec = time.perf_counter() - started

            if (
                not np.isfinite(latency_sec)
                or latency_sec > self.maximum_inference_age_sec
            ):
                raise RuntimeError(
                    f"inference latency {latency_sec:.4f} s exceeds "
                    f"limit {self.maximum_inference_age_sec:.4f} s"
                )

            action_vector = self._validated_vector(action, "action")
            uncertainty_vector = self._validated_vector(
                uncertainty, "uncertainty"
            )

            raw_message = Float64MultiArray()
            raw_message.data = action_vector.tolist()
            uncertainty_message = Float64MultiArray()
            uncertainty_message.data = uncertainty_vector.tolist()

            self.raw_publisher.publish(raw_message)
            self.uncertainty_publisher.publish(uncertainty_message)
            self.last_snapshot_stamp_ns = observation.stamp_ns

            state = (
                "INFERENCE_OK_DISABLED"
                if self.physically_disabled
                else "INFERENCE_OK_RAW_ONLY"
            )
            self._publish_status(
                state,
                latency_ms=latency_sec * 1000.0,
                image_age_ms=float(observation.image_age_sec) * 1000.0,
                state_age_ms=float(observation.state_age_sec) * 1000.0,
            )
        except Exception as error:  # Keep the timer alive after transient failures.
            reason = str(error)
            self._publish_status("INFERENCE_BLOCKED", reason=reason)
            self.get_logger().warning(f"Inference blocked: {reason}")


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: ACTInferenceNode | None = None
    try:
        node = ACTInferenceNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

```

### `act_pkg/act_pkg/runner.py`
```python
from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Sequence

# Store module names rather than importing every command at process startup.
# Training images intentionally do not contain ROS 2 Python packages such as
# rclpy, cv_bridge, or cam_pkg. Lazy importing allows convert/train/evaluate to
# run there while infer/filter remain available in the ROS runtime image.
COMMAND_MODULES: dict[str, str] = {
    "convert": "act_pkg.dataset_converter",
    "train": "act_pkg.train_act",
    "evaluate": "act_pkg.evaluate_act",
    "infer": "act_pkg.inference_node",
    "filter": "act_pkg.filter_node",
}


def load_handler(command: str) -> Callable[[Sequence[str] | None], None]:
    module_name = COMMAND_MODULES[command]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        # Give a targeted explanation only when the selected runtime command
        # needs ROS dependencies that are absent from the training image.
        if command in {"infer", "filter"} and error.name in {
            "rclpy",
            "cv_bridge",
            "cam_pkg",
            "sensor_msgs",
            "geometry_msgs",
            "std_msgs",
            "std_srvs",
        }:
            raise RuntimeError(
                f"The '{command}' command requires the ROS runtime image; "
                "launch with 'python3 scripts/launch.py runtime -- ...'. "
                f"Missing module: {error.name}"
            ) from error
        raise

    handler = getattr(module, "main", None)
    if not callable(handler):
        raise RuntimeError(f"{module_name} does not expose a callable main()")
    return handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="act_runner",
        description=(
            "ACT dataset conversion, training, evaluation, ROS inference, "
            "and command filtering."
        ),
    )
    parser.add_argument("command", choices=tuple(COMMAND_MODULES))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    arguments, remaining = parser.parse_known_args(argv)
    load_handler(arguments.command)(list(remaining))


if __name__ == "__main__":
    main()

```

### `act_pkg/config/deploy_act.yaml`
```yaml
act_inference_node:
  ros__parameters:
    checkpoints:
      - "/workspace/outputs/act/batting_v1/seed_0/checkpoints/last/pretrained_model"

    device: "cuda"
    inference_rate_hz: 60.0 # executed number of steps is same as `execution_horizon` in train_act.yaml. Now 6 step / 60 Hz = 0.1 sec.
    image_size: [512, 512]
    maximum_inference_age_sec: 0.05
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05

    physically_disabled: true

    use_ee_pose: false
    use_ee_twist: false
    use_ft: false

act_command_filter_node:
  ros__parameters:
    control_rate_hz: 100.0
    command_timeout_sec: 0.30 # tolearant watchdog for maximum discrepancy for each action.
    action_lowpass_hz: 15.0

    maximum_joint_velocity:
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14

    maximum_joint_acceleration:
      - 4.71
      - 4.71
      - 4.71
      - 4.71
      - 4.71
      - 4.71

    # Keep false until the complete command path has been verified.
    start_armed: false
```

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

### `act_pkg/act_pkg/test_img_process.py`
```python
"""Compare raw cameras and DIS/BGS in a 2x2 video dashboard."""
from __future__ import annotations
import argparse
from collections import deque
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import yaml
from .optflow import DISConfig, DISProcessor
from .bgs import BGSConfig, BGSProcessor


def read_config(path):
    with Path(path).open(encoding='utf-8') as f:
        dataset = yaml.safe_load(f)['dataset']
    cfg = dataset.get('image_processing', {})
    method = str(cfg.get('method', 'dis')).lower()
    if method not in ('none', 'dis', 'bgs'):
        raise ValueError('image_processing.method must be none, dis, or bgs')
    return dataset, cfg, method


def frames_in(folder):
    paths = sorted(folder.glob('*.png'))
    if not paths:
        raise FileNotFoundError(f'No PNG images: {folder}')
    return paths


def read_rgb(path, size):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unable to read {path}')
    return cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def panel(rgb, title):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0,0), (min(bgr.shape[1]-1,430),32), (18,18,18), -1)
    cv2.putText(bgr,title,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    return bgr


def run(root, config_path, output, method_override=None, show=False, max_frames=None):
    dataset, settings, method = read_config(config_path)
    if method_override:
        method = method_override
    size_hw = dataset.get('image_size',[512,512])
    height,width = map(int,size_hw)
    size=(width,height)
    left,right = frames_in(Path(root)/'image1'),frames_in(Path(root)/'image2')
    if len(left) != len(right):
        raise ValueError(f'Camera frame count mismatch: {len(left)} vs {len(right)}')
    if [p.name for p in left] != [p.name for p in right]:
        raise ValueError('Camera PNG basenames must match for synchronized comparison')
    fps = float(dataset.get('fps',60))
    dis_cfg = DISConfig.from_mapping(settings.get('dis',{}))
    bgs_cfg = BGSConfig.from_mapping(settings.get('bgs',{}))
    lag = dis_cfg.baseline_frames if method=='dis' else bgs_cfg.baseline_frames if method=='bgs' else 0
    processors = ([DISProcessor(dis_cfg),DISProcessor(dis_cfg)] if method=='dis'
                  else [BGSProcessor(bgs_cfg),BGSProcessor(bgs_cfg)] if method=='bgs' else [])
    histories = [deque(maxlen=lag+1),deque(maxlen=lag+1)]
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width*2,height*2))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot create {output}')
    count=min(len(left),len(right),max_frames if max_frames is not None else len(left))
    processed=0
    started=perf_counter()
    try:
        for i in range(count):
            loop_start=perf_counter()
            current=[read_rgb(left[i],size),read_rgb(right[i],size)]
            results=[]
            for camera in range(2):
                histories[camera].append(current[camera])
                if method=='none':
                    result=current[camera]
                elif len(histories[camera])<lag+1:
                    result=np.zeros_like(current[camera])
                elif method=='dis':
                    result=processors[camera].process(histories[camera][0],current[camera])
                else:
                    result=processors[camera].process(list(histories[camera]))
                results.append(result)
            processed+=1
            elapsed=perf_counter()-started
            avg_fps=processed/max(elapsed,1e-9)
            dashboard=np.vstack((np.hstack((panel(current[0],f'Original image1 | {avg_fps:.1f} fps'),
                                            panel(current[1],'Original image2'))),
                                 np.hstack((panel(results[0],f'{method.upper()} image1'),
                                            panel(results[1],f'{method.upper()} image2')))))
            writer.write(dashboard)
            if show:
                cv2.imshow('Image processing comparison',dashboard)
                if cv2.waitKey(1)&255==27:
                    break
    finally:
        writer.release()
        if show:
            cv2.destroyAllWindows()
    elapsed=perf_counter()-started
    print(f'method={method} frames={processed} throughput_fps={processed/max(elapsed,1e-9):.2f} output={output}')


def main(argv=None):
    parser=argparse.ArgumentParser(description='DIS / BGS comparison dashboard')
    parser.add_argument('--root',required=True,help='Folder containing image1/ and image2/')
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',default='/workspace/outputs/img_process_test.mp4')
    parser.add_argument('--method',choices=('none','dis','bgs'))
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--max-frames',type=int)
    args=parser.parse_args(argv)
    run(args.root,args.config,args.output,args.method,args.show,args.max_frames)

if __name__=='__main__':
    main()

```

###  `act_pkg/config/dataset.yaml`
```yaml
dataset:
  raw_root: /workspace/datasets/raw
  episode_glob: "episode_*"
  output_root: /workspace/datasets/lerobot/ur5e_batting_ximea
  repo_id: local/ur5e_batting_ximea
  task: "bat the ball"
  fps: 60
  image_size: [512, 512]
  use_videos: true
  overwrite: true
  use_ee_pose: false
  use_ee_twist: false
  use_ft: false

  # Keep measured UR joint angles as proprioceptive observations.
  observation_source: q_robot
  
  # Choose q_gello_velocity (leader intent) or q_robot_velocity (executed motion).
  # Both are derivatives of joint POSITIONS using synchronized CSV timestamps.
  # This is NOT a GELLO position command and must not be sent to a position controller.
  # test command (visualize which is better.)
  # Launch docker : cd ~/imitation_ws && python3 scripts/launch.py runtime --name imitation_runtime_touch_build --keep
  # python3 -m act_pkg.compare_gello_robot --csv /workspace/datasets/raw/episode_000002/data.csv --output-dir /workspace/outputs/gello_robot_comparison --lowpass-hz 20.0
  action_source: q_gello_velocity
  
  # Preserve relatively fast human motion.
  # Fourth-order Butterworth, zero-phase filtering.
  action_lowpass_hz: 5.0 # 1.0 Hz: 159 ms, 2.0 Hz : 80 ms, 5.0 Hz : 32 ms.  
  # to Preserves faster intended motion. 
  # Most voluntary human movements operate at ~0.5 to 5 Hz for whole-body or limb cycles : https://ieeexplore.ieee.org/document/6290939, https://arxiv.org/html/2511.06796v1 
  # Per-joint velocity clipping in rad/s; use validated operational limits, not just motor specs.
  
  action_abs_limits: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
  splits:
    train:
      ranges: [[1, 100]]
      output_root: /workspace/datasets/lerobot/ur5e_batting_ximea_train
      repo_id: local/ur5e_batting_ximea_train
    validation:
      ranges: [[101, 124]]
      output_root: /workspace/datasets/lerobot/ur5e_batting_ximea_validation
      repo_id: local/ur5e_batting_ximea_validation
      
  augment:
    enabled: true
    augmentation_factor: 1.5
    seed: 42
    index_start: 100000
    overwrite: true
    brightness:
      enabled: true
      min_factor: 0.8
      max_factor: 1.25
    rotation:
      enabled: true
      max_degrees: 2.5

  # ACT uses the standard LeRobot shared RGB backbone for all four image keys.
  # No custom architecture fork; feature tokens remain separate by camera key.
  image_processing:
    enabled: true       # false means original two RGB cameras only
    method: dis         # none | dis
    dis:
      enabled: true
      baseline_frames: 3  # 0.05 s at 60 Hz
      preset: ULTRAFAST
      max_visual_motion_px: 40.0 # 10.0 < 20.0=30.0 = 40.0

    # valid only at test_img_process.py
    bgs: # a bit noisy.
      enabled: false
      baseline_frames: 30  # 0.5 s at 60 fps
      n_overlay: 3       # 3: 50 fps. comparisons at offsets 10, 20, 30
      threshold: 15
      morph_kernel: 3
      dilation_iterations: 2
      min_bbox_size: 15 # length (width, height)
      max_bbox_size: 100 # length (width, height)
```

### Reference (No force/toque information is necessary for ACT_PKG): `diffusion_pkg/diffusion_pkg/observation_buffer.py`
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

### `diffusion_pkg/diffusion_pkg/policy_adapter.py` : Be careful in implementing Async. version. I am using LeRobot v0.4.3. If you use wrong version which is not compatible with this version, async version does not work.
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
### `diffusion_pkg/diffusion_pkg/inference_node.py`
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

### `diffusion_pkg/config/deploy_async_baseline.yaml`
```yaml
diffusion_inference_node:
  ros__parameters:
    policy_mode: baseline
    checkpoints:
      - /workspace/outputs/diffusion/baseline/seed_0/checkpoints/last/pretrained_model
    device: cuda
    executor_threads: 4
    inference_rate_hz: 60.0 # >> 60 Hz by increasing the n_action_steps to 12
    prefetch_remaining: 8 # >> 8 if 60 Hz
    maximum_sampling_latency_sec: 0.15
    image_size: [512, 512]
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    physically_disabled: true

```