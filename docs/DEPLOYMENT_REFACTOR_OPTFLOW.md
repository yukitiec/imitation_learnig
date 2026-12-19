# Update for Runtime (Deployment) Files
- I need to update runtime files to accomodate optical flow-image including or not according to yaml file settings.
- Additionally, as revealed in `act_pkg` implementations, preprocessing and postprocessing should be separately performed.
- I will update runtime and evaluation files for `touch_pkg`, `diffusion_pkg` and `flow_pkg`.
	- I also check training pipeline to check whehter training properly handles data.
- Second, I will update `touch_pkg`.
- Regarding `touch_pkg`, not only optical flow computation but also AsyncACT modules do I need in the same way as `act_pkg`.
- What I need to revise would be `touch_pkg/touch_pkg/{observation_buffer.py, policy_adapter.py, inference_node.py, runner.py (optional)}` for deployment, `touch_pkg/touch_pkg/{evaluate_force_dreaming.py, evaluate_force_act.py, evaluation_wrench.py}` and `touch_pkg/config/{deploy_force_act.yaml, deploy_force_dreaming.yaml}`. For training, I need to check `touch_pkg/touch_pkg/{train_force_act.py, train_force_dreaming.py}`
- Please refer to  `act_pkg/act_pkg/ {observation_buffer.py, policy_adapter.py, inference_node.py}`, `act_pkg/config/deploy_async_baseline.yaml` for AsyncACT.
- Please leave original and meaningful comments.
- Please maintain the human-readable format.

## Files

### `touch_pkg/touch_pkg/observation_buffer.py`
```python
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import RLock
from typing import Any

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from act_pkg.observation_buffer import ObservationSnapshot
from cam_pkg.msg import SynchronizedImages

DOF = 6
STATE_DIM = 12


@dataclass(frozen=True)
class ForceCalibrationConfig:
    samples: int = 60
    clip_force_newton: float = 200.0
    clip_torque_newton_meter: float = 20.0
    maximum_std_force_newton: float = 0.5
    maximum_std_torque_newton_meter: float = 0.05

    def validate(self) -> None:
        if self.samples < 10:
            raise ValueError("force calibration requires at least 10 samples")
        for name, value in {
            "clip_force_newton": self.clip_force_newton,
            "clip_torque_newton_meter": self.clip_torque_newton_meter,
            "maximum_std_force_newton": self.maximum_std_force_newton,
            "maximum_std_torque_newton_meter": self.maximum_std_torque_newton_meter,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class _TimedArray:
    stamp_ns: int
    value: np.ndarray


@dataclass(frozen=True)
class _TimedImages:
    stamp_ns: int
    left_rgb: np.ndarray
    right_rgb: np.ndarray


class ForceObservationBuffer:
    """Thread-safe 12D force observation buffer with stationary bias calibration."""

    def __init__(
        self,
        node: rclpy.node.Node,
        *,
        image_size: tuple[int, int],
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        calibration: ForceCalibrationConfig,
        wrench_topic: str = "/ur_ft",
        callback_group=None,
    ) -> None:
        calibration.validate()
        width, height = map(int, image_size)
        if width <= 0 or height <= 0:
            raise ValueError("image_size must be positive (width, height)")
        for name, value in {
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not wrench_topic.startswith("/"):
            raise ValueError("wrench_topic must be absolute")

        self._node = node
        self._bridge = CvBridge()
        self._width = width
        self._height = height
        self._maximum_image_age_sec = float(maximum_image_age_sec)
        self._maximum_state_age_sec = float(maximum_state_age_sec)
        self._calibration = calibration
        self._lock = RLock()
        self._images: _TimedImages | None = None
        self._q_robot: _TimedArray | None = None
        self._raw_wrench: _TimedArray | None = None
        self._calibration_samples: deque[np.ndarray] = deque(maxlen=calibration.samples)
        self._bias: np.ndarray | None = None
        self._last_unstable_warning_ns = 0
        self._last_image_error_ns = 0

        sensor_qos = rclpy.qos.qos_profile_sensor_data
        self._subscriptions = (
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
            node.create_subscription(
                Float64MultiArray,
                wrench_topic,
                self._wrench_callback,
                sensor_qos,
                callback_group=callback_group,
            ),
        )

    @staticmethod
    def _stamp_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    @staticmethod
    def _age_sec(now_ns: int, stamp_ns: int, name: str) -> float:
        age = (now_ns - stamp_ns) * 1.0e-9
        if not np.isfinite(age) or age < 0.0:
            raise RuntimeError(f"{name} has invalid age: {age:.6f} s")
        return age

    @property
    def calibrated(self) -> bool:
        with self._lock:
            return self._bias is not None

    @property
    def calibration_progress(self) -> tuple[int, int]:
        with self._lock:
            return len(self._calibration_samples), self._calibration.samples

    @property
    def calibration_bias(self) -> np.ndarray | None:
        with self._lock:
            return None if self._bias is None else self._bias.copy()

    def reset_calibration(self) -> None:
        with self._lock:
            self._calibration_samples.clear()
            self._bias = None
            self._raw_wrench = None
            self._last_unstable_warning_ns = 0
        self._node.get_logger().warning(
            "F/T calibration reset; inference is blocked until recalibration."
        )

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
                raise ValueError(f"invalid RGB image shapes: {left.shape}, {right.shape}")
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
        stamp_ns = self._stamp_ns(message.header.stamp)
        if stamp_ns <= 0:
            stamp_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            self._q_robot = _TimedArray(stamp_ns, value.copy())

    def _wrench_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) != DOF:
            return
        value = np.asarray(message.data, dtype=np.float32)
        if value.shape != (DOF,) or not np.isfinite(value).all():
            return
        stamp_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            self._raw_wrench = _TimedArray(stamp_ns, value.copy())
            if self._bias is not None:
                return
            self._calibration_samples.append(value.copy())
            if len(self._calibration_samples) < self._calibration.samples:
                return
            window = np.stack(tuple(self._calibration_samples), axis=0)
            std = window.std(axis=0, dtype=np.float64)
            stationary = bool(
                np.all(std[:3] <= self._calibration.maximum_std_force_newton)
                and np.all(std[3:] <= self._calibration.maximum_std_torque_newton_meter)
            )
            if stationary:
                self._bias = window.mean(axis=0, dtype=np.float64).astype(np.float32)
                self._node.get_logger().info(
                    f"F/T calibration complete: bias={self._bias.tolist()}, std={std.tolist()}"
                )
            elif stamp_ns - self._last_unstable_warning_ns >= 1_000_000_000:
                self._last_unstable_warning_ns = stamp_ns
                self._node.get_logger().warning(
                    f"F/T calibration window is not stationary: std={std.tolist()}"
                )

    def snapshot(self) -> ObservationSnapshot:
        now_ns = self._node.get_clock().now().nanoseconds
        with self._lock:
            images = self._images
            q_robot = self._q_robot
            raw_wrench = self._raw_wrench
            bias = None if self._bias is None else self._bias.copy()
            calibration_count = len(self._calibration_samples)
            if images is None:
                image_stamp_ns = 0
                left = right = None
            else:
                image_stamp_ns = images.stamp_ns
                left = images.left_rgb.copy()
                right = images.right_rgb.copy()
            q_value = None if q_robot is None else q_robot.value.copy()
            q_stamp_ns = 0 if q_robot is None else q_robot.stamp_ns
            wrench_value = None if raw_wrench is None else raw_wrench.value.copy()
            wrench_stamp_ns = 0 if raw_wrench is None else raw_wrench.stamp_ns

        if left is None or right is None:
            raise RuntimeError("camera pair unavailable")
        if q_value is None:
            raise RuntimeError("robot state unavailable")
        if wrench_value is None:
            raise RuntimeError("F/T sample unavailable")
        if bias is None:
            raise RuntimeError(
                f"F/T calibration incomplete: {calibration_count}/{self._calibration.samples}"
            )
        image_age = self._age_sec(now_ns, image_stamp_ns, "camera pair")
        state_age = self._age_sec(now_ns, q_stamp_ns, "robot state")
        wrench_age = self._age_sec(now_ns, wrench_stamp_ns, "F/T sample")
        if image_age > self._maximum_image_age_sec:
            raise RuntimeError(f"camera pair stale: {image_age:.4f} s")
        if state_age > self._maximum_state_age_sec:
            raise RuntimeError(f"robot state stale: {state_age:.4f} s")
        if wrench_age > self._maximum_state_age_sec:
            raise RuntimeError(f"F/T sample stale: {wrench_age:.4f} s")

        calibrated_ft = wrench_value - bias
        calibrated_ft[:3] = np.clip(
            calibrated_ft[:3],
            -self._calibration.clip_force_newton,
            self._calibration.clip_force_newton,
        )
        calibrated_ft[3:] = np.clip(
            calibrated_ft[3:],
            -self._calibration.clip_torque_newton_meter,
            self._calibration.clip_torque_newton_meter,
        )
        state = np.concatenate((q_value, calibrated_ft), axis=0).astype(np.float32, copy=False)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise RuntimeError(f"Invalid force-conditioned state: {state.shape}")
        return ObservationSnapshot(
            stamp_ns=max(image_stamp_ns, q_stamp_ns, wrench_stamp_ns),
            state=state,
            left_rgb=left,
            right_rgb=right,
            ee_pose=None,
            ee_twist=None,
            force_torque=calibrated_ft.astype(np.float32, copy=False),
            image_age_sec=image_age,
            state_age_sec=max(state_age, wrench_age),
        )

```

## `touch_pkg/touch_pkg/policy_adapter.py`
```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from act_pkg.policy_adapter import ACTPolicyAdapter
from act_pkg.observation_buffer import ObservationSnapshot


class ForceACTPolicyAdapter(ACTPolicyAdapter):
    """Deploys Step 7 or Step 8 checkpoints through the same ACT action path.

    Force-dreaming's auxiliary head is training-only. Deployment intentionally
    loads only `pretrained_model`, exactly like force-conditioned ACT.
    """

    SUPPORTED_MODES = {"force_conditioned", "force_dreaming"}

    def __init__(
        self,
        checkpoints: Iterable[str | Path],
        *,
        policy_mode: str,
        device: str = "cuda",
    ) -> None:
        if policy_mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"policy_mode must be one of {sorted(self.SUPPORTED_MODES)}"
            )
        self.policy_mode = policy_mode
        resolved = [self._deployment_checkpoint(Path(value), policy_mode) for value in checkpoints]
        super().__init__(resolved, device)
        for checkpoint, policy in zip(resolved, self.policies, strict=True):
            shapes = getattr(policy.config, "input_features", None)
            if shapes is not None:
                feature = shapes.get("observation.state")
                shape = getattr(feature, "shape", None)
                if shape is not None and tuple(shape) != (12,):
                    raise ValueError(
                        f"Checkpoint {checkpoint} expects state {shape}, not [12]"
                    )

    @staticmethod
    def _deployment_checkpoint(path: Path, mode: str) -> Path:
        path = path.expanduser().resolve()
        candidates = [path, path / "pretrained_model"]
        for candidate in candidates:
            if candidate.is_dir() and any(
                (candidate / name).is_file()
                for name in ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")
            ):
                if mode == "force_dreaming" and candidate.name != "pretrained_model":
                    nested = candidate / "pretrained_model"
                    if nested.is_dir():
                        return nested
                return candidate
        raise FileNotFoundError(f"No deployable ACT pretrained_model under {path}")

    def predict(self, observation: ObservationSnapshot) -> tuple[np.ndarray, np.ndarray]:
        if observation.state.shape != (12,):
            raise RuntimeError(
                f"Force ACT requires 12D [q_robot, ft] state; got {observation.state.shape}"
            )

        return super().predict(observation)

```

## `touch_pkg/touch_pkg/inference_node.py`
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
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from .observation_buffer import ForceCalibrationConfig, ForceObservationBuffer
from .policy_adapter import ForceACTPolicyAdapter

DOF = 6
DEFAULT_IMAGE_SIZE = (512, 512)
SUPPORTED_POLICY_MODES = ("force_conditioned", "force_dreaming")


class ForceACTInferenceNode(Node):
    """Publish validated raw predictions from Step 7 or Step 8 ACT policies.

    This node publishes only ``/learned_qdot_raw`` and ensemble uncertainty.
    The model-independent ``act_pkg`` filter remains responsible for arming,
    watchdogs, filtering, acceleration limiting, and ``/robot_qdot_cmd``.
    """

    def __init__(self) -> None:
        super().__init__("force_act_inference_node")

        self.checkpoint_paths = self._declare_checkpoint_paths()
        self.policy_mode = str(
            self.declare_parameter("policy_mode", "force_conditioned").value
        )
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
        wrench_topic = str(
            self.declare_parameter("wrench_topic", "/ur_ft").value
        )
        calibration = self._declare_force_calibration()

        self._validate_configuration(
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            wrench_topic=wrench_topic,
            calibration=calibration,
        )

        self.adapter = ForceACTPolicyAdapter(
            [str(path) for path in self.checkpoint_paths],
            policy_mode=self.policy_mode,
            device=self.device,
        )
        self.buffer = ForceObservationBuffer(
            self,
            image_size=self.image_size,
            maximum_image_age_sec=maximum_image_age_sec,
            maximum_state_age_sec=maximum_state_age_sec,
            calibration=calibration,
            wrench_topic=wrench_topic,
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
        self.reset_calibration_service = self.create_service(
            Trigger,
            "/force_policy/reset_calibration",
            self._reset_calibration,
        )

        self.last_snapshot_stamp_ns: int | None = None
        self.timer = self.create_timer(1.0 / self.inference_rate_hz, self._infer)

        initial_state = (
            "CALIBRATING_PHYSICALLY_DISABLED"
            if self.physically_disabled
            else "CALIBRATING_RAW_OUTPUT_ONLY"
        )
        calibration_count, calibration_required = self.buffer.calibration_progress
        self._publish_status(
            initial_state,
            policy_mode=self.policy_mode,
            calibration=f"{calibration_count}/{calibration_required}",
        )
        self.get_logger().warning(
            "Force ACT inference publishes /learned_qdot_raw only. "
            "It never publishes /robot_qdot_cmd."
        )
        self.get_logger().info(
            f"Loaded {len(self.checkpoint_paths)} checkpoint(s), "
            f"mode='{self.policy_mode}', device='{self.device}', "
            f"rate={self.inference_rate_hz:.2f} Hz."
        )

    def _declare_checkpoint_paths(self) -> tuple[Path, ...]:
        descriptor = ParameterDescriptor(
            type=ParameterType.PARAMETER_STRING_ARRAY,
            description=(
                "Ordered list of Step 7 or Step 8 ACT checkpoint directories. "
                "Step 8 entries may be checkpoint directories or pretrained_model."
            ),
        )
        parameter = self.declare_parameter(
            "checkpoints",
            Parameter.Type.STRING_ARRAY,
            descriptor=descriptor,
        )
        raw_checkpoints = list(parameter.value)
        if not raw_checkpoints:
            raise ValueError(
                "Parameter 'checkpoints' must contain at least one checkpoint directory."
            )

        paths: list[Path] = []
        missing: list[str] = []
        for raw_path in raw_checkpoints:
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError(
                    "Every entry in parameter 'checkpoints' must be a non-empty string."
                )
            path = Path(raw_path).expanduser().resolve()
            paths.append(path)
            if not path.is_dir():
                missing.append(str(path))
        if missing:
            raise FileNotFoundError(
                "The following checkpoint directories do not exist: "
                + ", ".join(missing)
            )
        return tuple(paths)

    def _declare_image_size(self) -> tuple[int, int]:
        parameter = self.declare_parameter(
            "image_size",
            list(DEFAULT_IMAGE_SIZE),
            descriptor=ParameterDescriptor(
                description="Inference image size as [width, height]."
            ),
        )
        values = list(parameter.value)
        if len(values) != 2:
            raise ValueError(
                "Parameter 'image_size' must have exactly two values: [width, height]."
            )
        width, height = int(values[0]), int(values[1])
        if width <= 0 or height <= 0:
            raise ValueError("Both image_size values must be positive.")
        return width, height

    def _declare_force_calibration(self) -> ForceCalibrationConfig:
        return ForceCalibrationConfig(
            samples=int(self.declare_parameter("ft_calibration_samples", 60).value),
            clip_force_newton=float(
                self.declare_parameter("clip_force_newton", 200.0).value
            ),
            clip_torque_newton_meter=float(
                self.declare_parameter("clip_torque_newton_meter", 20.0).value
            ),
            maximum_std_force_newton=float(
                self.declare_parameter("calibration_max_force_std", 0.5).value
            ),
            maximum_std_torque_newton_meter=float(
                self.declare_parameter("calibration_max_torque_std", 0.05).value
            ),
        )

    def _validate_configuration(
        self,
        *,
        maximum_image_age_sec: float,
        maximum_state_age_sec: float,
        wrench_topic: str,
        calibration: ForceCalibrationConfig,
    ) -> None:
        finite_positive = {
            "inference_rate_hz": self.inference_rate_hz,
            "maximum_inference_age_sec": self.maximum_inference_age_sec,
            "maximum_image_age_sec": maximum_image_age_sec,
            "maximum_state_age_sec": maximum_state_age_sec,
            "clip_force_newton": calibration.clip_force_newton,
            "clip_torque_newton_meter": calibration.clip_torque_newton_meter,
            "calibration_max_force_std": calibration.maximum_std_force_newton,
            "calibration_max_torque_std": calibration.maximum_std_torque_newton_meter,
        }
        for name, value in finite_positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"Parameter '{name}' must be finite and positive.")
        if calibration.samples < 10:
            raise ValueError("Parameter 'ft_calibration_samples' must be at least 10.")
        if self.policy_mode not in SUPPORTED_POLICY_MODES:
            raise ValueError(
                f"Parameter 'policy_mode' must be one of {SUPPORTED_POLICY_MODES}."
            )
        if not self.device.strip():
            raise ValueError("Parameter 'device' must not be empty.")
        if not wrench_topic.strip() or not wrench_topic.startswith("/"):
            raise ValueError("Parameter 'wrench_topic' must be an absolute ROS topic.")

    def _reset_calibration(self, request: Trigger.Request, response: Trigger.Response):
        del request
        self.buffer.reset_calibration()
        self.adapter.reset()
        self.last_snapshot_stamp_ns = None
        response.success = True
        response.message = "F/T calibration and policy action queues were reset."
        self._publish_status(
            "CALIBRATION_RESET",
            policy_mode=self.policy_mode,
            calibration="0/pending",
        )
        return response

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
                policy_mode=self.policy_mode,
                calibrated=True,
                latency_ms=latency_sec * 1000.0,
                image_age_ms=float(observation.image_age_sec) * 1000.0,
                state_age_ms=float(observation.state_age_sec) * 1000.0,
            )
        except Exception as error:  # Keep the timer alive after transient failures.
            count, required = self.buffer.calibration_progress
            reason = str(error)
            self._publish_status(
                "INFERENCE_BLOCKED",
                policy_mode=self.policy_mode,
                reason=reason,
                calibration=f"{count}/{required}",
            )
            self.get_logger().warning(f"Inference blocked: {reason}")


def main(args: Sequence[str] | None = None) -> None:
    rclpy.init(args=args)
    node: ForceACTInferenceNode | None = None
    try:
        node = ForceACTInferenceNode()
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

## `touch_pkg/touch_pkg/runner.py` 
```python
"""Touch CLI with lazy imports for ROS-independent training and evaluation."""
from __future__ import annotations
import argparse
import importlib
from collections.abc import Sequence

# Lazy imports prevent ROS dependencies from loading during training.
COMMANDS = {
    'validate': 'touch_pkg.dataset_validator',
    'prepare': 'touch_pkg.prepare_force',
    'convert': 'touch_pkg.dataset_converter',
    'train': 'touch_pkg.train_force_act',
    'evaluate': 'touch_pkg.evaluate_force_act',
    'dream-train': 'touch_pkg.train_force_dreaming',
    'dream-evaluate': 'touch_pkg.evaluate_force_dreaming',
    'infer': 'touch_pkg.inference_node',
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner')
    parser.add_argument('command', choices=tuple(COMMANDS))
    args, remainder = parser.parse_known_args(argv)
    if remainder[:1] == ['--']:
        remainder = remainder[1:]
    module = importlib.import_module(COMMANDS[args.command])
    entrypoint = getattr(module, 'main', None)
    if not callable(entrypoint):
        raise RuntimeError(f'{COMMANDS[args.command]} has no callable main')
    entrypoint(list(remainder))


if __name__ == '__main__':
    main()

```

## `touch_pkg/touch_pkg/evaluate_force_dreaming.py`
```python
"""Action-only offline replay for force-dreaming ACT checkpoints.

This evaluates the saved ACT policy, NOT the auxiliary force prediction head.
"""
from __future__ import annotations
import argparse
import tempfile
from pathlib import Path
import yaml
from .step7_config import load_yaml
from .evaluation_config import configure_act_evaluation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner dream-evaluate')
    parser.add_argument('--config', required=True)
    parser.add_argument('--wrench-only', action='store_true', help='Only run teacher-conditioned wrench diagnostics')
    parser.add_argument('--skip-wrench', action='store_true', help='Only run action evaluation')
    parser.add_argument('--dataset-config', default='/workspace/src/touch_pkg/config/dataset_force_act.yaml')
    args = parser.parse_args(argv)
    evaluation = load_yaml(args.config)
    dataset = load_yaml(args.dataset_config)
    resolved = configure_act_evaluation(evaluation, dataset, force_dreaming=True)
    checkpoint = Path(resolved['evaluation']['checkpoints'][0]).expanduser().resolve()
    numbered = checkpoint.parent if checkpoint.name == 'pretrained_model' else checkpoint
    # Ensure auxiliary head exists for this checkpoint, even though it is not evaluated.
    if not (numbered/'force_dream_head.pt').is_file():
        raise FileNotFoundError(f'Force-dreaming checkpoint lacks force head: {numbered}')
    if args.wrench_only and args.skip_wrench:
        parser.error('--wrench-only and --skip-wrench are mutually exclusive')
    if not args.skip_wrench:
        from .evaluation_wrench import run_wrench_diagnostic
        path = run_wrench_diagnostic(resolved, dataset)
        print(f'[touch_pkg] Teacher-conditioned wrench diagnostics: {path}')
    if args.wrench_only:
        return
    with tempfile.TemporaryDirectory(prefix='touch_dream_evaluation_') as directory:
        path = Path(directory)/'evaluate_act.yaml'
        path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding='utf-8')
        from act_pkg.evaluate_act import evaluate
        evaluate(str(path))


if __name__ == '__main__':
    main()

```

## `touch_pkg/touch_pkg/evaluate_force_act.py`
```python
"""Two-protocol force-conditioned ACT evaluation using shared ACT metrics."""
from __future__ import annotations
import argparse
import tempfile
from pathlib import Path
from typing import Any
import yaml
from .step7_config import load_yaml, validate_step7_config
from .evaluation_config import (EXPECTED_STATE_DIM, require_mapping,
    validation_root, validation_ranges, verify_force_dataset,
    verify_raw_episode_mapping, configure_act_evaluation)


def materialize_evaluation_configs(evaluation_path: Path, dataset_path: Path
                                   ) -> tuple[tempfile.TemporaryDirectory, Path]:
    """Preserve the original helper API, but produce a validated ACT YAML."""
    evaluation = load_yaml(evaluation_path)
    dataset = load_yaml(dataset_path)
    resolved = configure_act_evaluation(evaluation, dataset)
    temporary = tempfile.TemporaryDirectory(prefix='touch_force_evaluation_')
    path = Path(temporary.name)/'evaluate_force_act.yaml'
    path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding='utf-8')
    return temporary, path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner evaluate')
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset-config', default='/workspace/src/touch_pkg/config/dataset_force_act.yaml')
    parser.add_argument('--step7-config', default='/workspace/src/touch_pkg/config/step7_force_act.yaml')
    args = parser.parse_args(argv)
    validate_step7_config(load_yaml(args.step7_config))
    temporary, path = materialize_evaluation_configs(Path(args.config), Path(args.dataset_config))
    try:
        from act_pkg.evaluate_act import evaluate
        evaluate(str(path))
    finally:
        temporary.cleanup()


if __name__ == '__main__':
    main()

```

## `touch_pkg/touch_pkg/evaluation_wrench.py` 
```python
"""Teacher-conditioned force-head diagnostic for ForceDreamingACT.

IMPORTANT: ACT's training forward pass conditions its VAE on recorded actions.
These are NOT deployable forecasts and are not comparable to action-only replay.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .evaluation_wrench_metrics import evaluate_wrench, summarize


def _stats(root):
    data = json.loads((root/'meta'/'stats.json').read_text(encoding='utf-8'))
    out = {}
    for feature, size in [('observation.state',12),('action',6)]:
        mean = np.asarray(data[feature]['mean'], dtype=np.float32).reshape(-1)
        std = np.asarray(data[feature]['std'], dtype=np.float32).reshape(-1)
        if len(mean)!=size or len(std)!=size or not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError(f'Invalid {feature} statistics')
        out[feature] = (mean, np.maximum(std,1e-6))
    return out


def _checkpoint(path):
    p = Path(path).expanduser().resolve()
    if p.name == 'pretrained_model':
        p = p.parent
    if not (p/'force_dream_head.pt').is_file() or not (p/'pretrained_model').is_dir():
        raise FileNotFoundError(f'Incomplete force-dreaming checkpoint: {p}')
    return p


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def run_wrench_diagnostic(evaluation: dict, dataset: dict) -> Path:
    """Compute time-aligned one-step force forecasts under teacher conditioning.

    The dataset must expose action windows matching the ACT training horizon.
    Ground truth wrench is taken from converted observation.state[-6:] at the
    corresponding frame, which preserves training preprocessing and units.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from .force_dreaming_model import ForceDreamingACT
    from act_pkg.evaluation_metrics import hit_events, condition
    from act_pkg.evaluation_conditions import load_positions

    cfg = evaluation['evaluation']; ds = evaluation['dataset']
    root = Path(ds['root']).expanduser().resolve()
    checkpoint_list = cfg['checkpoints']
    if len(checkpoint_list)!=1:
        raise ValueError('One force-dreaming checkpoint per evaluation')
    ckpt = _checkpoint(checkpoint_list[0])
    device = torch.device(cfg.get('device','cuda'))
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    policy = ACTPolicy.from_pretrained(ckpt/'pretrained_model').to(device).eval()
    model = ForceDreamingACT(policy).to(device).eval()
    state_dict = torch.load(ckpt/'force_dream_head.pt',map_location='cpu',weights_only=True)
    model.force_head.load_state_dict(state_dict,strict=True)
    stats = _stats(root)
    fps = float(ds.get('fps',60))
    horizon = int(policy.config.chunk_size)
    if horizon<1: raise ValueError('Invalid ACT chunk_size')
    delta = {'action':[i/fps for i in range(horizon)]}
    base = LeRobotDataset(ds['repo_id'],root=root,delta_timestamps=delta)
    by_episode=defaultdict(list)
    for i in range(len(base)):
        sample=base[i]
        by_episode[int(torch.as_tensor(sample['episode_index']).item())].append(sample)
    if len(by_episode)!=24: raise ValueError('Expected 24 episodes')
    hits=hit_events(Path(cfg['hit_csv']))
    positions=load_positions(Path(cfg['positions_csv']))
    out=Path(cfg['output_directory'])/'wrench_teacher_conditioned'
    if out.exists() and any(out.iterdir()) and not cfg.get('overwrite',False):
        raise FileExistsError(f'{out} exists; set evaluation.overwrite=true')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; reports=[]
    try:
        for raw_id,internal_id in zip(range(101,125),sorted(by_episode),strict=True):
            samples=by_episode[internal_id]
            raw=Path(ds['raw_root'])/f'episode_{raw_id:06d}'/'data.csv'
            with raw.open(newline='',encoding='utf-8') as f: records=list(csv.DictReader(f))
            if len(records)!=len(samples):
                raise ValueError(f'Raw/converted frame mismatch: {raw_id}')
            times=np.asarray([float(r['time']) for r in records]); hit_time,hit_frame=hits[raw_id]
            frames=[int(r['frame_index']) for r in records]
            if hit_frame not in frames or abs(times[frames.index(hit_frame)]-hit_time)>.1:
                raise ValueError(f'Hit alignment mismatch: {raw_id}')
            predictions=[]; targets=[]
            for index,sample in enumerate(samples):
                # The training VAE uses the recorded future action chunk.
                action=sample['action'].to(device).float()
                if action.shape != (horizon,6):
                    raise ValueError(f'Expected action [{horizon},6], got {tuple(action.shape)}')
                state=sample['observation.state'].to(device).float()
                if state.shape != (12,):
                    raise ValueError(f'Expected 12D state, got {tuple(state.shape)}')
                data={key:value.unsqueeze(0).to(device) for key,value in sample.items()
                      if key.startswith('observation.') and torch.is_tensor(value)}
                mean,std=stats['observation.state']; am,astd=stats['action']
                data['observation.state']=(state-torch.as_tensor(mean,device=device))/torch.as_tensor(std,device=device)
                data['observation.state']=data['observation.state'].unsqueeze(0)
                data['action']=((action-torch.as_tensor(am,device=device))/torch.as_tensor(astd,device=device)).unsqueeze(0)
                pad=sample.get('action_is_pad',torch.zeros(horizon,dtype=torch.bool))
                data['action_is_pad']=torch.as_tensor(pad,device=device).bool().reshape(1,horizon)
                if bool(data['action_is_pad'][0,0]):
                    raise ValueError(f'Invalid first action at episode {raw_id}, frame {index}')
                model._decoder_tokens=None
                with torch.inference_mode():
                    policy(data)
                    tokens=model._decoder_tokens
                    if tokens is None or tokens.ndim!=3 or tokens.shape[1]<1:
                        raise RuntimeError('ACT decoder token hook did not fire')
                    predicted=model.force_head(tokens[:,0,:]).squeeze(0)
                if predicted.shape!=(6,): raise ValueError('Unexpected force-head output')
                # Normalized target is observation.state[-6:], matching training.
                ft_mean,ft_std=mean[-6:],std[-6:]
                physical=predicted.cpu().numpy()*ft_std+ft_mean
                measured=state[-6:].cpu().numpy()
                predictions.append(physical);targets.append(measured)
                rows.append({'episode':raw_id,'condition':condition(raw_id),
                    'position':positions[raw_id],'frame':index,'time_s':float(times[index]),
                    **{f'pred_{j}':float(physical[j]) for j in range(6)},
                    **{f'target_{j}':float(measured[j]) for j in range(6)}})
            result=evaluate_wrench(times,np.asarray(predictions),np.asarray(targets),hit_time)
            reports.append({'episode':raw_id,'condition':condition(raw_id),
                            'position':positions[raw_id],**result})
            print(f'[wrench teacher-conditioned] episode={raw_id}',flush=True)
    finally:
        model.close()
    _write_csv(out/'frame_predictions.csv',rows)
    (out/'episode_metrics.json').write_text(json.dumps(reports,indent=2)+'\n',encoding='utf-8')
    aggregate=[]
    for group in ['holistic']+sorted({r['condition'] for r in reports})+sorted({r['condition']+'_'+r['position'] for r in reports}):
        chosen=[r for r in reports if group=='holistic' or r['condition']==group or r['condition']+'_'+r['position']==group]
        for window in ('overall','impact_pm0p5s'):
            for metric in ('force_norm_error_N','torque_norm_error_Nm'):
                # Episode-balanced mean of per-episode MAE/RMSE.
                values=np.asarray([r[window][metric]['mae'] for r in chosen])
                aggregate.append({'group':group,'window':window,'metric':metric,**summarize(values)})
    _write_csv(out/'episode_balanced_summary.csv',aggregate)
    (out/'manifest.json').write_text(json.dumps({
        'protocol':'teacher_conditioned_act_training_forward',
        'warning':'Ground-truth future action chunks are provided to ACT VAE; NOT an inference-time wrench forecast.',
        'head':'force_dream_head.pt','force_normalization':'observation.state[-6:] mean/std',
        'temporal_alignment':'decoder token 0 compared with converted state wrench at same frame',
        'checkpoint':str(ckpt),'episodes':24,'impact_window_s':0.5},indent=2)+'\n')
    return out

```

## `touch_pkg/config/deploy_force_act.yaml`
```yaml
force_act_inference_node:
  ros__parameters:
    # Select exactly one mode. Both deploy ordinary ACT pretrained_model folders.
    policy_mode: force_conditioned  # force_conditioned | force_dreaming
    checkpoints: # for ensemble action output : designate multiple pretrained models.
      - /workspace/outputs/touch/step7_force_act/seed_0/checkpoints/last/pretrained_model
      #- /workspace/outputs/touch/step7_force_act/seed_1/checkpoints/last/pretrained_model
      #- /workspace/outputs/touch/step7_force_act/seed_2/checkpoints/last/pretrained_model

    device: cuda
    inference_rate_hz: 60.0 
    # executed number of steps is same as `execution_horizon` in train_act.yaml. 
    # Now 6 step / 60 Hz = 0.1 sec.
    # if ACT inference time is large, i.e. over 16.7 ms, increasing execution_horizon would be good.
    image_size: [512, 512]
    maximum_inference_age_sec: 0.15
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    physically_disabled: true # true : disable the output.

    wrench_topic: /ur_ft
    ft_calibration_samples: 60 # 15 frames for stationay wrench calibration. 
    calibration_max_force_std: 0.5
    calibration_max_torque_std: 0.05
    clip_force_newton: 200.0
    clip_torque_newton_meter: 20.0

# Reuse act_pkg's existing filter node and its existing deploy_act.yaml limits.
# The inference node never publishes /robot_qdot_cmd.

```

## `touch_pkg/config/deploy_force_dreaming.yaml`
```yaml
force_act_inference_node:
  ros__parameters:
    policy_mode: force_dreaming
    checkpoints: # for ensemble action output : designate multiple pretrained models.
      - /workspace/outputs/touch/step8_force_dreaming/lambda_0.01/seed_0/checkpoints/last/pretrained_model
      #- /workspace/outputs/touch/step8_force_dreaming/lambda_0.05/seed_1/checkpoints/last/pretrained_model
      #- /workspace/outputs/touch/step8_force_dreaming/lambda_0.05/seed_2/checkpoints/last/pretrained_model
    device: cuda
    inference_rate_hz: 60.0 # executed number of steps is same as `execution_horizon` in train_act.yaml. Now 6 step / 60 Hz = 0.1 sec.
    image_size: [512, 512]
    maximum_inference_age_sec: 0.1 # admissible gap between each act infenrece. 4 Hz
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    physically_disabled: true

    wrench_topic: /ur_ft
    ft_calibration_samples: 60 # 15 frames for stationary wrench calibration.
    calibration_max_force_std: 0.5
    calibration_max_torque_std: 0.05
    clip_force_newton: 200.0
    clip_torque_newton_meter: 20.0

```

## `touch_pkg/touch_pkg/train_force_act.py`
```python
"""Force-conditioned ACT launcher delegated to the current act_pkg trainer.

Supports post-training --select-best-only without retraining or deleting weights.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml
from .step7_config import load_yaml, validate_step7_config


def set_steps(document: dict[str, Any], value: int) -> None:
    training = document.get('training')
    if not isinstance(training, dict) or 'steps' not in training:
        raise ValueError('train_force_act.yaml must contain training.steps')
    if value < 1:
        raise ValueError('--max-steps must be positive')
    training['steps'] = value


def verify_force_dataset(config: dict[str, Any]) -> None:
    dataset = config.get('dataset')
    if not isinstance(dataset, dict):
        raise ValueError('dataset must be a mapping')
    info = Path(dataset['root']).expanduser().resolve() / 'meta' / 'info.json'
    if not info.is_file():
        raise FileNotFoundError(info)
    metadata = json.loads(info.read_text(encoding='utf-8'))
    if metadata.get('features', {}).get('observation.state', {}).get('shape') != [12]:
        raise ValueError('Force ACT requires 12D observation.state')


def materialize_act_config(force_config: dict[str, Any], seed: int,
                           maximum_steps: int | None) -> tuple[Path, tempfile.TemporaryDirectory]:
    """Translate force YAML into an ACT YAML without changing the original."""
    if seed < 0:
        raise ValueError('seed must be nonnegative')
    document = copy.deepcopy(force_config)
    if maximum_steps is not None:
        set_steps(document, maximum_steps)
    output = document.setdefault('output', {})
    policy = document.setdefault('policy', {})
    training = document.setdefault('training', {})
    dataset = document.get('dataset')
    if not all(isinstance(section, dict) for section in (output, policy, training, dataset)):
        raise ValueError('dataset, policy, training, output must be mappings')
    output.setdefault('directory', '/workspace/outputs/touch/step7_force_act')
    output.setdefault('job_name', 'ur5e_batting_force_act')
    output.setdefault('push_to_hub', False)
    if 'n_action_steps' in policy:
        if 'execution_horizon' in policy and policy['execution_horizon'] != policy['n_action_steps']:
            raise ValueError('Conflicting execution_horizon and n_action_steps')
        policy['execution_horizon'] = policy.pop('n_action_steps')
    training['seed'] = seed
    if 'precision' not in training:
        use_amp = training.get('use_amp', True)
        if not isinstance(use_amp, bool):
            raise ValueError('training.use_amp must be boolean')
        training['precision'] = 'fp16' if use_amp else 'fp32'
    training.pop('use_amp', None)
    training.setdefault('wandb', False)
    training.setdefault('best_checkpoint', {
        'enabled': True, 'metric': 'train_loss', 'selection_mode': 'min'})
    # A temporary YAML must not be replaced by ACT's sibling dataset.yaml.
    dataset['force_specific'] = True
    temporary = tempfile.TemporaryDirectory(prefix='touch_force_act_')
    path = Path(temporary.name) / 'train_act.yaml'
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding='utf-8')
    return path, temporary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner train')
    parser.add_argument('--config', required=True)
    parser.add_argument('--act-config', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--select-best-only', action='store_true',
                        help='Recover best checkpoint from a completed run; do not retrain')
    args = parser.parse_args(argv)
    if args.select_best_only and (args.overwrite or args.dry_run or args.max_steps is not None):
        parser.error('--select-best-only cannot be combined with --overwrite, --dry-run or --max-steps')
    validate_step7_config(load_yaml(args.config))
    force_config = load_yaml(args.act_config)
    verify_force_dataset(force_config)
    path, temporary = materialize_act_config(force_config, args.seed, args.max_steps)
    os.environ.update(TOUCH_PKG_PHASE='4', TOUCH_PKG_STEP='7',
                      TOUCH_PKG_STATE_LAYOUT='q_robot,fx,fy,fz,tx,ty,tz',
                      TOUCH_PKG_NORMALIZATION_OWNER='lerobot_act')
    from act_pkg.train_act import main as act_main
    delegated = ['--config', str(path), '--seed', str(args.seed)]
    if args.dry_run:
        delegated.append('--dry-run')
    if args.overwrite:
        delegated.append('--overwrite')
    if args.select_best_only:
        delegated.append('--select-best-only')
    try:
        act_main(delegated)
    finally:
        temporary.cleanup()


if __name__ == '__main__':
    main()

```

## `touch_pkg/touch_pkg/train_force_dreaming.py`
```python
"""Force-dreaming ACT trainer with complete, training-best checkpoints.

Unlike Force ACT, this is a custom PyTorch loop: 
it does not invoke LeRobot's trainer and must create its own output directory. 
Best selection uses rolling ACT loss at saved checkpoints.
"""
from __future__ import annotations
import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Literal
import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader
from .best_dreaming import BestDreamingCheckpoint
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingACT
from .split_resolver import resolve, verify_lerobot_order

_ALLOWED_LAMBDAS = (0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007,
                    0.008, 0.009, 0.01, 0.05, 0.1)
Precision = Literal['fp32', 'bf16', 'fp16']


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError('Configuration must be a mapping')
    return document


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f'{key} must be a mapping')
    return value


def positive_int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool):
        raise ValueError(f'{section}.{key} must be positive')
    try:
        result = int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{section}.{key} must be positive') from exc
    if result < 1:
        raise ValueError(f'{section}.{key} must be positive')
    return result


def positive_float(mapping: dict[str, Any], key: str, section: str) -> float:
    value = float(mapping.get(key, 0.0))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{section}.{key} must be finite and positive')
    return value


def parse_episode_names(ranges: Any) -> list[str]:
    """Retained for backwards compatibility with non-augmented experiments."""
    if not isinstance(ranges, list) or not ranges:
        raise ValueError('dataset.episode_ranges must be a nonempty list')
    names, used = [], set()
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f'Invalid episode range: {value}')
        first, last = map(int, value)
        if first < 0 or last < first:
            raise ValueError(f'Invalid episode range: {value}')
        for index in range(first, last + 1):
            if index in used:
                raise ValueError(f'Duplicate episode {index}')
            used.add(index)
            names.append(f'episode_{index:06d}')
    return names


def stats_vector(stats: dict[str, Any], feature: str, field: str) -> Tensor:
    try:
        value = stats[feature][field]
    except (KeyError, TypeError) as exc:
        raise KeyError(f'Missing statistics: {feature}.{field}') from exc
    tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    if not torch.isfinite(tensor).all():
        raise ValueError(f'Nonfinite statistics: {feature}.{field}')
    return tensor


def load_stats(root: Path) -> dict[str, Any]:
    path = root/'meta'/'stats.json'
    if not path.is_file():
        raise FileNotFoundError(path)
    stats = json.loads(path.read_text(encoding='utf-8'))
    if stats_vector(stats, 'observation.state', 'mean').numel() != 12:
        raise ValueError('Force dreaming requires 12D observation.state')
    if stats_vector(stats, 'action', 'mean').numel() != 6:
        raise ValueError('Force dreaming requires 6D action')
    return stats


def move_and_normalize_batch(batch: dict[str, Any], stats: dict[str, Any],
                             device: torch.device) -> tuple[dict[str, Any], Tensor, Tensor]:
    result = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
              for key, value in batch.items()}
    missing = {'observation.state', 'action', 'action_is_pad', 'future_ft',
               'future_ft_is_pad'} - result.keys()
    if missing:
        raise KeyError(f'Missing batch keys: {sorted(missing)}')
    sm = stats_vector(stats, 'observation.state', 'mean').to(device)
    ss = stats_vector(stats, 'observation.state', 'std').clamp_min(1e-6).to(device)
    am = stats_vector(stats, 'action', 'mean').to(device)
    ast = stats_vector(stats, 'action', 'std').clamp_min(1e-6).to(device)
    result['observation.state'] = (result['observation.state'].float()-sm)/ss
    result['action'] = (result['action'].float()-am)/ast
    future_ft = (result.pop('future_ft').float()-sm[-6:])/ss[-6:]
    future_pad = result.pop('future_ft_is_pad').bool()
    for name, tensor in (('state', result['observation.state']),
                         ('action', result['action']), ('future_ft', future_ft)):
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f'Nonfinite normalized {name}')
    return result, future_ft, future_pad


def seed_everything(seed: int) -> None:
    if seed < 0:
        raise ValueError('seed must be nonnegative')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_lambda(config_value: Any, override: float | None) -> float:
    value = float(config_value if override is None else override)
    if value not in _ALLOWED_LAMBDAS:
        raise ValueError(f'lambda_force must be one of {_ALLOWED_LAMBDAS}')
    return value


def resolve_precision(training: dict[str, Any], override: str | None,
                      device: torch.device) -> Precision:
    requested = str(override or training.get('precision', 'bf16')).lower()
    if requested not in ('fp32', 'bf16', 'fp16'):
        raise ValueError('precision must be fp32, bf16 or fp16')
    if device.type != 'cuda':
        return 'fp32'
    if requested == 'bf16' and not torch.cuda.is_bf16_supported():
        print('[touch_pkg] BF16 unsupported; falling back to FP32', flush=True)
        return 'fp32'
    return requested  # type: ignore[return-value]


def autocast_settings(precision: Precision, device: torch.device) -> tuple[bool, torch.dtype]:
    if device.type != 'cuda' or precision == 'fp32':
        return False, torch.float32
    return True, torch.bfloat16 if precision == 'bf16' else torch.float16


def nonfinite_gradient_names(model: nn.Module) -> list[str]:
    return [name for name, param in model.named_parameters()
            if param.grad is not None and not torch.isfinite(param.grad).all()]


def resolve_output(output_root: Any, lambda_force: float, seed: int) -> Path:
    root = Path(output_root).expanduser().resolve()
    output = root/f'lambda_{lambda_force:g}'/f'seed_{seed}'
    if seed < 0 or root not in output.parents or output.name != f'seed_{seed}':
        raise ValueError(f'Unsafe output path: {output}')
    return output


def prepare_output(output: Path, overwrite: bool, dry_run: bool) -> None:
    if output.is_symlink():
        raise ValueError(f'Refusing symlinked output: {output}')
    if not output.exists():
        if not dry_run:
            output.mkdir(parents=True, exist_ok=False)
        return
    if dry_run:
        print(f'[touch_pkg] Dry run: preserving {output}')
        return
    if not overwrite:
        raise FileExistsError(f'{output} exists; use --overwrite')
    shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)


def save_checkpoint(output: Path, model: ForceDreamingACT,
                    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                    step: int, metadata: dict[str, Any]) -> None:
    """Persist complete ACT + auxiliary force head before updating last."""
    checkpoint = output/'checkpoints'/f'{step:06d}'
    checkpoint.mkdir(parents=True, exist_ok=False)
    model.act_policy.save_pretrained(checkpoint/'pretrained_model')
    torch.save(model.force_head.state_dict(), checkpoint/'force_dream_head.pt')
    torch.save(optimizer.state_dict(), checkpoint/'optimizer.pt')
    torch.save(scaler.state_dict(), checkpoint/'grad_scaler.pt')
    (checkpoint/'force_dreaming.json').write_text(
        json.dumps({'step': step, **metadata}, indent=2)+'\n', encoding='utf-8')
    latest = output/'checkpoints'/'last'
    if latest.is_symlink() or latest.is_file():
        latest.unlink()
    elif latest.exists():
        raise FileExistsError(f'Refusing to replace directory {latest}')
    latest.symlink_to(checkpoint.name, target_is_directory=True)


def resolve_training_episodes(config: dict[str, Any], converted_root: Path) -> list[str]:
    """Validate augmented lineage, prepared NPZs, and LeRobot episode order."""
    names = resolve(config, split='train', require_prepared=True)
    return verify_lerobot_order(names, converted_root)


def train(config_path: str, seed: int, max_steps: int | None,
          lambda_force_override: float | None, precision_override: str | None,
          overwrite: bool, dry_run: bool) -> None:
    config = load_yaml(config_path)
    dataset_cfg = require_mapping(config, 'dataset')
    model_cfg = require_mapping(config, 'model')
    training_cfg = require_mapping(config, 'training')
    steps = int(max_steps) if max_steps is not None else positive_int(training_cfg, 'steps', 'training')
    if steps < 1:
        raise ValueError('steps must be positive')
    lambda_force = resolve_lambda(model_cfg.get('lambda_force'), lambda_force_override)
    horizon = positive_int(model_cfg, 'horizon', 'model')
    if int(model_cfg.get('force_dim', 6)) != 6:
        raise ValueError('model.force_dim must be 6')
    if bool(model_cfg.get('tactile_enabled', False)) or float(model_cfg.get('lambda_tactile', 0)) != 0:
        raise ValueError('Force-only training requires tactile_enabled=false and lambda_tactile=0')
    root = Path(dataset_cfg['root']).expanduser().resolve()
    prepared_root = Path(dataset_cfg['prepared_root']).expanduser().resolve()
    initial_policy = Path(model_cfg['initial_policy']).expanduser().resolve()
    for required in (root/'meta'/'info.json', root/'meta'/'stats.json', initial_policy):
        if not required.exists():
            raise FileNotFoundError(required)
    # Resolve augmented episodes before potentially deleting output directories.
    episode_names = resolve_training_episodes(config, root)
    device = torch.device(str(training_cfg.get('device', 'cuda')))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    precision = resolve_precision(training_cfg, precision_override, device)
    amp_enabled, amp_dtype = autocast_settings(precision, device)
    output = resolve_output(training_cfg['output_root'], lambda_force, seed)
    best_cfg = training_cfg.get('best_checkpoint', {})
    if not isinstance(best_cfg, dict):
        raise ValueError('training.best_checkpoint must be a mapping')
    best_enabled = best_cfg.get('enabled', True)
    if not isinstance(best_enabled, bool):
        raise ValueError('best_checkpoint.enabled must be boolean')
    if best_enabled and (best_cfg.get('metric', 'train_loss') != 'train_loss'
                         or best_cfg.get('selection_mode', 'min') != 'min'):
        raise ValueError('Only train_loss/min checkpoint selection is supported')
    best_window = positive_int({'best_window_steps': training_cfg.get('best_window_steps', 100)},
                               'best_window_steps', 'training')
    resolved = {'config': str(Path(config_path).expanduser().resolve()),
                'dataset_root': str(root), 'prepared_root': str(prepared_root),
                'initial_policy': str(initial_policy), 'lambda_force': lambda_force,
                'horizon': horizon, 'steps': steps, 'seed': seed,
                'output': str(output), 'device': str(device), 'precision': precision,
                'episode_names': episode_names, 'episode_count': len(episode_names),
                'best_checkpoint': {'enabled': best_enabled, 'metric': 'rolling_train_act_loss',
                                    'window_steps': best_window}}
    print(json.dumps(resolved, indent=2), flush=True)
    prepare_output(output, overwrite, dry_run)
    if dry_run:
        return
    seed_everything(seed)
    dataset = ForceDreamingDataset(str(dataset_cfg['repo_id']), root, prepared_root,
                                   horizon, float(dataset_cfg['fps']), episode_names)
    batch_size = positive_int(training_cfg, 'batch_size', 'training')
    workers = int(training_cfg.get('num_workers', 4))
    if workers < 0 or len(dataset) < batch_size:
        raise ValueError('Invalid workers or batch size exceeds dataset length')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == 'cuda', drop_last=True,
                        persistent_workers=workers > 0)
    stats = load_stats(root)
    from lerobot.policies.act.modeling_act import ACTPolicy
    policy = ACTPolicy.from_pretrained(initial_policy)
    model = ForceDreamingACT(policy, force_dim=6).to(device)
    model.train()
    if not model.act_policy.training or not model.act_policy.model.training:
        raise RuntimeError('ACT policy did not enter training mode')
    optimizer = torch.optim.AdamW(model.parameters(),
        lr=positive_float(training_cfg, 'learning_rate', 'training'),
        weight_decay=float(training_cfg.get('weight_decay', 1e-4)))
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16' and device.type == 'cuda')
    max_grad_norm = positive_float(training_cfg, 'max_grad_norm', 'training')
    log_every = positive_int(training_cfg, 'log_every_steps', 'training')
    checkpoint_every = positive_int(training_cfg, 'checkpoint_every_steps', 'training')
    best_tracker = BestDreamingCheckpoint(output, window=best_window) if best_enabled else None
    wandb_run = None
    if bool(training_cfg.get('wandb', False)):
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError('training.wandb=true requires wandb') from exc
        wandb_run = wandb.init(project=str(training_cfg.get('wandb_project', 'ur5e-force-dreaming-act')),
            name=f'lambda_{lambda_force:g}_seed_{seed}', dir=str(output),
            config={**resolved, 'wandb': True})
    iterator = iter(loader)
    try:
        for step in range(1, steps+1):
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw_batch = next(iterator)
            batch, future_ft, future_pad = move_and_normalize_batch(raw_batch, stats, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                losses, _ = model(batch, future_ft, future_pad, lambda_force)
            if not all(bool(torch.isfinite(value).all()) for value in
                       (losses.total, losses.act, losses.force, losses.weighted_force, losses.R_F)):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            scaler.scale(losses.total).backward()
            scaler.unscale_(optimizer)
            bad = nonfinite_gradient_names(model)
            if bad:
                raise FloatingPointError(f'Nonfinite gradients at step {step}: {bad[:20]}')
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError(f'Nonfinite gradient norm at step {step}')
            scaler.step(optimizer)
            scaler.update()
            # The force objective contributes gradients, but the primary ACT
            # objective alone determines the training-best saved checkpoint.
            if best_tracker is not None:
                best_tracker.observe(float(losses.act.detach().item()))
            if step == 1 or step % log_every == 0:
                print(f'step={step} total={losses.total.item():.6f} '
                      f'act={losses.act.item():.6f} force={losses.force.item():.6f} '
                      f'weighted_force={losses.weighted_force.item():.6f} '
                      f'R_F={losses.R_F.item():.6f} lambda_force={lambda_force:g} '
                      f'precision={precision} grad_norm={float(grad_norm):.6f} '
                      f'valid_force_elements={losses.valid_force_elements}', flush=True)
            if wandb_run is not None and (step == 1 or step % log_every == 0 or step == steps):
                wandb_run.log({'loss/total': float(losses.total.detach().item()),
                    'loss/act': float(losses.act.detach().item()),
                    'loss/force': float(losses.force.detach().item()),
                    'loss/weighted_force': float(losses.weighted_force.detach().item()),
                    'loss/R_F': float(losses.R_F.detach().item()),
                    'train/grad_norm': float(grad_norm),
                    'train/lambda_force': lambda_force,
                    'train/valid_force_elements': losses.valid_force_elements}, step=step)
            if step % checkpoint_every == 0 or step == steps:
                save_checkpoint(output, model, optimizer, scaler, step, resolved)
                if best_tracker is not None and best_tracker.consider(step):
                    if wandb_run is not None:
                        wandb_run.summary['best_step'] = best_tracker.step
                        wandb_run.summary['best_train_act_loss'] = best_tracker.best
    finally:
        model.close()
        if wandb_run is not None:
            wandb_run.finish()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='touch_runner dream-train')
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--lambda-force', type=float, choices=_ALLOWED_LAMBDAS)
    parser.add_argument('--precision', choices=('fp32', 'bf16', 'fp16'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    train(args.config, args.seed, args.max_steps, args.lambda_force,
          args.precision, args.overwrite, args.dry_run)


if __name__ == '__main__':
    main()

```

## Reference

### `touch_pkg/touch_pkg/force.py`
```python
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForceTorqueSpec:
    calibration_samples: int = 10
    low_pass_alpha: float = 0.2
    clip_force_newton: float = 200.0
    clip_torque_newton_meter: float = 20.0


def process_ft(raw, spec):
    x = np.asarray(raw, np.float32)
    if (
        x.ndim != 2
        or x.shape[1] != 6
        or len(x) < spec.calibration_samples
        or not np.isfinite(x).all()
    ):
        raise ValueError("ft must be finite [T,6]")
    bias = x[: spec.calibration_samples].mean(0).astype(np.float32)
    x = x - bias
    x[:, :3] = np.clip(
        x[:, :3], -spec.clip_force_newton, spec.clip_force_newton
    )
    x[:, 3:] = np.clip(
        x[:, 3:], -spec.clip_torque_newton_meter, spec.clip_torque_newton_meter
    )
    if spec.low_pass_alpha < 1:
        y = x.copy()
        for i in range(1, len(x)):
            y[i] = (
                spec.low_pass_alpha * x[i]
                + (1 - spec.low_pass_alpha) * y[i - 1]
            )
        x = y
    return x.astype(np.float32), bias


def concatenate_state(q, ft):
    q = np.asarray(q, np.float32)
    ft = np.asarray(ft, np.float32)
    if q.ndim != 2 or ft.shape != (len(q), 6):
        raise ValueError("invalid state dimensions")
    return np.concatenate((q, ft), -1).astype(np.float32)

```

### `touch_pkg/touch_pkg/step7_config.py`
```python
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from .force import ForceTorqueSpec


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one YAML configuration as a mapping.

    The returned dictionary is intentionally not mutated by validation.
    """

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {resolved}")

    with resolved.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)

    if value is None:
        raise ValueError(f"Configuration file is empty: {resolved}")
    if not isinstance(value, dict):
        raise ValueError(
            f"Configuration must contain a top-level mapping: {resolved}; "
            f"got {type(value).__name__}"
        )
    return value


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a YAML mapping")
    return value


def _positive_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric; got {value!r}") from error
    if parsed <= 0.0:
        raise ValueError(f"{name} must be positive; got {parsed}")
    return parsed


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer; got boolean {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an integer; got {value!r}") from error
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1; got {parsed}")
    return parsed


def build_force_torque_spec(value: Any) -> ForceTorqueSpec:
    """Construct ForceTorqueSpec without requiring a from_mapping method.

    This keeps configuration parsing in config.py and the numerical processing
    implementation in force.py. It is compatible with the fully reimplemented
    dataclass whose public fields are calibration_samples, low_pass_alpha,
    clip_force_newton, and clip_torque_newton_meter.
    """

    force_config = _mapping(value, "force_torque")

    dimension = _positive_int(force_config.get("dimension", 6), "force_torque.dimension")
    if dimension != 6:
        raise ValueError(
            "force_torque.dimension must be 6 for [fx, fy, fz, tx, ty, tz]; "
            f"got {dimension}"
        )

    frame = str(force_config.get("frame", "tool")).strip()
    if not frame:
        raise ValueError("force_torque.frame must be a non-empty string")

    calibration_samples = _positive_int(
        force_config.get("calibration_samples", 10),
        "force_torque.calibration_samples",
    )
    low_pass_alpha = _positive_float(
        force_config.get("low_pass_alpha", 1.0),
        "force_torque.low_pass_alpha",
    )
    if low_pass_alpha > 1.0:
        raise ValueError(
            "force_torque.low_pass_alpha must lie in (0, 1]; "
            f"got {low_pass_alpha}"
        )

    clip_force = _positive_float(
        force_config.get("clip_force_newton", 200.0),
        "force_torque.clip_force_newton",
    )
    clip_torque = _positive_float(
        force_config.get("clip_torque_newton_meter", 20.0),
        "force_torque.clip_torque_newton_meter",
    )

    # The current ForceTorqueSpec intentionally contains only parameters used by
    # preprocessing. dimension and frame remain validated configuration metadata.
    return ForceTorqueSpec(
        calibration_samples=calibration_samples,
        low_pass_alpha=low_pass_alpha,
        clip_force_newton=clip_force,
        clip_torque_newton_meter=clip_torque,
    )


def validate_step7_config(value: dict[str, Any]) -> ForceTorqueSpec:
    """Validate the complete force-conditioned ACT Step 7 contract."""

    phase = value.get("phase")
    step = value.get("step")
    if phase != 4 or step != 7:
        raise ValueError(
            f"Configuration must declare phase: 4 and step: 7; got phase={phase!r}, step={step!r}"
        )

    policy = _mapping(value.get("policy"), "policy")
    if policy.get("type") != "act":
        raise ValueError(
            f"Step 7 supports policy.type: act; got {policy.get('type')!r}"
        )

    dataset = _mapping(value.get("dataset"), "dataset")
    state_features = dataset.get("state_features")
    expected_features = ["observation.q_robot", "observation.ft"]
    if state_features != expected_features:
        raise ValueError(
            "dataset.state_features must be exactly "
            f"{expected_features} in that order; got {state_features!r}"
        )

    output_feature = dataset.get("output_state_feature", "observation.state")
    if output_feature != "observation.state":
        raise ValueError(
            "dataset.output_state_feature must be 'observation.state'; "
            f"got {output_feature!r}"
        )

    prestandardize = dataset.get("prestandardize_force_torque", False)
    if prestandardize is not False:
        raise ValueError(
            "dataset.prestandardize_force_torque must be false because LeRobot ACT "
            "applies MEAN_STD normalization to observation.state"
        )

    normalization_owner = dataset.get("normalization_owner", "lerobot_act")
    if normalization_owner != "lerobot_act":
        raise ValueError(
            "dataset.normalization_owner must be 'lerobot_act'; "
            f"got {normalization_owner!r}"
        )

    return build_force_torque_spec(value.get("force_torque"))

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

### `act_pkg/act_pkg/observation_buffer.py`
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

### `act_pkg/act_pkg/policy_adapter.py` 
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
### `act_pkg/act_pkg/inference_node.py`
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

### `act_pkg/config/deploy_act.yaml`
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