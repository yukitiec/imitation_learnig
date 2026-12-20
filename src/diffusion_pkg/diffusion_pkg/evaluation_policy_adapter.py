from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

MODEL_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)

def resolve_pretrained_model(path: str | Path) -> Path:
    """Resolve a local LeRobot policy directory without Hub fallback."""
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if directory.is_dir() and any(
            (directory / filename).is_file() for filename in MODEL_FILENAMES
        ):
            return directory
    raise FileNotFoundError(
        f"No local LeRobot pretrained policy found under {candidate}. "
        f"Expected one of {MODEL_FILENAMES}, optionally in pretrained_model/."
    )


class OfflineDiffusionPolicyAdapter:
    """ROS-free Diffusion Policy ensemble adapter for offline evaluation.

    This class deliberately has no dependency on act_pkg, touch_pkg, rclpy,
    cv_bridge, sensor_msgs, or cam_pkg. Runtime deployment remains in
    diffusion_pkg.policy_adapter; offline evaluation remains usable in the
    ROS-free imitation-training image.
    """

    def __init__(
        self,
        checkpoints: Iterable[str | Path],
        device: str = "cuda",
    ) -> None:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        checkpoint_list = list(checkpoints)
        if not checkpoint_list:
            raise ValueError("At least one diffusion checkpoint is required")

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA evaluation was requested, but torch.cuda.is_available() is false"
            )

        self.items: list[tuple[Any, Any, Any, Path]] = []
        for raw_path in checkpoint_list:
            checkpoint = resolve_pretrained_model(raw_path)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config,
                checkpoint,
            )
            self.items.append((policy, preprocessor, postprocessor, checkpoint))

        state_dimensions = {
            self._feature_dimension(policy, "observation.state", "input_features")
            for policy, _, _, _ in self.items
        }
        action_dimensions = {
            self._feature_dimension(policy, "action", "output_features")
            for policy, _, _, _ in self.items
        }
        horizons = {int(policy.config.horizon) for policy, _, _, _ in self.items}
        observation_steps = {
            int(policy.config.n_obs_steps) for policy, _, _, _ in self.items
        }
        action_steps = {
            int(policy.config.n_action_steps) for policy, _, _, _ in self.items
        }
        inference_steps = {
            int(policy.config.num_inference_steps)
            for policy, _, _, _ in self.items
        }

        if len(state_dimensions) != 1:
            raise ValueError(
                "Ensemble checkpoints disagree on observation.state dimensions: "
                f"{sorted(state_dimensions)}"
            )
        if action_dimensions != {6}:
            raise ValueError(
                "UR5e evaluation requires six-dimensional actions; "
                f"checkpoints use {sorted(action_dimensions)}"
            )
        for name, values in {
            "horizon": horizons,
            "n_obs_steps": observation_steps,
            "n_action_steps": action_steps,
            "num_inference_steps": inference_steps,
        }.items():
            if len(values) != 1:
                raise ValueError(
                    f"Ensemble checkpoints disagree on {name}: {sorted(values)}"
                )

    @staticmethod
    def _feature_dimension(
        policy: Any,
        feature_name: str,
        collection_name: str,
    ) -> int:
        collection = getattr(policy.config, collection_name)
        feature = collection.get(feature_name)
        if feature is None:
            raise ValueError(f"Checkpoint lacks required feature '{feature_name}'")
        shape = tuple(int(value) for value in feature.shape)
        if len(shape) != 1 or shape[0] < 1:
            raise ValueError(
                f"Feature '{feature_name}' must be one-dimensional; got {shape}"
            )
        return shape[0]

    @property
    def expected_state_dim(self) -> int:
        return self._feature_dimension(
            self.items[0][0],
            "observation.state",
            "input_features",
        )

    @property
    def ensemble_size(self) -> int:
        return len(self.items)

    @property
    def num_inference_steps(self) -> int:
        return int(self.items[0][0].config.num_inference_steps)

    def reset(self) -> None:
        for policy, _, _, _ in self.items:
            policy.reset()

    @staticmethod
    def _observation_only(batch: dict[str, Any]) -> dict[str, Any]:
        observations = {
            key: value
            for key, value in batch.items()
            if key.startswith("observation.")
        }
        if not observations:
            raise ValueError("Evaluation batch contains no observation features")
        return observations

    @torch.inference_mode()
    def predict_batch(
        self,
        batch: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        observations = self._observation_only(batch)
        state = observations.get("observation.state")
        if not torch.is_tensor(state) or state.ndim != 2:
            raise ValueError(
                "observation.state must be a batched tensor with shape [B,D]"
            )
        if int(state.shape[1]) != self.expected_state_dim:
            raise ValueError(
                f"Dataset state dimension {state.shape[1]} does not match "
                f"checkpoint dimension {self.expected_state_dim}"
            )

        predictions: list[np.ndarray] = []
        for policy, preprocessor, postprocessor, _ in self.items:
            local = {
                key: value.clone() if torch.is_tensor(value) else value
                for key, value in observations.items()
            }
			#normalize
            processed = preprocessor(local)
            processed = {
                key: (
                    value.to(self.device, non_blocking=True)
                    if torch.is_tensor(value)
                    else value
                )
                for key, value in processed.items()
            }

            # Offline evaluation predicts the immediate action independently for
            # each batch. Resetting prevents online queues from leaking across
            # unrelated validation batches.
            policy.reset()
			#denormalize action
            action = postprocessor(policy.select_action(processed))
            array = (
                torch.as_tensor(action)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64, copy=False)
            )
            if array.ndim == 1:
                array = array[None, :]
            if array.ndim != 2 or array.shape[1] != 6:
                raise RuntimeError(
                    f"Invalid diffusion action batch shape: {array.shape}"
                )
            if not np.isfinite(array).all():
                raise RuntimeError("Diffusion prediction contains non-finite values")
            predictions.append(array)

        stacked = np.stack(predictions, axis=0)
        mean = stacked.mean(axis=0)
        uncertainty = (
            stacked.std(axis=0, ddof=1)
            if len(predictions) > 1
            else np.zeros_like(mean)
        )
        return mean, uncertainty
