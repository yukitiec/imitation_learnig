from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from act_pkg.observation_buffer import ObservationSnapshot

MODEL_FILENAMES = ("model.safetensors", "pytorch_model.bin", "model.pt", "model.pth")
POLICY_MODES = ("baseline", "force_conditioned", "force_dreaming")


def resolve_pretrained_model(path: str | Path) -> Path:
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if directory.is_dir() and any((directory / name).is_file() for name in MODEL_FILENAMES):
            return directory
    raise FileNotFoundError(
        f"No local LeRobot pretrained policy under {candidate}; expected {MODEL_FILENAMES}"
    )


class DiffusionPolicyAdapter:
    """Stateful online ensemble adapter for LeRobot Diffusion Policy.

    Each policy owns an observation queue and an action queue. Do not reset per
    timer tick. Reset only when the robot episode, safety stop, or F/T
    calibration is reset. LeRobot then caches n_obs_steps observations and
    executes n_action_steps before sampling another trajectory.
    """

    def __init__(
        self,
        checkpoints: Iterable[str | Path],
        *,
        policy_mode: str,
        device: str = "cuda",
    ) -> None:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors

        if policy_mode not in POLICY_MODES:
            raise ValueError(f"policy_mode must be one of {POLICY_MODES}")
        self.policy_mode = policy_mode
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.items: list[tuple[Any, Any, Any, Path]] = []
        for path in checkpoints:
            checkpoint = resolve_pretrained_model(path)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            preprocessor, postprocessor = make_pre_post_processors(policy.config, checkpoint)
            self.items.append((policy, preprocessor, postprocessor, checkpoint))
        if not self.items:
            raise ValueError("At least one checkpoint is required")

        dimensions = {self._state_dim(item[0]) for item in self.items}
        actions = {self._action_dim(item[0]) for item in self.items}
        inference_steps = {int(item[0].config.num_inference_steps) for item in self.items}
        if len(dimensions) != 1 or len(actions) != 1 or len(inference_steps) != 1:
            raise ValueError(
                "Ensemble checkpoints disagree on state/action/inference-step configuration"
            )
        expected = 6 if policy_mode == "baseline" else 12
        if dimensions != {expected}:
            raise ValueError(
                f"policy_mode={policy_mode} requires state [{expected}], checkpoints use {dimensions}"
            )
        if actions != {6}:
            raise ValueError(f"UR5e deployment requires six actions, got {actions}")
        self.reset()

    @staticmethod
    def _state_dim(policy: Any) -> int:
        feature = policy.config.input_features.get("observation.state")
        if feature is None:
            raise ValueError("Checkpoint lacks observation.state input")
        return int(feature.shape[0])

    @staticmethod
    def _action_dim(policy: Any) -> int:
        feature = policy.config.output_features.get("action")
        if feature is None:
            raise ValueError("Checkpoint lacks action output")
        return int(feature.shape[0])

    @property
    def expected_state_dim(self) -> int:
        return self._state_dim(self.items[0][0])

    @property
    def num_inference_steps(self) -> int:
        return int(self.items[0][0].config.num_inference_steps)

    @property
    def n_action_steps(self) -> int:
        return int(self.items[0][0].config.n_action_steps)

    @property
    def n_obs_steps(self) -> int:
        return int(self.items[0][0].config.n_obs_steps)

    def reset(self) -> None:
        for policy, _, _, _ in self.items:
            policy.reset()

    def _raw_batch(self, observation: ObservationSnapshot) -> dict[str, torch.Tensor]:
        if observation.state.shape != (self.expected_state_dim,):
            raise RuntimeError(
                f"Observation state {observation.state.shape} does not match checkpoint "
                f"({self.expected_state_dim},)"
            )
        return {
            "observation.state": torch.from_numpy(observation.state).float().unsqueeze(0),
            "observation.images.left": torch.from_numpy(observation.left_rgb)
            .permute(2, 0, 1)
            .contiguous()
            .float()
            .div(255.0)
            .unsqueeze(0),
            "observation.images.right": torch.from_numpy(observation.right_rgb)
            .permute(2, 0, 1)
            .contiguous()
            .float()
            .div(255.0)
            .unsqueeze(0),
        }

    @torch.inference_mode()
    def predict(self, observation: ObservationSnapshot) -> tuple[np.ndarray, np.ndarray]:
        raw = self._raw_batch(observation)
        predictions = []
        for policy, preprocessor, postprocessor, _ in self.items:
            local = {key: value.clone() for key, value in raw.items()}
            processed = preprocessor(local)
            processed = {
                key: value.to(self.device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in processed.items()
            }
            # Keep DiffusionPolicy's observation/action queues alive across
            # calls. select_action samples a new chunk only when its action
            # queue is empty, then emits one of n_action_steps actions.
            action = policy.select_action(processed)
            action = postprocessor(action)
            vector = torch.as_tensor(action).reshape(-1).detach().cpu().numpy().astype(np.float64)
            if vector.shape != (6,) or not np.isfinite(vector).all():
                raise RuntimeError(f"Invalid diffusion action: {vector.shape}")
            predictions.append(vector)

        stacked = np.stack(predictions, axis=0)
        mean = stacked.mean(axis=0)
        uncertainty = (
            stacked.std(axis=0, ddof=1)
            if len(predictions) > 1
            else np.zeros(6, dtype=np.float64)
        )
        return mean, uncertainty
