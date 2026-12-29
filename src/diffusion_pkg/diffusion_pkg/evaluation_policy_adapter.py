"""ROS-free Diffusion Policy adapter for deterministic multi-seed offline evaluation.

Design guarantees:
  1. Checkpoint-driven contract:
     ``n_obs_steps``, ``horizon``, ``n_action_steps``, ``num_inference_steps``,
     ``observation.state`` dimensionality, and visual feature keys are loaded
     directly from each checkpoint's ``config.json`` (no need to duplicate
     ``policy.n_obs_steps`` in ``evaluate_*.yaml``).
  2. Strict single-application preprocessing/postprocessing:
     Raw validation frames are normalized once via LeRobot's checkpoint
     ``preprocessor`` and action predictions are unnormalized once via its
     ``postprocessor`` back into physical joint velocities [rad/s].
  3. True temporal observation windows:
     Preserves rolling histories ``O_t = {o_{t-N_o+1}, ..., o_t}`` across frames
     when ``n_obs_steps > 1`` (left-padding only at episode start ``t < N_o - 1``).
  4. Deterministic multi-seed DDIM sampling:
     Uses ``torch.random.fork_rng`` with hash-derived seeds keyed on
     ``(episode_id, frame_idx, noise_seed, checkpoint_idx)`` so comparisons across
     Baseline, Force-Conditioned, and Force-Dreaming checkpoints are reproducible.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

MODEL_FILENAMES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)


def resolve_pretrained_model(path: str | Path) -> Path:
    """Resolve a local LeRobot pretrained policy directory without Hub fallback."""
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if directory.is_dir() and any(
            (directory / filename).is_file() for filename in MODEL_FILENAMES
        ):
            return directory
    raise FileNotFoundError(
        f"No local LeRobot pretrained policy found under {candidate}. "
        f"Expected one of {MODEL_FILENAMES}, optionally inside pretrained_model/."
    )


def derive_deterministic_seed(*parts: object) -> int:
    """Derive a stable 31-bit non-negative integer seed from evaluation identifiers."""
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


class OfflineDiffusionPolicyAdapter:
    """ROS-free Diffusion Policy adapter for reproducible multi-seed offline replay."""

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
                "CUDA evaluation requested, but torch.cuda.is_available() is False"
            )
        self._fork_devices = [self.device] if self.device.type == "cuda" else []

        # Load each checkpoint along with its paired LeRobot pre/post-processors.
        self.items: list[tuple[Any, Any, Any, Path]] = []
        for raw_path in checkpoint_list:
            checkpoint = resolve_pretrained_model(raw_path)
            policy = DiffusionPolicy.from_pretrained(checkpoint).to(self.device).eval()
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config,
                checkpoint,
            )
            self.items.append((policy, preprocessor, postprocessor, checkpoint))

        self._validate_ensemble_contract()
        print(
            f"[diffusion] Loaded {self.ensemble_size} checkpoint(s) | "
            f"state_dim={self.expected_state_dim} | "
            f"images={len(self.image_feature_keys)} {list(self.image_feature_keys)} | "
            f"n_obs_steps={self.n_obs_steps} | horizon={self.horizon} | "
            f"n_action_steps={self.n_action_steps} | "
            f"ddim_steps={self.num_inference_steps}",
            flush=True,
        )

    def _validate_ensemble_contract(self) -> None:
        """Verify all ensemble checkpoints agree on I/O shapes and horizon settings."""
        state_dims = {
            self._feature_dimension(policy, "observation.state", "input_features")
            for policy, _, _, _ in self.items
        }
        action_dims = {
            self._feature_dimension(policy, "action", "output_features")
            for policy, _, _, _ in self.items
        }
        image_feature_sets = {
            tuple(sorted(policy.config.image_features))
            for policy, _, _, _ in self.items
        }
        horizons = {int(policy.config.horizon) for policy, _, _, _ in self.items}
        obs_steps = {int(policy.config.n_obs_steps) for policy, _, _, _ in self.items}
        action_steps = {
            int(policy.config.n_action_steps) for policy, _, _, _ in self.items
        }
        inference_steps = {
            int(policy.config.num_inference_steps) for policy, _, _, _ in self.items
        }

        if len(state_dims) != 1:
            raise ValueError(
                f"Ensemble checkpoints disagree on state dim: {sorted(state_dims)}"
            )
        if action_dims != {6}:
            raise ValueError(
                f"UR5e evaluation requires 6D actions; checkpoints use {sorted(action_dims)}"
            )
        if len(image_feature_sets) != 1:
            raise ValueError(
                f"Ensemble checkpoints disagree on image features: {sorted(image_feature_sets)}"
            )
        for field_name, values in (
            ("horizon", horizons),
            ("n_obs_steps", obs_steps),
            ("n_action_steps", action_steps),
            ("num_inference_steps", inference_steps),
        ):
            if len(values) != 1:
                raise ValueError(
                    f"Ensemble checkpoints disagree on {field_name}: {sorted(values)}"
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
                f"Feature '{feature_name}' must be 1D, got shape {shape}"
            )
        return shape[0]

    @property
    def expected_state_dim(self) -> int:
        return self._feature_dimension(
            self.items[0][0], "observation.state", "input_features"
        )

    @property
    def image_feature_keys(self) -> tuple[str, ...]:
        return tuple(self.items[0][0].config.image_features)

    @property
    def horizon(self) -> int:
        return int(self.items[0][0].config.horizon)

    @property
    def n_obs_steps(self) -> int:
        return int(self.items[0][0].config.n_obs_steps)

    @property
    def n_action_steps(self) -> int:
        return int(self.items[0][0].config.n_action_steps)

    @property
    def num_inference_steps(self) -> int:
        return int(self.items[0][0].config.num_inference_steps)

    @property
    def ensemble_size(self) -> int:
        return len(self.items)

    def verify_dataset_compatibility(self, dataset_features: dict[str, Any]) -> None:
        """Verify validation dataset features match the checkpoint's expected inputs."""
        state_shape = dataset_features.get("observation.state", {}).get("shape")
        if state_shape != [self.expected_state_dim]:
            raise ValueError(
                f"Dataset observation.state shape {state_shape} != checkpoint "
                f"expected [{self.expected_state_dim}]"
            )

        action_shape = dataset_features.get("action", {}).get("shape")
        if action_shape != [6]:
            raise ValueError(f"Dataset action shape {action_shape} != expected [6]")

        dataset_images = {
            key for key in dataset_features if key.startswith("observation.images.")
        }
        expected_images = set(self.image_feature_keys)
        if not expected_images.issubset(dataset_images):
            missing = sorted(expected_images - dataset_images)
            raise ValueError(
                f"Dataset is missing image features required by checkpoint: {missing}. "
                f"Dataset has {sorted(dataset_images)}; checkpoint expects {sorted(expected_images)}."
            )

    def reset(self) -> None:
        """Clear internal LeRobot observation and action queues on all checkpoints."""
        for policy, _, _, _ in self.items:
            policy.reset()

    def preprocess_observation(
        self,
        raw_observation: dict[str, Any],
        *,
        checkpoint_index: int = 0,
    ) -> dict[str, Tensor]:
        """Apply LeRobot preprocessing once to a single validation frame.

        Returns tensors with leading batch dimension ``B = 1`` placed on ``self.device``.
        """
        _, preprocessor, _, _ = self.items[checkpoint_index]
        required_keys = {"observation.state", *self.image_feature_keys}

        # Filter to policy-required keys and add leading batch dim for unbatched samples.
        local: dict[str, Any] = {}
        for key, value in raw_observation.items():
            if key in required_keys or key == "observation.environment_state":
                if torch.is_tensor(value):
                    local[key] = (
                        value.unsqueeze(0) if value.ndim in (1, 3) else value.clone()
                    )
                else:
                    local[key] = value

        state = local.get("observation.state")
        if (
            not torch.is_tensor(state)
            or state.ndim != 2
            or int(state.shape[1]) != self.expected_state_dim
        ):
            raise ValueError(
                f"Expected observation.state (1, {self.expected_state_dim}), "
                f"got {None if state is None else tuple(state.shape)}"
            )

        processed = preprocessor(local)
        return {
            key: (
                value.to(self.device, non_blocking=True)
                if torch.is_tensor(value)
                else value
            )
            for key, value in processed.items()
        }

    @staticmethod
    def _repeat_batch(processed: dict[str, Tensor], repeats: int) -> dict[str, Tensor]:
        """Broadcast a ``B = 1`` preprocessed frame to ``B = repeats`` for batched seeds."""
        if repeats == 1:
            return dict(processed)
        repeated: dict[str, Tensor] = {}
        for key, value in processed.items():
            if torch.is_tensor(value):
                dims = (repeats,) + (1,) * (value.ndim - 1)
                repeated[key] = value.repeat(*dims)
            else:
                repeated[key] = value
        return repeated

    @staticmethod
    def _prime_observation_queues(
        policy: Any,
        prior_frames: Sequence[dict[str, Tensor]],
    ) -> None:
        """Load historical frames ``O_{t-N_o+1..t-1}`` into policy queues before sampling.

        LeRobot's ``populate_queues`` appends the current frame until
        ``len(queue) == n_obs_steps``. Pushing exactly ``n_obs_steps - 1`` prior frames
        here ensures ``select_action(current_frame)`` appends ``o_t`` once and denoises
        conditioned on the exact historical window ``O_t``.
        """
        policy.reset()
        if not prior_frames:
            return

        queues = getattr(policy, "_queues", None)
        if queues is None:
            return

        image_keys = list(policy.config.image_features)
        for frame in prior_frames:
            if "observation.state" in queues and "observation.state" in frame:
                queues["observation.state"].append(frame["observation.state"])
            if "observation.images" in queues and image_keys:
                # Stack per-camera (B, C, H, W) tensors along dim=-4 -> (B, N_cam, C, H, W)
                # to match LeRobot's DiffusionPolicy.select_action convention.
                stacked_images = torch.stack([frame[key] for key in image_keys], dim=-4)
                queues["observation.images"].append(stacked_images)
            if (
                "observation.environment_state" in queues
                and "observation.environment_state" in frame
            ):
                queues["observation.environment_state"].append(
                    frame["observation.environment_state"]
                )

    @torch.inference_mode()
    def _run_chunk_for_checkpoint(
        self,
        checkpoint_index: int,
        obs_history: Iterable[dict[str, Tensor]],
        steps: int,
        seed: int,
        batch_repeats: int,
    ) -> np.ndarray:
        """Sample ``steps`` postprocessed actions of shape ``(batch_repeats, steps, 6)``."""
        policy, _, postprocessor, _ = self.items[checkpoint_index]
        max_steps = int(policy.config.n_action_steps)
        if steps < 1 or steps > max_steps:
            raise ValueError(
                f"Requested execution steps={steps} outside [1, n_action_steps={max_steps}]"
            )

        # Materialize iterable (handles collections.deque, list, or tuple safely).
        history_list = list(obs_history)
        if not history_list:
            raise ValueError("Observation history cannot be empty")

        n_obs = int(policy.config.n_obs_steps)
        padded_history = history_list[-n_obs:]
        while len(padded_history) < n_obs:
            # Left-pad at episode start (t < n_obs_steps - 1) using earliest frame.
            padded_history.insert(0, padded_history[0])

        batched_history = [
            self._repeat_batch(frame, batch_repeats) for frame in padded_history
        ]

        with torch.random.fork_rng(devices=self._fork_devices):
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            self._prime_observation_queues(policy, batched_history[:-1])

            # Shallow-copy the current frame dict because select_action inserts
            # 'observation.images' in place when image features are present.
            first_raw = policy.select_action(dict(batched_history[-1]))
            chunk_tensors: list[Tensor] = [postprocessor(first_raw)]

            # Pop remaining open-loop chunk actions from the populated action queue.
            queues = getattr(policy, "_queues", None)
            for _ in range(1, steps):
                if queues is not None and len(queues["action"]) > 0:
                    raw_step = queues["action"].popleft()
                else:
                    raw_step = policy.select_action(dict(batched_history[-1]))
                chunk_tensors.append(postprocessor(raw_step))

        # Convert postprocessed tensors to float64 physical velocities (B, steps, 6).
        output_steps: list[np.ndarray] = []
        for tensor in chunk_tensors:
            array = (
                torch.as_tensor(tensor)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64, copy=False)
            )
            if array.ndim == 1:
                array = array[None, :]
            if array.shape != (batch_repeats, 6) or not np.isfinite(array).all():
                raise RuntimeError(
                    f"Invalid diffusion action output: shape={array.shape}, "
                    f"expected=({batch_repeats}, 6)"
                )
            output_steps.append(array)
        return np.stack(output_steps, axis=1)

    def sample_action_chunk(
        self,
        obs_history_per_ckpt: Sequence[Iterable[dict[str, Tensor]]],
        *,
        steps: int,
        episode_id: int,
        frame_idx: int,
        noise_seeds: Sequence[int],
        batched_noise_sampling: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministically sample ``K`` action chunks of length ``steps``.

        Args:
            obs_history_per_ckpt: Per-checkpoint iterable (e.g., ``deque``) of
                preprocessed observation dicts in chronological order.
            steps: Number of open-loop action steps to return (``1 <= steps <= n_action_steps``).
            episode_id: Raw episode index used to salt deterministic RNG seeds.
            frame_idx: Frame index within the episode used to salt deterministic RNG seeds.
            noise_seeds: Fixed list of integer DDIM noise seeds (e.g., ``[0, 1, 2, 3, 4]``).
            batched_noise_sampling: If True, evaluates all ``K`` noise seeds in one
                batched DDIM forward pass; if False, runs each seed sequentially.

        Returns:
            samples: ``(K, steps, 6)`` physical joint velocity chunks [rad/s], averaged
                across ensemble checkpoints when ``ensemble_size > 1``.
            ensemble_std: ``(steps, 6)`` checkpoint-ensemble standard deviation (zeros
                for a single checkpoint).
        """
        if len(obs_history_per_ckpt) != self.ensemble_size:
            raise ValueError(
                f"Expected {self.ensemble_size} observation histories, "
                f"got {len(obs_history_per_ckpt)}"
            )
        num_seeds = len(noise_seeds)
        if num_seeds < 1:
            raise ValueError("noise_seeds must contain at least one integer seed")

        per_ckpt_chunks: list[np.ndarray] = []
        for ckpt_idx in range(self.ensemble_size):
            # Convert once per checkpoint so sequential seed loops can reuse the list.
            history = list(obs_history_per_ckpt[ckpt_idx])
            if batched_noise_sampling and num_seeds > 1:
                batch_seed = derive_deterministic_seed(
                    episode_id, frame_idx, tuple(noise_seeds), ckpt_idx
                )
                chunk = self._run_chunk_for_checkpoint(
                    ckpt_idx,
                    history,
                    steps,
                    batch_seed,
                    batch_repeats=num_seeds,
                )
            else:
                seed_chunks: list[np.ndarray] = []
                for noise_seed in noise_seeds:
                    step_seed = derive_deterministic_seed(
                        episode_id, frame_idx, int(noise_seed), ckpt_idx
                    )
                    single = self._run_chunk_for_checkpoint(
                        ckpt_idx,
                        history,
                        steps,
                        step_seed,
                        batch_repeats=1,
                    )
                    seed_chunks.append(single[0])
                chunk = np.stack(seed_chunks, axis=0)  # (K, steps, 6)
            per_ckpt_chunks.append(chunk)

        stacked = np.stack(per_ckpt_chunks, axis=0)  # (E, K, steps, 6)
        samples = stacked.mean(axis=0)               # (K, steps, 6)
        if self.ensemble_size > 1:
            ensemble_std = stacked.mean(axis=1).std(axis=0, ddof=1)
        else:
            ensemble_std = np.zeros((steps, 6), dtype=np.float64)
        return samples, ensemble_std

    @torch.inference_mode()
    def predict_batch(
        self,
        batch: dict[str, Any],
        *,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Backward-compatible single-step batched prediction helper."""
        observations = {
            key: value for key, value in batch.items() if key.startswith("observation.")
        }
        state = observations.get("observation.state")
        if (
            not torch.is_tensor(state)
            or state.ndim != 2
            or int(state.shape[1]) != self.expected_state_dim
        ):
            raise ValueError(
                f"Expected observation.state (B, {self.expected_state_dim}), "
                f"got {None if state is None else tuple(state.shape)}"
            )

        predictions: list[np.ndarray] = []
        for ckpt_idx, (policy, preprocessor, postprocessor, _) in enumerate(self.items):
            local = {
                key: value.clone() if torch.is_tensor(value) else value
                for key, value in observations.items()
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
            step_seed = derive_deterministic_seed("predict_batch", seed, ckpt_idx)
            with torch.random.fork_rng(devices=self._fork_devices):
                torch.manual_seed(step_seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(step_seed)
                policy.reset()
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
            if array.ndim != 2 or array.shape[1] != 6 or not np.isfinite(array).all():
                raise RuntimeError(
                    f"Invalid diffusion batch prediction: shape={array.shape}"
                )
            predictions.append(array)

        stacked = np.stack(predictions, axis=0)
        mean = stacked.mean(axis=0)
        uncertainty = (
            stacked.std(axis=0, ddof=1) if len(predictions) > 1 else np.zeros_like(mean)
        )
        return mean, uncertainty