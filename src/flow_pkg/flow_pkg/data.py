"""LeRobot dataset bridge for Flow Matching with explicit 60 Hz horizons and padding masks.

Key preprocessing guarantees:
  * Validates image modality (``none``: 2 RGB streams vs. ``dis``: 2 RGB + 2 DIS
    optical-flow streams) and tensor resolution against ``meta/info.json``.
  * Converts ``uint8`` frames cleanly to ``float32`` in ``[0, 1]`` (never mis-scaling
    dark or near-zero flow frames where ``max() <= 1``).
  * Attaches ``action_valid`` (``~action_is_pad``) so episode-tail padding is masked
    out of flow-matching loss.
  * When ``force_dreaming=True``, reads strictly future wrench chunks ``t+1 .. t+H``
    directly from the in-memory Arrow table (zero duplicate video decoding!) and
    attaches ``force_valid`` masking frames past episode end.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

RAW_IMAGE_KEYS: tuple[str, str] = (
    "observation.images.left",
    "observation.images.right",
)
FLOW_IMAGE_KEYS: tuple[str, str] = (
    "observation.images.left_flow",
    "observation.images.right_flow",
)


def _to_unit_float_images(raw: Any, n_obs_steps: int, image_size: tuple[int, int]) -> Tensor:
    """Convert raw video tensor to ``float32`` in ``[0, 1]`` with shape ``(S, 3, H, W)``."""
    tensor = torch.as_tensor(raw)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4:
        raise ValueError(
            f"Expected image tensor [S, 3, H, W] or [3, H, W], got {tuple(tensor.shape)}"
        )

    if tensor.dtype == torch.uint8:
        tensor = tensor.float() / 255.0
    else:
        tensor = tensor.float()
        if tensor.numel() > 0 and float(tensor.max().item()) > 1.0:
            tensor = tensor / 255.0

    expected_shape = (n_obs_steps, 3, int(image_size[0]), int(image_size[1]))
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Invalid image tensor shape {tuple(tensor.shape)}; expected {expected_shape}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError("Encountered non-finite pixel values in dataset image")
    return tensor


def _scalar_int(value: Any) -> int:
    if torch.is_tensor(value):
        return int(value.reshape(-1)[0].item())
    return int(np.asarray(value).reshape(-1)[0])


class FlowDataset(Dataset):
    """Wrap ``LeRobotDataset`` for Baseline, Force-Conditioned, and Force-Dreaming Flow Matching."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        config: Any,
        fps: int = 60,
    ) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.config = config
        self.fps = int(fps)
        if self.fps < 1:
            raise ValueError(f"fps must be positive, got {fps}")

        self.root = Path(root).expanduser().resolve()
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"LeRobot dataset metadata not found: {info_path}")

        self.image_mode = str(getattr(config, "image_processing_method", "none"))
        if self.image_mode not in ("none", "dis"):
            raise ValueError(f"Unsupported image_processing_method: {self.image_mode!r}")

        features = json.loads(info_path.read_text(encoding="utf-8")).get("features", {})
        self.image_keys = list(RAW_IMAGE_KEYS)
        if self.image_mode == "dis":
            self.image_keys.extend(FLOW_IMAGE_KEYS)

        actual_images = {
            key for key in features if key.startswith("observation.images.")
        }
        if actual_images != set(self.image_keys):
            raise ValueError(
                f"Dataset image feature mismatch in {info_path}: "
                f"found {sorted(actual_images)}, expected {sorted(self.image_keys)}"
            )

        state_shape = features.get("observation.state", {}).get("shape")
        action_shape = features.get("action", {}).get("shape")
        if state_shape != [config.state_dim]:
            raise ValueError(
                f"Dataset observation.state shape {state_shape} does not match "
                f"policy.state_dim={config.state_dim}"
            )
        if action_shape != [config.action_dim]:
            raise ValueError(
                f"Dataset action shape {action_shape} does not match "
                f"policy.action_dim={config.action_dim}"
            )

        obs_offsets = [index / self.fps for index in range(1 - config.n_obs_steps, 1)]
        action_offsets = [index / self.fps for index in range(config.horizon)]

        self.base = LeRobotDataset(
            repo_id,
            root=self.root,
            delta_timestamps={
                "action": action_offsets,
                "observation.state": obs_offsets,
                **{key: obs_offsets for key in self.image_keys},
            },
        )

        # Cache per-episode 6-D wrench sequences in memory so force-dreaming avoids
        # instantiating a second LeRobotDataset (which would decode all videos twice).
        self._episode_ft: dict[int, Tensor] | None = None
        self._future_state_fallback: Any = None
        if config.force_dreaming:
            if config.state_dim != 12:
                raise ValueError(
                    f"force_dreaming requires 12-D observation.state, got {config.state_dim}"
                )
            self._episode_ft = self._build_episode_wrench_index()
            if self._episode_ft is None:
                # Fallback if hf_dataset columns are unavailable in a custom fork.
                self._future_state_fallback = LeRobotDataset(
                    repo_id,
                    root=self.root,
                    delta_timestamps={
                        "observation.state": [
                            index / self.fps for index in range(1, config.horizon + 1)
                        ],
                    },
                )

    def _build_episode_wrench_index(self) -> dict[int, Tensor] | None:
        """Build ``{episode_index: Tensor[T, 6]}`` from the tabular Arrow dataset."""
        hf_dataset = getattr(self.base, "hf_dataset", None)
        if hf_dataset is None:
            return None
        column_names = set(getattr(hf_dataset, "column_names", ()))
        if not {"episode_index", "frame_index", "observation.state"}.issubset(column_names):
            return None

        episodes = np.asarray(hf_dataset["episode_index"], dtype=np.int64).reshape(-1)
        frames = np.asarray(hf_dataset["frame_index"], dtype=np.int64).reshape(-1)
        states = np.asarray(hf_dataset["observation.state"], dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != 12 or not np.isfinite(states).all():
            raise ValueError(
                f"Tabular observation.state must be finite [N, 12], got {states.shape}"
            )

        ft_all = states[:, -6:]
        index: dict[int, Tensor] = {}
        for episode_id in np.unique(episodes):
            mask = episodes == episode_id
            ep_frames = frames[mask]
            order = np.argsort(ep_frames, kind="stable")
            sorted_frames = ep_frames[order]
            expected_frames = np.arange(len(sorted_frames), dtype=np.int64)
            if not np.array_equal(sorted_frames, expected_frames):
                raise ValueError(
                    f"Episode {int(episode_id)} has non-contiguous frame_index values"
                )
            index[int(episode_id)] = torch.from_numpy(
                np.ascontiguousarray(ft_all[mask][order])
            )
        return index

    def tabular_scalar_arrays(self) -> tuple[Tensor, Tensor, Tensor | None] | None:
        """Return ``(states, actions, forces)`` directly from Arrow without video decoding."""
        hf_dataset = getattr(self.base, "hf_dataset", None)
        if hf_dataset is None:
            return None
        column_names = set(getattr(hf_dataset, "column_names", ()))
        if not {"observation.state", "action"}.issubset(column_names):
            return None

        states = torch.from_numpy(
            np.asarray(hf_dataset["observation.state"], dtype=np.float32)
        )
        actions = torch.from_numpy(
            np.asarray(hf_dataset["action"], dtype=np.float32)
        )
        forces = states[:, -6:] if self.config.force_dreaming else None
        return states, actions, forces

    def __len__(self) -> int:
        return len(self.base)

    def _slice_future_wrench(self, row: dict[str, Any], index: int) -> tuple[Tensor, Tensor]:
        """Return strictly future wrench targets ``(H, 6)`` (t+1..t+H) and validity mask ``(H,)``."""
        horizon = self.config.horizon
        if self._episode_ft is not None:
            episode_idx = _scalar_int(row["episode_index"])
            frame_idx = _scalar_int(row["frame_index"])
            if episode_idx not in self._episode_ft:
                raise KeyError(f"Unknown episode_index {episode_idx} in wrench index")
            sequence = self._episode_ft[episode_idx]
            if not 0 <= frame_idx < len(sequence):
                raise IndexError(
                    f"Invalid frame_index {frame_idx} for episode {episode_idx} "
                    f"(length {len(sequence)})"
                )

            target = torch.zeros((horizon, 6), dtype=torch.float32)
            valid = torch.zeros(horizon, dtype=torch.bool)
            available = max(0, min(horizon, len(sequence) - frame_idx - 1))
            if available > 0:
                target[:available] = sequence[frame_idx + 1 : frame_idx + 1 + available]
                valid[:available] = True
            return target, valid

        assert self._future_state_fallback is not None
        future_row = self._future_state_fallback[index]
        future = torch.as_tensor(future_row["observation.state"], dtype=torch.float32)
        if future.shape != (horizon, 12):
            raise ValueError(f"Invalid future wrench target shape: {tuple(future.shape)}")
        pad = future_row.get("observation.state_is_pad")
        if pad is None:
            valid = torch.ones(horizon, dtype=torch.bool)
        else:
            valid = ~torch.as_tensor(pad, dtype=torch.bool).reshape(horizon)
        target = future[:, -6:].clone()
        target[~valid] = 0.0
        return target, valid

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        row = self.base[index]
        state = torch.as_tensor(row["observation.state"], dtype=torch.float32)
        action = torch.as_tensor(row["action"], dtype=torch.float32)

        if state.ndim == 1:
            state = state.unsqueeze(0)
        if action.ndim == 1:
            raise ValueError("LeRobot action delta timestamps did not produce a horizon")

        if state.shape != (self.config.n_obs_steps, self.config.state_dim):
            raise ValueError(
                f"Unexpected state shape {tuple(state.shape)}; "
                f"expected {(self.config.n_obs_steps, self.config.state_dim)}"
            )
        if action.shape != (self.config.horizon, self.config.action_dim):
            raise ValueError(
                f"Unexpected action shape {tuple(action.shape)}; "
                f"expected {(self.config.horizon, self.config.action_dim)}"
            )

        image_size = tuple(self.config.image_size)
        left = _to_unit_float_images(
            row["observation.images.left"], self.config.n_obs_steps, image_size
        )
        right = _to_unit_float_images(
            row["observation.images.right"], self.config.n_obs_steps, image_size
        )

        # Convert LeRobot's *_is_pad flags into validity masks (True = real frame).
        action_is_pad = row.get("action_is_pad")
        if action_is_pad is None:
            action_valid = torch.ones(self.config.horizon, dtype=torch.bool)
        else:
            action_valid = ~torch.as_tensor(action_is_pad, dtype=torch.bool).reshape(
                self.config.horizon
            )

        result: dict[str, Tensor] = {
            "state": state,
            "left": left,
            "right": right,
            "action": action,
            "action_valid": action_valid,
        }

        if self.image_mode == "dis":
            for side in ("left", "right"):
                result[f"{side}_flow"] = _to_unit_float_images(
                    row[f"observation.images.{side}_flow"],
                    self.config.n_obs_steps,
                    image_size,
                )

        if self.config.force_dreaming:
            future_ft, force_valid = self._slice_future_wrench(row, index)
            result["future_ft"] = future_ft
            result["force_valid"] = force_valid

        return result