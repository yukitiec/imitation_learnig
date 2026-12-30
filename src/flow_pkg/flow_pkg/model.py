"""Conditional Flow Matching (CFM) policy with Temporal U-Net and Euler ODE sampling.

Supports all three formulations via ``FlowConfig``:
  * Baseline          : 6-D state ``q_robot`` + 2 RGB (or 2 RGB + 2 DIS flow) streams
  * Force-conditioned : 12-D state ``[q_robot, ft]`` + visual streams
  * Force-dreaming    : 12-D state + visual streams + auxiliary ``ObservationForceHead``
                        predicting standardized future wrench chunks ``(t+1 .. t+H)``

All state/action/wrench normalization lives inside ``self.normalizer`` (checkpoint-
persistent), and ImageNet visual normalization lives inside ``LeRobotVisionEncoder``
(controlled by ``config.image_normalization``), guaranteeing identical preprocessing
and postprocessing across training, offline evaluation, and ROS deployment.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lerobot_backbone import LeRobotConditionalUNet
from .lerobot_vision import (
    SUPPORTED_IMAGE_NORMALIZATIONS,
    LeRobotVisionEncoder,
)
from .normalization import SUPPORTED_MODES, MeanStdNormalizer

# Fields that must match when warm-starting from a pretrained FlowPolicy checkpoint.
COMPATIBLE_BACKBONE_FIELDS: tuple[str, ...] = (
    "state_dim",
    "action_dim",
    "horizon",
    "n_obs_steps",
    "n_action_steps",
    "hidden_dim",
    "architecture",
    "unet_down_dims",
    "unet_kernel_size",
    "unet_groups",
    "time_embed_dim",
    "normalization_mode",
    "vision_backbone",
    "image_size",
    "separate_rgb_encoders",
    "shared_image_encoder",
    "image_processing_method",
    "image_normalization",
    "use_group_norm",
    "spatial_softmax_num_keypoints",
)


@dataclass
class FlowConfig:
    """Architecture, modality, and normalization configuration for ``FlowPolicy``."""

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
    architecture: str = "lerobot_conditional_unet1d"
    unet_down_dims: tuple[int, ...] = (128, 256, 512)
    unet_kernel_size: int = 5
    unet_groups: int = 8
    time_embed_dim: int = 128
    force_hidden_dim: int = 256
    force_action_detach: bool = False  # legacy compatibility; unused
    normalization_mode: str = "MIN_MAX"
    # Default "none" preserves behavior when deserializing older checkpoints that
    # predated explicit ImageNet normalization; refactored YAMLs set "imagenet".
    image_normalization: str = "none"
    vision_backbone: str = "resnet18"
    image_size: tuple[int, int] = (512, 512)
    separate_rgb_encoders: bool = False
    shared_image_encoder: bool = True
    image_processing_method: str = "none"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    use_group_norm: bool = False
    spatial_softmax_num_keypoints: int = 32

    def __post_init__(self) -> None:
        self.unet_down_dims = tuple(int(dim) for dim in self.unet_down_dims)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.normalization_mode = str(self.normalization_mode).strip().upper()
        self.image_normalization = str(self.image_normalization).strip().lower()
        self.image_processing_method = str(self.image_processing_method).strip().lower()

    def validate(self) -> None:
        """Fail fast on invalid shapes, U-Net divisibility, or modality contradictions."""
        if self.state_dim not in (6, 12) or self.action_dim != 6:
            raise ValueError(
                f"Expected 6-D/12-D state and 6-D action, got state={self.state_dim}, "
                f"action={self.action_dim}"
            )
        if self.force_dreaming and self.state_dim != 12:
            raise ValueError(
                f"force_dreaming=true requires state_dim=12, got {self.state_dim}"
            )
        if self.architecture != "lerobot_conditional_unet1d":
            raise ValueError("Only architecture='lerobot_conditional_unet1d' is supported")
        if not (1 <= self.n_action_steps <= self.horizon) or self.n_obs_steps < 1:
            raise ValueError(
                f"Invalid horizon/steps: horizon={self.horizon}, "
                f"n_obs_steps={self.n_obs_steps}, n_action_steps={self.n_action_steps}"
            )
        if self.ode_steps < 1 or self.hidden_dim < 1 or self.force_hidden_dim < 1:
            raise ValueError("ode_steps, hidden_dim, and force_hidden_dim must be positive")
        if self.normalization_mode not in SUPPORTED_MODES:
            raise ValueError(
                f"normalization_mode must be one of {SUPPORTED_MODES}, "
                f"got {self.normalization_mode!r}"
            )
        if self.image_normalization not in SUPPORTED_IMAGE_NORMALIZATIONS:
            raise ValueError(
                f"image_normalization must be one of {SUPPORTED_IMAGE_NORMALIZATIONS}, "
                f"got {self.image_normalization!r}"
            )
        if self.image_processing_method not in ("none", "dis"):
            raise ValueError(
                f"image_processing_method must be 'none' or 'dis', "
                f"got {self.image_processing_method!r}"
            )
        if self.shared_image_encoder == self.separate_rgb_encoders:
            raise ValueError(
                "Exactly one of shared_image_encoder or separate_rgb_encoders must be true"
            )
        if (
            len(self.unet_down_dims) < 2
            or any(dim < 1 or dim % self.unet_groups != 0 for dim in self.unet_down_dims)
        ):
            raise ValueError(
                f"unet_down_dims={self.unet_down_dims} must have >=2 entries "
                f"divisible by unet_groups={self.unet_groups}"
            )
        downsample_factor = 2 ** len(self.unet_down_dims)
        if self.horizon % downsample_factor != 0:
            raise ValueError(
                f"horizon={self.horizon} must be divisible by {downsample_factor} "
                f"(2 ** len(unet_down_dims) for unet_down_dims={list(self.unet_down_dims)})"
            )


class ObservationForceHead(nn.Module):
    """Predict standardized future wrench chunks ``(B, horizon, 6)`` from observations only."""

    def __init__(self, condition_dim: int, horizon: int, hidden: int) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.net = nn.Sequential(
            nn.Linear(int(condition_dim), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.horizon * 6),
        )

    def forward(self, condition: Tensor) -> Tensor:
        return self.net(condition).reshape(-1, self.horizon, 6)


class FlowPolicy(nn.Module):
    """Temporal U-Net Conditional Flow Matching policy with optional Force Dreaming."""

    def __init__(self, config: FlowConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        # Diagnostic scalars overwritten on every training forward pass.
        self.last_R_F = torch.tensor(0.0)
        self.last_weighted_force = torch.tensor(0.0)

        self.normalizer = MeanStdNormalizer(
            config.state_dim,
            config.action_dim,
            mode=config.normalization_mode,
        )

        vision_kwargs = {
            "image_size": tuple(config.image_size),
            "backbone": config.vision_backbone,
            "pretrained_backbone_weights": config.pretrained_backbone_weights,
            "use_group_norm": config.use_group_norm,
            "spatial_softmax_num_keypoints": config.spatial_softmax_num_keypoints,
            "image_normalization": config.image_normalization,
        }
        self.left_image_encoder = LeRobotVisionEncoder(**vision_kwargs)
        self.right_image_encoder = (
            self.left_image_encoder
            if config.shared_image_encoder
            else LeRobotVisionEncoder(**vision_kwargs)
        )
        if config.image_processing_method == "dis":
            self.left_flow_encoder: LeRobotVisionEncoder | None = (
                self.left_image_encoder
                if config.shared_image_encoder
                else LeRobotVisionEncoder(**vision_kwargs)
            )
            self.right_flow_encoder: LeRobotVisionEncoder | None = (
                self.left_image_encoder
                if config.shared_image_encoder
                else LeRobotVisionEncoder(**vision_kwargs)
            )
        else:
            self.left_flow_encoder = None
            self.right_flow_encoder = None

        visual_dim = self.left_image_encoder.feature_dim
        if visual_dim != self.right_image_encoder.feature_dim:
            raise ValueError("Camera visual encoder feature dimensions differ")

        num_streams = 4 if config.image_processing_method == "dis" else 2
        raw_cond_dim = config.n_obs_steps * (config.state_dim + num_streams * visual_dim)
        self.observation_encoder = nn.Sequential(
            nn.Linear(raw_cond_dim, config.hidden_dim),
            nn.SiLU(),
        )

        self.unet = LeRobotConditionalUNet(
            action_dim=config.action_dim,
            global_cond_dim=config.hidden_dim,
            horizon=config.horizon,
            n_obs_steps=config.n_obs_steps,
            n_action_steps=config.n_action_steps,
            down_dims=config.unet_down_dims,
            kernel_size=config.unet_kernel_size,
            n_groups=config.unet_groups,
            time_embed_dim=config.time_embed_dim,
        )

        self.force_head = (
            ObservationForceHead(
                config.hidden_dim, config.horizon, config.force_hidden_dim
            )
            if config.force_dreaming
            else None
        )

    def encode(
        self,
        state: Tensor,
        left: Tensor,
        right: Tensor,
        left_flow: Tensor | None = None,
        right_flow: Tensor | None = None,
    ) -> Tensor:
        """Encode normalized state history and 2-or-4 visual streams into ``(B, hidden_dim)``."""
        if state.ndim != 3 or state.shape[1:] != (
            self.config.n_obs_steps,
            self.config.state_dim,
        ):
            raise ValueError(
                f"Invalid state history shape {tuple(state.shape)}; "
                f"expected (B, {self.config.n_obs_steps}, {self.config.state_dim})"
            )
        batch_size, obs_steps, _ = state.shape
        expected_img_shape = (batch_size, obs_steps, 3, *self.config.image_size)

        streams: list[tuple[Tensor, LeRobotVisionEncoder]] = [
            (left, self.left_image_encoder),
            (right, self.right_image_encoder),
        ]
        if self.config.image_processing_method == "dis":
            if left_flow is None or right_flow is None:
                raise ValueError("DIS mode requires both left_flow and right_flow tensors")
            assert self.left_flow_encoder is not None and self.right_flow_encoder is not None
            streams.extend(
                (
                    (left_flow, self.left_flow_encoder),
                    (right_flow, self.right_flow_encoder),
                )
            )

        for image, _ in streams:
            if tuple(image.shape) != expected_img_shape:
                raise ValueError(
                    f"Invalid visual history shape {tuple(image.shape)}; "
                    f"expected {expected_img_shape}"
                )

        if self.config.shared_image_encoder:
            # Batch all streams through the shared ResNet18 once for consistent
            # BatchNorm statistics and faster GPU throughput.
            num_streams = len(streams)
            stacked = torch.stack([image for image, _ in streams], dim=0)
            flat = stacked.reshape(num_streams * batch_size * obs_steps, 3, *self.config.image_size)
            encoded = self.left_image_encoder(flat)
            visual = (
                encoded.reshape(num_streams, batch_size, obs_steps, -1)
                .permute(1, 2, 0, 3)
                .reshape(batch_size, obs_steps, -1)
            )
            combined = torch.cat((state, visual), dim=-1)
        else:
            features = [state]
            for image, encoder in streams:
                encoded = encoder(image.reshape(-1, *image.shape[-3:]))
                features.append(encoded.reshape(batch_size, obs_steps, -1))
            combined = torch.cat(features, dim=-1)

        return self.observation_encoder(combined.reshape(batch_size, -1))

    def velocity(self, x: Tensor, t: Tensor, condition: Tensor) -> Tensor:
        """Evaluate the learned Conditional Flow Matching velocity field ``v(x_t, t | c)``."""
        return self.unet(x, t, condition)

    def predict_force(self, condition: Tensor) -> Tensor:
        """Predict future wrench chunks in calibrated physical units ``(N, N*m)``."""
        if self.force_head is None:
            raise RuntimeError("Force head is disabled (policy.force_dreaming=false)")
        return self.normalizer.denormalize_force(self.force_head(condition))

    def forward(
        self,
        state: Tensor,
        left: Tensor,
        right: Tensor,
        action: Tensor,
        *,
        future_ft: Tensor | None = None,
        force_weight: float = 0.0,
        left_flow: Tensor | None = None,
        right_flow: Tensor | None = None,
        action_mask: Tensor | None = None,
        force_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute Conditional Flow Matching loss plus optional masked Smooth-L1 wrench loss."""
        self.normalizer.require_fitted()
        weight = float(force_weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(
                f"force_weight must be finite and nonnegative, got {force_weight!r}"
            )

        target = self.normalizer.normalize_action(action)
        norm_state = self.normalizer.normalize_state(state)
        condition = self.encode(norm_state, left, right, left_flow, right_flow)

        # Optimal-transport straight-line interpolation: x_t = (1 - t) * eps + t * x_1,
        # target velocity u_t = x_1 - eps.
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype)
        xt = (1.0 - t[:, None, None]) * noise + t[:, None, None] * target
        target_velocity = target - noise

        loss_elements = (self.velocity(xt, t, condition) - target_velocity).square()
        if action_mask is None:
            flow_loss = loss_elements.mean()
        else:
            mask = action_mask.to(dtype=loss_elements.dtype).unsqueeze(-1)
            flow_loss = (loss_elements * mask).sum() / (
                mask.sum() * target.shape[-1]
            ).clamp_min(1.0)

        force_loss = flow_loss.new_zeros(())
        if self.force_head is None and weight != 0.0:
            raise ValueError("force_weight must be zero when force_dreaming is disabled")
        if self.force_head is not None:
            if future_ft is None:
                raise ValueError("future_ft is required when force_dreaming is enabled")
            forecast = self.force_head(condition)
            target_ft = self.normalizer.normalize_force(future_ft)
            if force_mask is not None:
                # Re-zero padded entries after standardization for clean numerics.
                target_ft = target_ft.masked_fill(~force_mask.unsqueeze(-1), 0.0)
            element_loss = F.smooth_l1_loss(forecast, target_ft, reduction="none")
            if force_mask is None:
                force_loss = element_loss.mean()
            else:
                mask = force_mask.to(dtype=element_loss.dtype).unsqueeze(-1)
                force_loss = (element_loss * mask).sum() / (mask.sum() * 6.0).clamp_min(1.0)

        weighted_force = weight * force_loss
        # Scalar loss contribution ratio (diagnostic only, not gradient-norm ratio).
        self.last_R_F = (
            weighted_force.detach() / flow_loss.detach().abs().clamp_min(1e-8)
        )
        self.last_weighted_force = weighted_force.detach()

        total_loss = flow_loss + weighted_force
        return total_loss, flow_loss.detach(), force_loss.detach()

    def loss(self, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor, Tensor]:
        """Alias for ``forward()`` retained for caller compatibility."""
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def sample(
        self,
        state: Tensor,
        left: Tensor,
        right: Tensor,
        *,
        steps: int | None = None,
        noise: Tensor | None = None,
        return_force: bool = False,
        left_flow: Tensor | None = None,
        right_flow: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Integrate ``dx/dt = v(x_t, t | c)`` from ``t=0`` to ``t=1`` with Euler steps."""
        self.normalizer.require_fitted()
        norm_state = self.normalizer.normalize_state(state)
        condition = self.encode(norm_state, left, right, left_flow, right_flow)

        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        x = (
            torch.randn(shape, dtype=state.dtype, device=state.device)
            if noise is None
            else noise.clone().to(device=state.device, dtype=state.dtype)
        )
        if tuple(x.shape) != shape:
            raise ValueError(f"Invalid noise shape {tuple(x.shape)}; expected {shape}")

        count = self.config.ode_steps if steps is None else int(steps)
        if count < 1:
            raise ValueError(f"ODE steps must be positive, got {count}")

        dt = 1.0 / count
        for step_idx in range(count):
            t = torch.full((shape[0],), step_idx * dt, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, condition) * dt

        actions = self.normalizer.denormalize_action(x)
        if return_force:
            return actions, self.predict_force(condition)
        return actions

    def load_pretrained_backbone(self, checkpoint_dir: str | Path) -> FlowConfig:
        """Warm-start weights and normalizer from a pretrained ``FlowPolicy`` checkpoint.

        Allows initializing a ``force_dreaming=True`` policy from a trained
        ``force_dreaming=False`` (force-conditioned) checkpoint while verifying
        exact architecture and normalization compatibility.
        """
        resolved = resolve_model_directory(checkpoint_dir)
        source_cfg = FlowConfig(
            **json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        )
        source_cfg.validate()

        mismatches = [
            f"{field}: target={getattr(self.config, field)!r} vs "
            f"initial={getattr(source_cfg, field)!r}"
            for field in COMPATIBLE_BACKBONE_FIELDS
            if getattr(self.config, field) != getattr(source_cfg, field)
        ]
        if mismatches:
            raise ValueError(
                f"Incompatible initial_policy {resolved}:\n  " + "\n  ".join(mismatches)
            )

        state_dict = torch.load(
            resolved / "model.pt", map_location="cpu", weights_only=True
        )
        incompatible = self.load_state_dict(state_dict, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys when loading initial_policy {resolved}: "
                f"{incompatible.unexpected_keys[:10]}"
            )
        allowed_missing = [
            key
            for key in incompatible.missing_keys
            if self.config.force_dreaming and key.startswith("force_head.")
        ]
        if len(allowed_missing) != len(incompatible.missing_keys):
            disallowed = [
                key
                for key in incompatible.missing_keys
                if key not in set(allowed_missing)
            ]
            raise RuntimeError(
                f"Missing required backbone keys in initial_policy {resolved}: "
                f"{disallowed[:10]}"
            )

        self.normalizer.require_fitted()
        return source_cfg

    def save(self, directory: str | Path) -> None:
        """Atomically persist weights and config JSON to ``directory``."""
        self.normalizer.require_fitted()
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        # Atomic write for model.pt
        fd_w, tmp_weights = tempfile.mkstemp(
            prefix=".model.pt.", suffix=".tmp", dir=str(target_dir)
        )
        os.close(fd_w)
        try:
            torch.save(self.state_dict(), tmp_weights)
            os.replace(tmp_weights, target_dir / "model.pt")
        except Exception:
            try:
                os.unlink(tmp_weights)
            except OSError:
                pass
            raise

        # Atomic write for config.json
        fd_c, tmp_cfg = tempfile.mkstemp(
            prefix=".config.json.", suffix=".tmp", dir=str(target_dir)
        )
        try:
            with os.fdopen(fd_c, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(asdict(self.config), indent=2) + "\n")
            os.replace(tmp_cfg, target_dir / "config.json")
        except Exception:
            try:
                os.unlink(tmp_cfg)
            except OSError:
                pass
            raise

    @classmethod
    def load(
        cls,
        directory: str | Path,
        device: str | torch.device = "cpu",
    ) -> FlowPolicy:
        """Load a saved ``FlowPolicy`` checkpoint in ``eval()`` mode."""
        resolved = resolve_model_directory(directory)
        config = FlowConfig(
            **json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        )
        model = cls(config)
        state_dict = torch.load(
            resolved / "model.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state_dict, strict=True)
        model.normalizer.require_fitted()
        return model.to(device).eval()


def resolve_model_directory(path: str | Path) -> Path:
    """Accept either a checkpoint root or its nested ``pretrained_model`` directory."""
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if (directory / "model.pt").is_file() and (directory / "config.json").is_file():
            return directory
    raise FileNotFoundError(
        f"No FlowPolicy checkpoint (model.pt + config.json) found under {candidate}"
    )