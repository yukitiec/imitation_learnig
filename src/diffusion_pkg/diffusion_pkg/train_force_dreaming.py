"""Force-Dreaming Diffusion Policy trainer (Temporal U-Net + DDIM + auxiliary wrench head).

Initializes from a trained force-conditioned Diffusion Policy checkpoint and
fine-tunes it jointly with an auxiliary future-wrench prediction head:
  * Input/output preprocessing: LeRobot's ``preprocessor``/``postprocessor`` loaded
    from ``model.initial_policy`` own Diffusion state/action/image normalization
    (typically ``MIN_MAX`` for state/action, ``MEAN_STD`` for images) and are
    verified before step 1 against training ``meta/stats.json``.
  * Auxiliary wrench targets: future calibrated F/T chunks ``(t+1 .. t+H)`` are
    standardized using training ``observation.state[-6:]`` MEAN_STD statistics
    and persisted alongside every checkpoint in ``force_normalization.json``.
  * Best checkpoint selection: tracks the rolling mean of primary diffusion
    denoising loss over ``training.best_window_steps`` (default 100) and
    atomically updates ``checkpoints/best``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import deque
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, default_collate

from .common import atomic_symlink, load_yaml, write_json
from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingDiffusion
from .image_features import (
    assert_shared_diffusion_encoder,
    resolve_image_mode,
    validate_dataset_images,
)

ALLOWED_FORCE_WEIGHTS: tuple[float, ...] = (
    0.0005,
    0.001,
    0.002,
    0.003,
    0.004,
    0.005,
    0.006,
    0.007,
    0.008,
    0.009,
    0.01,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
)
Precision = Literal["fp32", "bf16", "fp16"]
WEIGHT_FILES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)
MAX_CONSECUTIVE_FP16_OVERFLOWS = 20


class BestDreamingDiffusionCheckpoint:
    """Track lowest rolling primary diffusion loss across numbered checkpoints."""

    def __init__(self, output: Path, window: int = 100) -> None:
        if isinstance(window, bool) or window < 1:
            raise ValueError(f"best_window_steps must be positive, got {window!r}")
        self.output = Path(output)
        self.window = int(window)
        self.values: deque[float] = deque(maxlen=self.window)
        self.best: float = float("inf")
        self.step: int | None = None

    def observe(self, diffusion_loss: float) -> None:
        scalar = float(diffusion_loss)
        if not math.isfinite(scalar):
            raise ValueError(f"Non-finite diffusion training loss: {diffusion_loss!r}")
        self.values.append(scalar)

    def consider(self, step: int) -> bool:
        if not self.values:
            raise RuntimeError("No training losses observed before consider()")
        score = sum(self.values) / len(self.values)
        if score >= self.best:
            return False

        target = self.output / "checkpoints" / f"{step:06d}"
        if not (target / "pretrained_model").is_dir() or not (
            target / "force_dream_head.pt"
        ).is_file():
            raise RuntimeError(f"Incomplete force-dreaming checkpoint: {target}")

        atomic_symlink(self.output / "checkpoints" / "best", target.name)
        self.best = score
        self.step = step

        write_json(
            self.output / "checkpoints" / "best_metric.json",
            {
                "metric": "rolling_train_diffusion_loss",
                "score": score,
                "step": step,
                "window_steps": self.window,
                "selection_source": "training",
            },
        )
        print(
            f"[Best Force Dreaming Diffusion] step={step} diffusion_loss={score:.6f}",
            flush=True,
        )
        return True


def require_mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{key}' must be a mapping")
    return value


def positive_int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{section}.{key} must be a positive integer, got bool")
    try:
        parsed = int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{section}.{key} must be a positive integer") from exc
    if parsed < 1:
        raise ValueError(f"{section}.{key} must be positive, got {parsed}")
    return parsed


def positive_float(mapping: dict[str, Any], key: str, section: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool):
        raise ValueError(f"{section}.{key} must be finite and positive, got bool")
    try:
        parsed = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{section}.{key} must be finite and positive") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{section}.{key} must be finite and positive, got {parsed}")
    return parsed


def episode_names(ranges: Any) -> list[str]:
    """Expand legacy ``dataset.episode_ranges`` when ``split_config`` is absent."""
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("dataset.episode_ranges must be a non-empty list")
    names: list[str] = []
    selected: set[int] = set()
    for value in ranges:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Episode range must be [first, last]; got {value!r}")
        if any(isinstance(item, bool) for item in value):
            raise ValueError(f"Episode range must contain integers; got {value!r}")
        first, last = map(int, value)
        if first < 0 or last < first:
            raise ValueError(f"Invalid episode range: {value!r}")
        for index in range(first, last + 1):
            if index in selected:
                raise ValueError(f"Episode {index} appears in multiple ranges")
            selected.add(index)
            names.append(f"episode_{index:06d}")
    return names


def resolve_pretrained_model(path: str | Path) -> Path:
    """Resolve either a checkpoint root or its nested ``pretrained_model`` directory."""
    candidate = Path(path).expanduser().resolve()
    for directory in (candidate, candidate / "pretrained_model"):
        if directory.is_dir() and any(
            (directory / filename).is_file() for filename in WEIGHT_FILES
        ):
            return directory
    raise FileNotFoundError(
        f"No local pretrained Diffusion Policy weights found under {candidate}"
    )


def _stats_vector(stats: dict[str, Any], feature: str, field: str) -> Tensor:
    try:
        raw = stats[feature][field]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing statistics: {feature}.{field}") from exc
    tensor = torch.as_tensor(raw, dtype=torch.float32).reshape(-1)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite statistics: {feature}.{field}")
    return tensor


def load_dataset_stats(dataset_root: Path) -> dict[str, Any]:
    """Load ``meta/stats.json`` and verify 12-D state and 6-D action dimensions."""
    path = dataset_root / "meta" / "stats.json"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset statistics not found: {path}")
    stats = json.loads(path.read_text(encoding="utf-8"))
    if _stats_vector(stats, "observation.state", "mean").numel() != 12:
        raise ValueError("Force dreaming requires 12-D observation.state statistics")
    if _stats_vector(stats, "action", "mean").numel() != 6:
        raise ValueError("Force dreaming requires 6-D action statistics")
    return stats


def load_force_statistics(dataset_root: Path) -> tuple[Tensor, Tensor]:
    """Load training-set wrench ``(mean, std)`` from ``observation.state[-6:]``."""
    stats = load_dataset_stats(dataset_root)
    mean = _stats_vector(stats, "observation.state", "mean")
    std = _stats_vector(stats, "observation.state", "std")
    return mean[-6:], std[-6:].clamp_min(1.0e-6)


def force_normalization_record(stats: dict[str, Any], dataset_root: Path) -> dict[str, Any]:
    """Create the provenance-tracked wrench normalization record saved per checkpoint."""
    source = dataset_root / "meta" / "stats.json"
    mean = _stats_vector(stats, "observation.state", "mean")[-6:]
    std = _stats_vector(stats, "observation.state", "std")[-6:].clamp_min(1.0e-6)
    return {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "feature": "observation.state[-6:]",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "units": ["N", "N", "N", "Nm", "Nm", "Nm"],
    }


def _lookup_norm_mode(policy_config: Any, feature_role: str) -> str | None:
    """Resolve LeRobot normalization mode (``MIN_MAX`` / ``MEAN_STD`` / ``IDENTITY``)."""
    mapping = getattr(policy_config, "normalization_mapping", None)
    if not isinstance(mapping, dict):
        return None
    target = feature_role.upper()
    for key, mode in mapping.items():
        key_name = str(getattr(key, "value", key)).upper()
        if key_name == target or key_name.endswith(f".{target}"):
            return str(getattr(mode, "value", mode)).upper()
    return None


def verify_processor_statistics(
    policy_config: Any,
    raw_batch: dict[str, Any],
    processed_batch: dict[str, Any],
    stats: dict[str, Any],
    device: torch.device,
) -> None:
    """Verify the loaded Diffusion preprocessor agrees with training ``meta/stats.json``.

    Supports both ``MIN_MAX`` (LeRobot Diffusion default, mapping to ``[-1, 1]``)
    and ``MEAN_STD`` without assuming private processor safetensor keys.
    """
    for feature, role, expected_dim in (
        ("observation.state", "STATE", 12),
        ("action", "ACTION", 6),
    ):
        if feature not in raw_batch or feature not in processed_batch:
            raise KeyError(f"Processor omitted required feature '{feature}'")

        raw_tensor = raw_batch[feature].to(device).float()
        actual = processed_batch[feature].to(device).float()
        if raw_tensor.shape != actual.shape or actual.shape[-1] != expected_dim:
            raise ValueError(
                f"Unexpected shape for '{feature}': raw={tuple(raw_tensor.shape)}, "
                f"processed={tuple(actual.shape)}"
            )
        if not torch.isfinite(actual).all():
            raise FloatingPointError(f"Processor produced non-finite values for '{feature}'")

        mode = _lookup_norm_mode(policy_config, role)
        if mode == "MEAN_STD":
            mean = _stats_vector(stats, feature, "mean").to(device)
            std = _stats_vector(stats, feature, "std").clamp_min(1.0e-8).to(device)
            expected = (raw_tensor - mean) / std
            if not torch.allclose(expected, actual, atol=1e-3, rtol=1e-3):
                max_diff = float((expected - actual).abs().max())
                raise ValueError(
                    f"Checkpoint preprocessor disagrees with training stats for {feature} "
                    f"(MEAN_STD max_diff={max_diff:.6g})"
                )
        elif mode == "MIN_MAX":
            min_v = _stats_vector(stats, feature, "min").to(device)
            max_v = _stats_vector(stats, feature, "max").to(device)
            span = max_v - min_v
            non_degenerate = span > 1.0e-6
            if non_degenerate.any():
                expected = 2.0 * (raw_tensor - min_v) / span.clamp_min(1.0e-8) - 1.0
                if not torch.allclose(
                    expected[..., non_degenerate],
                    actual[..., non_degenerate],
                    atol=1e-3,
                    rtol=1e-3,
                ):
                    max_diff = float(
                        (expected[..., non_degenerate] - actual[..., non_degenerate])
                        .abs()
                        .max()
                    )
                    raise ValueError(
                        f"Checkpoint preprocessor disagrees with training stats for {feature} "
                        f"(MIN_MAX max_diff={max_diff:.6g})"
                    )


def _validate_policy_against_config(
    policy: Any,
    model_cfg: dict[str, Any],
    horizon: int,
    image_info: dict[str, Any],
) -> None:
    """Ensure the loaded force-conditioned Diffusion checkpoint matches YAML settings."""
    assert_shared_diffusion_encoder(policy)
    cfg = policy.config

    if set(cfg.image_features) != set(image_info["image_features"]):
        raise ValueError(
            f"Pretrained policy image keys {sorted(cfg.image_features)} differ from "
            f"dataset image keys {image_info['image_features']}"
        )
    if int(cfg.horizon) != horizon:
        raise ValueError(
            f"model.horizon={horizon} does not match checkpoint horizon={cfg.horizon}"
        )
    if "n_obs_steps" in model_cfg:
        expected_obs = positive_int(model_cfg, "n_obs_steps", "model")
        if int(cfg.n_obs_steps) != expected_obs:
            raise ValueError(
                f"model.n_obs_steps={expected_obs} does not match checkpoint "
                f"n_obs_steps={cfg.n_obs_steps}"
            )
    if "n_action_steps" in model_cfg:
        expected_act = positive_int(model_cfg, "n_action_steps", "model")
        if int(cfg.n_action_steps) != expected_act:
            raise ValueError(
                f"model.n_action_steps={expected_act} does not match checkpoint "
                f"n_action_steps={cfg.n_action_steps}"
            )
    if "noise_scheduler_type" in model_cfg:
        expected_sched = str(model_cfg["noise_scheduler_type"]).strip().upper()
        actual_sched = str(getattr(cfg, "noise_scheduler_type", "")).strip().upper()
        if actual_sched and actual_sched != expected_sched:
            raise ValueError(
                f"model.noise_scheduler_type={expected_sched} does not match "
                f"checkpoint noise_scheduler_type={actual_sched}"
            )
    if "down_dims" in model_cfg:
        expected_dims = tuple(int(dim) for dim in model_cfg["down_dims"])
        actual_dims = tuple(int(dim) for dim in getattr(cfg, "down_dims", ()))
        if actual_dims and actual_dims != expected_dims:
            raise ValueError(
                f"model.down_dims={list(expected_dims)} does not match "
                f"checkpoint down_dims={list(actual_dims)}"
            )


def seed_everything(seed: int) -> None:
    if isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a nonnegative integer, got {seed!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_precision(
    training_cfg: dict[str, Any],
    override: str | None,
    device: torch.device,
) -> Precision:
    """Default to fp32 (preserving original Diffusion precision) unless configured."""
    requested = str(override or training_cfg.get("precision", "fp32")).strip().lower()
    if requested not in ("fp32", "bf16", "fp16"):
        raise ValueError(f"precision must be fp32, bf16, or fp16, got {requested!r}")
    if device.type != "cuda":
        return "fp32"
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        print("[diffusion_pkg] BF16 unsupported on this GPU; falling back to FP32", flush=True)
        return "fp32"
    return requested  # type: ignore[return-value]


def autocast_settings(
    precision: Precision,
    device: torch.device,
) -> tuple[bool, torch.dtype]:
    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32
    return True, torch.bfloat16 if precision == "bf16" else torch.float16


def resolve_output(output_root: Any, lambda_force: float, seed: int) -> Path:
    root = Path(output_root).expanduser().resolve()
    output = root / f"lambda_{lambda_force:g}" / f"seed_{seed}"
    if seed < 0 or root not in output.parents or output.name != f"seed_{seed}":
        raise ValueError(f"Unsafe output path: {output}")
    return output


def prepare_output(output: Path, overwrite: bool, dry_run: bool) -> None:
    if output.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked output: {output}")
    if not output.exists():
        if not dry_run:
            output.mkdir(parents=True, exist_ok=False)
        return
    if dry_run:
        print(f"Dry run: preserving existing output {output}", flush=True)
        return
    if not overwrite:
        raise FileExistsError(f"Output exists: {output}; pass --overwrite")
    shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def nonfinite_gradient_names(model: torch.nn.Module) -> list[str]:
    return [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]


def save_checkpoint(
    *,
    output: Path,
    step: int,
    model: ForceDreamingDiffusion,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    preprocessor: Any,
    postprocessor: Any,
    force_normalization: dict[str, Any],
    metadata: dict[str, Any],
) -> Path:
    """Persist deployable Diffusion weights, processors, force head, and F/T stats."""
    checkpoint = output / "checkpoints" / f"{step:06d}"
    checkpoint.mkdir(parents=True, exist_ok=False)
    pretrained_model = checkpoint / "pretrained_model"

    # LeRobot's processor factory expects policy_preprocessor.json and
    # policy_postprocessor.json beside the policy weights.
    model.policy.save_pretrained(pretrained_model)
    preprocessor.save_pretrained(pretrained_model)
    postprocessor.save_pretrained(pretrained_model)

    write_json(checkpoint / "force_normalization.json", force_normalization)
    torch.save(model.force_head.state_dict(), checkpoint / "force_dream_head.pt")
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    torch.save(scaler.state_dict(), checkpoint / "grad_scaler.pt")
    write_json(checkpoint / "manifest.json", {"step": step, **metadata})

    required = (
        pretrained_model / "policy_preprocessor.json",
        pretrained_model / "policy_postprocessor.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Checkpoint processor artifacts were not created: " + ", ".join(missing)
        )

    atomic_symlink(output / "checkpoints" / "last", checkpoint.name)
    return checkpoint


def _resolve_episode_names(
    dataset_cfg: dict[str, Any],
    dataset_root: Path,
) -> list[str]:
    """Use Touch split manifest (with augmented lineage verification) when configured."""
    if dataset_cfg.get("split_config"):
        from touch_pkg.split_resolver import resolve, verify_lerobot_order

        names = resolve({"dataset": dataset_cfg}, split="train", require_prepared=True)
        return verify_lerobot_order(names, dataset_root)
    return episode_names(dataset_cfg["episode_ranges"])


def train(
    config_path: str,
    seed: int,
    lambda_force_override: float | None,
    max_steps: int | None,
    overwrite: bool,
    dry_run: bool,
    precision_override: str | None = None,
) -> None:
    """Run Force-Dreaming Diffusion Policy training for one ``(lambda_force, seed)`` run."""
    if isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a nonnegative integer, got {seed!r}")

    config = load_yaml(config_path)
    dataset_cfg = require_mapping(config, "dataset")
    model_cfg = require_mapping(config, "model")
    training_cfg = require_mapping(config, "training")

    lambda_force = float(
        model_cfg["lambda_force"]
        if lambda_force_override is None
        else lambda_force_override
    )
    if lambda_force not in ALLOWED_FORCE_WEIGHTS:
        raise ValueError(
            f"lambda_force must be one of {ALLOWED_FORCE_WEIGHTS}, got {lambda_force}"
        )

    steps = (
        int(max_steps)
        if max_steps is not None
        else positive_int(training_cfg, "steps", "training")
    )
    if isinstance(steps, bool) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")

    horizon = positive_int(model_cfg, "horizon", "model")
    fps = positive_float(dataset_cfg, "fps", "dataset")
    batch_size = positive_int(training_cfg, "batch_size", "training")
    learning_rate = positive_float(training_cfg, "learning_rate", "training")
    max_grad_norm = positive_float(training_cfg, "max_grad_norm", "training")
    log_every = positive_int(training_cfg, "log_every_steps", "training")
    checkpoint_every = positive_int(training_cfg, "checkpoint_every_steps", "training")
    best_window = positive_int(
        {"best_window_steps": training_cfg.get("best_window_steps", 100)},
        "best_window_steps",
        "training",
    )

    weight_decay = float(training_cfg.get("weight_decay", 1.0e-4))
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(f"training.weight_decay must be finite and >= 0, got {weight_decay}")

    workers = int(training_cfg.get("num_workers", 4))
    if isinstance(training_cfg.get("num_workers", 4), bool) or workers < 0:
        raise ValueError(f"training.num_workers must be a nonnegative int, got {workers!r}")

    if model_cfg.get("shared_image_encoder", True) is not True:
        raise ValueError("model.shared_image_encoder must be true")

    # Validate dataset, statistics, image streams, and episode splits BEFORE touching outputs.
    dataset_root = Path(dataset_cfg["root"]).expanduser().resolve()
    prepared_root = Path(dataset_cfg["prepared_root"]).expanduser().resolve()
    initial_policy = resolve_pretrained_model(model_cfg["initial_policy"])

    image_mode = resolve_image_mode(dataset_cfg)
    image_info = validate_dataset_images(
        dataset_root, expected_mode=image_mode, shared_encoder=True
    )
    stats = load_dataset_stats(dataset_root)
    force_normalization = force_normalization_record(stats, dataset_root)
    resolved_episodes = _resolve_episode_names(dataset_cfg, dataset_root)

    device = torch.device(str(training_cfg.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is false")

    precision = resolve_precision(training_cfg, precision_override, device)
    amp_enabled, amp_dtype = autocast_settings(precision, device)
    output = resolve_output(training_cfg["output_root"], lambda_force, seed)

    resolved = {
        "config": str(Path(config_path).expanduser().resolve()),
        "dataset_root": str(dataset_root),
        "prepared_root": str(prepared_root),
        "initial_policy": str(initial_policy),
        "lambda_force": lambda_force,
        "horizon": horizon,
        "steps": steps,
        "seed": seed,
        "precision": precision,
        "image_mode": image_mode,
        "image_features": image_info["image_features"],
        "episode_count": len(resolved_episodes),
        "best_window_steps": best_window,
        "output": str(output),
        "device": str(device),
    }
    print(json.dumps(resolved, indent=2), flush=True)

    prepare_output(output, overwrite, dry_run)
    if dry_run:
        return

    seed_everything(seed)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = DiffusionPolicy.from_pretrained(initial_policy).to(device)
    _validate_policy_against_config(policy, model_cfg, horizon, image_info)

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, initial_policy
    )

    delta_timestamps = {
        "action": [index / fps for index in policy.config.action_delta_indices],
        "observation.state": [
            index / fps for index in policy.config.observation_delta_indices
        ],
    }
    delta_timestamps |= {
        key: [index / fps for index in policy.config.observation_delta_indices]
        for key in policy.config.image_features
    }

    base = LeRobotDataset(
        str(dataset_cfg["repo_id"]),
        root=dataset_root,
        delta_timestamps=delta_timestamps,
    )
    dataset = ForceDreamingDataset(
        base=base,
        prepared_root=prepared_root,
        horizon=horizon,
        episode_names=resolved_episodes,
    )
    if len(dataset) < batch_size:
        raise ValueError(
            f"Dataset length ({len(dataset)}) is smaller than batch_size ({batch_size})"
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
    )

    # Materialize LazyLinear and verify preprocessor statistics on a real B=1 sample
    # BEFORE constructing AdamW so every parameter is initialized cleanly.
    ft_mean, ft_std = load_force_statistics(dataset_root)
    ft_mean = ft_mean.to(device)
    ft_std = ft_std.to(device)

    model = ForceDreamingDiffusion(policy, horizon=horizon, force_dim=6).to(device)

    probe_raw = dict(default_collate([dataset[0]]))
    probe_raw.pop("future_ft", None)
    probe_raw.pop("future_ft_is_pad", None)
    probe_snapshot = {
        "observation.state": probe_raw["observation.state"].detach().clone(),
        "action": probe_raw["action"].detach().clone(),
    }
    probe_processed = move_batch(preprocessor(probe_raw), device)
    verify_processor_statistics(
        policy.config, probe_snapshot, probe_processed, stats, device
    )
    model.ensure_initialized(probe_processed)
    print(
        "[diffusion_pkg] Diffusion processor verified against meta/stats.json "
        "and force_head materialized",
        flush=True,
    )

    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(precision == "fp16" and device.type == "cuda")
    )
    best_tracker = BestDreamingDiffusionCheckpoint(output, window=best_window)

    wandb_run = None
    if bool(training_cfg.get("wandb", False)):
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "training.wandb=true requires wandb to be installed"
            ) from exc
        wandb_run = wandb.init(
            project=str(
                training_cfg.get("wandb_project", "ur5e-force-dreaming-diffusion")
            ),
            name=f"lambda_{lambda_force:g}_seed_{seed}",
            dir=str(output),
            config={**resolved, "wandb": True},
        )

    iterator = iter(loader)
    consecutive_fp16_overflows = 0

    try:
        for step in range(1, steps + 1):
            try:
                raw_batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw_batch = next(iterator)

            raw = dict(raw_batch)
            future_ft = raw.pop("future_ft").to(device, non_blocking=True).float()
            future_pad = raw.pop("future_ft_is_pad").to(device, non_blocking=True).bool()

            # 1. Diffusion preprocessor normalizes state/action/images.
            batch = move_batch(preprocessor(raw), device)

            # 2. Auxiliary future wrench targets use training-set MEAN_STD stats;
            #    re-zero padded entries after standardization for clean numerics.
            future_ft = (future_ft - ft_mean) / ft_std
            future_ft = future_ft.masked_fill(future_pad.unsqueeze(-1), 0.0)
            if not torch.isfinite(future_ft).all():
                raise FloatingPointError(
                    f"Non-finite normalized future F/T at step {step}"
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                loss, parts, _ = model(batch, future_ft, future_pad, lambda_force)

            if not all(
                bool(torch.isfinite(tensor).all())
                for tensor in (
                    loss,
                    parts["diffusion"],
                    parts["force"],
                    parts["weighted_force"],
                    parts["R_F"],
                )
            ):
                raise FloatingPointError(f"Non-finite loss at step {step}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            bad_grads = nonfinite_gradient_names(model)
            if bad_grads:
                if scaler.is_enabled():
                    consecutive_fp16_overflows += 1
                    if consecutive_fp16_overflows > MAX_CONSECUTIVE_FP16_OVERFLOWS:
                        raise FloatingPointError(
                            f"Persistent FP16 gradient overflow at step {step}: "
                            f"{bad_grads[:20]}"
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    continue
                raise FloatingPointError(
                    f"Non-finite gradients at step {step}; first parameters: {bad_grads[:20]}"
                )

            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_grad_norm
            )
            if not bool(torch.isfinite(gradient_norm)):
                if scaler.is_enabled():
                    consecutive_fp16_overflows += 1
                    if consecutive_fp16_overflows > MAX_CONSECUTIVE_FP16_OVERFLOWS:
                        raise FloatingPointError(
                            f"Persistent FP16 non-finite grad_norm at step {step}"
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    continue
                raise FloatingPointError(f"Non-finite gradient norm at step {step}")

            consecutive_fp16_overflows = 0
            scaler.step(optimizer)
            scaler.update()

            # Track primary diffusion loss for best checkpoint selection.
            best_tracker.observe(float(parts["diffusion"].item()))

            if step == 1 or step % log_every == 0 or step == steps:
                valid_elements = int(parts["valid_force_elements"].item())
                print(
                    f"step={step} total={loss.item():.6f} "
                    f"diffusion={parts['diffusion'].item():.6f} "
                    f"force={parts['force'].item():.6f} "
                    f"weighted_force={parts['weighted_force'].item():.6f} "
                    f"R_F={parts['R_F'].item():.6f} "
                    f"lambda_force={lambda_force:g} precision={precision} "
                    f"grad_norm={float(gradient_norm):.6f} "
                    f"valid_force_elements={valid_elements}",
                    flush=True,
                )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "loss/total": float(loss.detach().item()),
                            "loss/diffusion": float(parts["diffusion"].item()),
                            "loss/force": float(parts["force"].item()),
                            "loss/weighted_force": float(parts["weighted_force"].item()),
                            "loss/R_F": float(parts["R_F"].item()),
                            "train/grad_norm": float(gradient_norm),
                            "train/lambda_force": lambda_force,
                            "train/valid_force_elements": valid_elements,
                        },
                        step=step,
                    )

            if step == steps or step % checkpoint_every == 0:
                checkpoint = save_checkpoint(
                    output=output,
                    step=step,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    force_normalization=force_normalization,
                    metadata=resolved,
                )
                print(f"Saved checkpoint: {checkpoint}", flush=True)
                if best_tracker.consider(step) and wandb_run is not None:
                    wandb_run.summary["best_step"] = best_tracker.step
                    wandb_run.summary["best_train_diffusion_loss"] = best_tracker.best
    finally:
        model.close()
        if wandb_run is not None:
            wandb_run.finish()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Force-Dreaming Diffusion Policy fine-tuning."""
    parser = argparse.ArgumentParser(
        prog="diffusion_runner dream-train",
        description="Fine-tune Force-Conditioned Diffusion Policy with auxiliary wrench dreaming",
    )
    parser.add_argument(
        "--config", required=True, help="Path to train_force_dreaming_diffusion.yaml"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lambda-force", type=float, choices=ALLOWED_FORCE_WEIGHTS)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    train(
        config_path=args.config,
        seed=args.seed,
        lambda_force_override=args.lambda_force,
        max_steps=args.max_steps,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        precision_override=args.precision,
    )


if __name__ == "__main__":
    main()