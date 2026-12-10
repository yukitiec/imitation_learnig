from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from .force_dreaming_dataset import ForceDreamingDataset
from .force_dreaming_model import ForceDreamingACT


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("configuration must be a mapping")
    return value


def episode_names(ranges: list[list[int]]) -> list[str]:
    names = []
    for first, last in ranges:
        names.extend(f"episode_{index:06d}" for index in range(int(first), int(last) + 1))
    return names


def stats_vector(stats: dict, feature: str, field: str) -> torch.Tensor:
    value = stats[feature][field]
    return torch.as_tensor(value, dtype=torch.float32).reshape(-1)


def load_stats(root: Path) -> dict:
    path = root / "meta" / "stats.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_batch(batch: dict, stats: dict, device: torch.device) -> tuple[dict, torch.Tensor, torch.Tensor]:
    result = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            result[key] = value.to(device, non_blocking=True)
        else:
            result[key] = value

    state_mean = stats_vector(stats, "observation.state", "mean").to(device)
    state_std = stats_vector(stats, "observation.state", "std").clamp_min(1e-6).to(device)
    action_mean = stats_vector(stats, "action", "mean").to(device)
    action_std = stats_vector(stats, "action", "std").clamp_min(1e-6).to(device)
    result["observation.state"] = (result["observation.state"] - state_mean) / state_std
    result["action"] = (result["action"] - action_mean) / action_std

    # F/T occupies the last six dimensions of observation.state, so use exactly
    # the same LeRobot statistics as the current-force input.
    ft_mean, ft_std = state_mean[-6:], state_std[-6:]
    future_ft = (result.pop("future_ft") - ft_mean) / ft_std
    future_pad = result.pop("future_ft_is_pad").bool()
    return result, future_ft, future_pad


def save_checkpoint(output: Path, model: ForceDreamingACT, optimizer, step: int, config: dict) -> None:
    checkpoint = output / "checkpoints" / f"{step:06d}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.act_policy.save_pretrained(checkpoint / "pretrained_model")
    torch.save(model.force_head.state_dict(), checkpoint / "force_dream_head.pt")
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    (checkpoint / "force_dreaming.json").write_text(json.dumps({"step": step, **config}, indent=2) + "\n")


def train(config_path: str, seed: int, max_steps: int | None, overwrite: bool) -> None:
    config = load_yaml(config_path)
    dataset_cfg, model_cfg, training = config["dataset"], config["model"], config["training"]
    steps = int(max_steps if max_steps is not None else training["steps"])
    lambda_force = float(model_cfg["lambda_force"])
    if lambda_force not in (0.01, 0.05, 0.1):
        raise ValueError("model.lambda_force must be one of 0.01, 0.05, 0.1")
    horizon = int(model_cfg["horizon"])
    output = Path(training["output_root"]) / f"lambda_{lambda_force:g}" / f"seed_{seed}"
    if output.exists():
        if not overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(training.get("device", "cuda"))
    root = Path(dataset_cfg["root"])
    dataset = ForceDreamingDataset(
        dataset_cfg["repo_id"], root, dataset_cfg["prepared_root"], horizon,
        float(dataset_cfg["fps"]), episode_names(dataset_cfg["episode_ranges"]),
    )
    loader = DataLoader(
        dataset, batch_size=int(training["batch_size"]), shuffle=True,
        num_workers=int(training.get("num_workers", 4)), pin_memory=device.type == "cuda",
        drop_last=True,
    )
    stats = load_stats(root)

    from lerobot.policies.act.modeling_act import ACTPolicy
    policy = ACTPolicy.from_pretrained(model_cfg["initial_policy"])
    model = ForceDreamingACT(policy).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(training["learning_rate"]),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    use_amp = bool(training.get("use_amp", True)) and device.type == "cuda"
    iterator = iter(loader)
    for step in range(1, steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)
        batch, future_ft, future_pad = normalize_batch(batch, stats, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            losses, _ = model(batch, future_ft, future_pad, lambda_force)
        if not torch.isfinite(losses.total):
            raise FloatingPointError(f"non-finite loss at step {step}")
        losses.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(training.get("max_grad_norm", 10.0)))
        optimizer.step()
        if step == 1 or step % int(training.get("log_every_steps", 10)) == 0:
            print(
                f"step={step} total={losses.total.item():.6f} "
                f"act={losses.act.item():.6f} force={losses.force.item():.6f} "
                f"valid_force_elements={losses.valid_force_elements}", flush=True,
            )
        if step % int(training.get("checkpoint_every_steps", 5000)) == 0 or step == steps:
            save_checkpoint(output, model, optimizer, step, {"lambda_force": lambda_force, "horizon": horizon})
    model.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="touch_runner dream-train")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    train(args.config, args.seed, args.max_steps, args.overwrite)


if __name__ == "__main__":
    main()
