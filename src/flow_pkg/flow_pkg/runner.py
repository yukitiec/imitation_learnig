"""Flow training and deterministic-noise evaluation with model-owned MEAN_STD."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from .model import FlowConfig, FlowPolicy
from .statistics import fit_training_stats, write_stats
from .data import FlowDataset


def read_config(path):
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return config


def dataset_from_config(cfg, model_config):
    data = cfg["dataset"]
    return FlowDataset(data["repo_id"], data["root"], model_config, int(data.get("fps", 60)))


def train(args):
    cfg = read_config(args.config)
    config = FlowConfig(**cfg["policy"])
    torch.manual_seed(args.seed)
    dataset = dataset_from_config(cfg, config)
    if len(dataset) == 0:
        raise ValueError("Training dataset is empty")
    root = Path(cfg["output"]["directory"]) / f"seed_{args.seed}"
    if root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{root} already exists; use --overwrite")
        shutil.rmtree(root)
    root.mkdir(parents=True)
    model = FlowPolicy(config)
    stats = fit_training_stats(model, dataset)
    write_stats(root / "training_normalization_stats.json", stats)
    device = torch.device(cfg["training"].get("device", "cuda"))
    model = model.to(device).train()
    loader = DataLoader(dataset, batch_size=int(cfg["training"].get("batch_size", 16)),
                        shuffle=True, num_workers=int(cfg["training"].get("num_workers", 2)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"].get("lr", 1e-4)))
    steps = int(args.max_steps or cfg["training"]["steps"])
    checkpoint_every = int(cfg["training"].get("checkpoint_every_steps", 5000))
    iterator = iter(loader)
    for step in range(1, steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        inputs = [batch[key].to(device) for key in ("state", "left", "right", "action")]
        ft = batch["future_ft"].to(device) if config.force_dreaming else None
        optimizer.zero_grad(set_to_none=True)
        total, flow, force = model(*inputs, future_ft=ft,
                                    force_weight=float(cfg["training"].get("lambda_force", 0.05)),
                                    action_mask=batch.get("action_valid", None).to(device)
                                    if "action_valid" in batch else None,
                                    force_mask=batch.get("force_valid", None).to(device)
                                    if "force_valid" in batch else None)
        if not torch.isfinite(total):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"step={step} flow={flow.item():.6f} force={force.item():.6f}", flush=True)
        if step == steps or step % checkpoint_every == 0:
            model.save(root / "checkpoints" / f"{step:06d}" / "pretrained_model")
            model.save(root / "checkpoints" / "last" / "pretrained_model")
    print(f"Completed {steps} steps; output={root}")


def evaluate(args):
    cfg = read_config(args.config)
    settings = cfg["evaluation"]
    device = torch.device(settings.get("device", "cuda"))
    models = [FlowPolicy.load(path, device) for path in settings["checkpoints"]]
    if any(model.config != models[0].config for model in models):
        raise ValueError("Evaluation ensemble model configurations differ")
    dataset = dataset_from_config(cfg, models[0].config)
    loader = DataLoader(dataset, batch_size=int(settings.get("batch_size", 1)), shuffle=False)
    seeds = list(settings.get("noise_seeds", [0, 1, 2, 3, 4]))
    errors, diversity, latencies = [], [], []
    for batch_index, batch in enumerate(loader):
        if batch_index >= int(settings.get("max_batches", 100)):
            break
        state, left, right, action = (batch[key].to(device) for key in ("state", "left", "right", "action"))
        samples = []
        for model in models:
            for seed in seeds:
                generator = torch.Generator(device=device).manual_seed(int(seed) + 100003 * batch_index)
                noise = torch.randn(action.shape, device=device, generator=generator)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                started = time.perf_counter()
                prediction = model.sample(state, left, right, noise=noise)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies.append((time.perf_counter() - started) * 1000)
                samples.append(prediction.cpu().numpy())
        predicted = np.stack(samples)
        target = action.cpu().numpy()
        errors.append(np.abs(predicted - target).mean(axis=(1, 2, 3)))
        diversity.append(predicted.std(axis=0).mean())
    if not errors:
        raise RuntimeError("No evaluation samples")
    values = np.stack(errors)
    report = {"mean_action_mae": float(values.mean()),
              "best_of_k_mae": float(values.min(axis=1).mean()),
              "sample_std_mean": float(np.mean(diversity)),
              "mean_latency_ms": float(np.mean(latencies)),
              "p99_latency_ms": float(np.percentile(latencies, 99)),
              "noise_seeds": seeds, "batches": len(errors)}
    output = Path(settings["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="flow_runner")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "train":
            command.add_argument("--seed", type=int, default=0)
            command.add_argument("--max-steps", type=int)
            command.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    {"train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
