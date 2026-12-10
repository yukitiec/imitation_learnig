from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import load_yaml, write_json


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args(argv)
    c = load_yaml(a.config)
    d, e = c["dataset"], c["evaluation"]
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from .policy_adapter import DiffusionPolicyAdapter

    ds = LeRobotDataset(d["repo_id"], root=Path(d["root"]))
    dl = DataLoader(ds, batch_size=1, shuffle=False)
    adapter = DiffusionPolicyAdapter(e["checkpoints"], e.get("device", "cuda"))
    err = []
    latency = []
    for b in dl:
        # Evaluation uses immediate action and deterministic queue reset, mirroring ACT evaluator.
        class O:
            pass

        o = O()
        o.state = b["observation.state"][0].numpy()
        o.left_rgb = (
            b["observation.images.left"][0].permute(1, 2, 0).numpy() * 255
        ).astype(np.uint8)
        o.right_rgb = (
            b["observation.images.right"][0].permute(1, 2, 0).numpy() * 255
        ).astype(np.uint8)
        adapter.reset()
        s = time.perf_counter()
        pred, _ = adapter.predict(o)
        latency.append(time.perf_counter() - s)
        err.append(pred - b["action"][0].numpy())
    x = np.stack(err)
    write_json(
        e["output"],
        {
            "mae": np.abs(x).mean(0).tolist(),
            "rmse": np.sqrt((x * x).mean(0)).tolist(),
            "mean_latency_sec": float(np.mean(latency)),
            "samples": len(x),
        },
    )


if __name__ == "__main__":
    main()
