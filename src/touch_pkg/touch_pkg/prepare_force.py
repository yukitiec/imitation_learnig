from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .step7_config import load_yaml, validate_step7_config
from .dataset_validator import episode_arrays
from .force import concatenate_state, process_ft


def prepare(
    config_path: str, raw_root: str, output_root: str, overwrite: bool = False
) -> None:
    spec = validate_step7_config(load_yaml(config_path))
    root = Path(raw_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    episodes = sorted(path for path in root.glob("episode_*") if path.is_dir())
    if len(episodes) < 2:
        raise ValueError("At least two episodes are required")

    items = []
    for episode_dir in episodes:
        q_robot, raw_ft, action, source_row_indices, metadata = episode_arrays(episode_dir)
        calibrated_ft, bias = process_ft(raw_ft, spec)
        state = concatenate_state(q_robot, calibrated_ft)
        if not (len(state) == len(action) == len(source_row_indices)):
            raise ValueError(f"{episode_dir}: aligned array lengths differ")

        target = output / f"{episode_dir.name}.npz"
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} exists; pass --overwrite")
        np.savez_compressed(
            target,
            observation_state=state.astype(np.float32),
            observation_q_robot=q_robot.astype(np.float32),
            observation_ft=calibrated_ft.astype(np.float32),
            action=action.astype(np.float32),
            ft_bias=bias.astype(np.float32),
            source_row_indices=source_row_indices.astype(np.int64),
        )
        items.append(
            {
                "episode": episode_dir.name,
                "frames": len(state),
                "source_row_indices_first": int(source_row_indices[0]),
                "source_row_indices_last": int(source_row_indices[-1]),
                "ft_bias": bias.tolist(),
                **metadata,
            }
        )

    manifest = {
        "schema_version": 4,
        "phase": 4,
        "step": 7,
        "normalization": {
            "offline_standardization_applied": False,
            "owner": "LeRobot ACT",
            "mode": "MEAN_STD",
        },
        "alignment": {
            "index_name": "source_row_indices",
            "index_base": 0,
            "meaning": "Original zero-based data.csv data-row index before filtering",
        },
        "episodes": items,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    prepare(args.config, args.raw_root, args.output_root, args.overwrite)


if __name__ == "__main__":
    main()
