"""Prepare aligned 12-D force-conditioned states and velocity action labels.

For every raw episode under ``raw_root``:
  1. Validates timestamps, joint angles (q_robot), F/T measurements, and derives
     zero-phase low-pass filtered, clipped joint velocity targets (rad/s) via
     ``dataset_validator.episode_arrays``.
  2. Calibrates, clips, and optionally EMA-filters the 6-D wrench via ``force.process_ft``.
  3. Concatenates ``[q_robot (6), calibrated_ft (6)] -> observation_state (12)``
     in physical units (LeRobot ACT owns MEAN_STD normalization downstream).
  4. Saves ``<episode_name>.npz`` plus a provenance ``manifest.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .dataset_validator import action_settings, episode_arrays
from .force import concatenate_state, process_ft
from .step7_config import load_yaml, validate_step7_config


def prepare(
    config_path: str,
    raw_root: str,
    output_root: str,
    overwrite: bool = False,
) -> None:
    """Validate raw episodes and write aligned 12-D force-conditioned ``.npz`` archives."""
    document = load_yaml(config_path)
    ft_spec = validate_step7_config(document)
    action_source, lowpass_hz, action_limits = action_settings(document)

    minimum_episodes = int(document.get("dataset", {}).get("minimum_episodes", 2))
    if minimum_episodes < 1:
        raise ValueError(f"dataset.minimum_episodes must be >= 1, got {minimum_episodes}")

    root = Path(raw_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {root}")

    episodes = sorted(path for path in root.glob("episode_*") if path.is_dir())
    if len(episodes) < minimum_episodes:
        raise ValueError(
            f"At least {minimum_episodes} episodes are required under {root}, "
            f"found {len(episodes)}"
        )

    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Check overwrite permissions up front before writing partial results.
    if not overwrite:
        existing = [
            output / f"{directory.name}.npz"
            for directory in episodes
            if (output / f"{directory.name}.npz").exists()
        ]
        if existing:
            raise FileExistsError(
                f"{existing[0]} already exists (and {len(existing) - 1} more); pass --overwrite"
            )

    manifest_items: list[dict[str, Any]] = []
    for directory in episodes:
        robot_q, raw_ft, action, row_indices, metadata = episode_arrays(
            directory,
            action_source=action_source,
            action_lowpass_hz=lowpass_hz,
            action_abs_limits=action_limits,
        )
        calibrated_ft, ft_bias = process_ft(raw_ft, ft_spec)
        state_12d = concatenate_state(robot_q, calibrated_ft)

        if len(state_12d) != len(action) or len(row_indices) != len(action):
            raise ValueError(
                f"{directory.name}: alignment mismatch "
                f"(state={len(state_12d)}, action={len(action)}, indices={len(row_indices)})"
            )

        target_npz = output / f"{directory.name}.npz"
        np.savez_compressed(
            target_npz,
            observation_state=state_12d.astype(np.float32),
            observation_q_robot=robot_q.astype(np.float32),
            observation_ft=calibrated_ft.astype(np.float32),
            action=action.astype(np.float32),
            ft_bias=ft_bias.astype(np.float32),
            source_row_indices=row_indices.astype(np.int64),
        )
        manifest_items.append(
            {
                "episode": directory.name,
                "frames": len(state_12d),
                "source_row_indices_first": int(row_indices[0]),
                "source_row_indices_last": int(row_indices[-1]),
                "ft_bias": ft_bias.tolist(),
                **metadata,
            }
        )

    manifest = {
        "schema_version": 5,
        "phase": 4,
        "step": 7,
        "action_source": action_source,
        "action_lowpass_hz": lowpass_hz,
        "action_units": "rad/s",
        "normalization": {
            "offline_standardization_applied": False,
            "owner": "LeRobot ACT",
            "mode": "MEAN_STD",
        },
        "alignment": {
            "index_name": "source_row_indices",
            "index_base": 0,
            "meaning": "zero-based local raw data.csv row index before F/T filtering",
        },
        "episodes": manifest_items,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[prepare_force] Prepared {len(manifest_items)} episodes into {output}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for force-conditioned episode preparation."""
    parser = argparse.ArgumentParser(
        prog="touch_runner prepare",
        description="Prepare aligned 12-D force-conditioned states and velocity actions",
    )
    parser.add_argument("--config", required=True, help="Path to step7_force_act.yaml")
    parser.add_argument("--raw-root", required=True, help="Directory containing raw episode_* folders")
    parser.add_argument("--output-root", required=True, help="Directory to write prepared .npz files")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .npz files")
    args = parser.parse_args(argv)
    prepare(args.config, args.raw_root, args.output_root, args.overwrite)


if __name__ == "__main__":
    main()