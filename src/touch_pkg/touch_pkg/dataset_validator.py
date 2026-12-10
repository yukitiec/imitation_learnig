from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .step7_config import load_yaml, validate_step7_config
from .force import ForceTorqueSpec, concatenate_state, process_ft

DOF = 6
Q_ROBOT_COLUMNS = tuple(f"q_robot_{index}" for index in range(DOF))
FT_COLUMNS = ("fx", "fy", "fz", "tx", "ty", "tz")
ACTION_COLUMN_CANDIDATES = (
    tuple(f"robot_qdot_cmd_{index}" for index in range(DOF)),
    tuple(f"learned_qdot_raw_{index}" for index in range(DOF)),
    tuple(f"q_gello_{index}" for index in range(DOF)),
)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV header is missing: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV contains no rows: {path}")
    return rows


def _matrix(
    rows: Sequence[dict[str, str]], columns: Sequence[str], path: Path
) -> np.ndarray:
    missing = [column for column in columns if column not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    output = np.empty((len(rows), len(columns)), dtype=np.float32)
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(columns):
            value = row.get(column, "")
            try:
                output[row_index, column_index] = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}: invalid value at CSV row {row_index + 2}, "
                    f"column {column}: {value!r}"
                ) from error
    return output


def _select_action(
    rows: Sequence[dict[str, str]], path: Path
) -> tuple[np.ndarray, tuple[str, ...]]:
    available = set(rows[0])
    rejected = []
    for columns in ACTION_COLUMN_CANDIDATES:
        if not all(column in available for column in columns):
            rejected.append(f"{columns[0]}*: missing")
            continue
        candidate = _matrix(rows, columns, path)
        if np.isfinite(candidate).any():
            return candidate, columns
        rejected.append(f"{columns[0]}*: all non-finite")
    raise ValueError(f"{path}: no usable action columns; {rejected}")


def episode_arrays(
    episode_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return aligned arrays plus original zero-based CSV row indices."""

    q_path, ft_path, action_path = (
        episode_dir / "q_robot.npy",
        episode_dir / "ft.npy",
        episode_dir / "action.npy",
    )
    npy_paths = (q_path, ft_path, action_path)
    if any(path.is_file() for path in npy_paths):
        if not all(path.is_file() for path in npy_paths):
            missing = [str(path) for path in npy_paths if not path.is_file()]
            raise FileNotFoundError(f"{episode_dir}: partial NPY episode; missing {missing}")
        q_robot = np.asarray(np.load(q_path, allow_pickle=False), dtype=np.float32)
        ft = np.asarray(np.load(ft_path, allow_pickle=False), dtype=np.float32)
        action = np.asarray(np.load(action_path, allow_pickle=False), dtype=np.float32)
        indices_path = episode_dir / "source_row_indices.npy"
        indices = (
            np.asarray(np.load(indices_path, allow_pickle=False), dtype=np.int64)
            if indices_path.is_file()
            else np.arange(len(q_robot), dtype=np.int64)
        )
        return q_robot, ft, action, indices, {
            "source": "npy",
            "rows": int(len(q_robot)),
            "retained_rows": int(len(q_robot)),
            "dropped_nonfinite_rows": 0,
            "action_columns": ["action.npy"],
        }

    csv_path = episode_dir / "data.csv"
    rows = _read_csv_rows(csv_path)
    q_robot = _matrix(rows, Q_ROBOT_COLUMNS, csv_path)
    ft = _matrix(rows, FT_COLUMNS, csv_path)
    action, action_columns = _select_action(rows, csv_path)

    retained_mask = (
        np.isfinite(q_robot).all(axis=1)
        & np.isfinite(ft).all(axis=1)
        & np.isfinite(action).all(axis=1)
    )
    retained_indices = np.flatnonzero(retained_mask).astype(np.int64)
    if len(retained_indices) == 0:
        raise ValueError(f"{csv_path}: no jointly finite q_robot/F-T/action rows")

    return (
        q_robot[retained_mask],
        ft[retained_mask],
        action[retained_mask],
        retained_indices,
        {
            "source": "data.csv",
            "rows": len(rows),
            "retained_rows": int(len(retained_indices)),
            "dropped_nonfinite_rows": int((~retained_mask).sum()),
            "action_columns": list(action_columns),
        },
    )


def validate_dataset(config_path: str, raw_root: str) -> dict[str, Any]:
    spec: ForceTorqueSpec = validate_step7_config(load_yaml(config_path))
    root = Path(raw_root).expanduser().resolve()
    episodes = sorted(path for path in root.glob("episode_*") if path.is_dir())
    if len(episodes) < 2:
        raise ValueError(f"At least two episodes are required; found {len(episodes)}")

    reports = []
    dimensions = None
    for episode_dir in episodes:
        q_robot, raw_ft, action, source_indices, metadata = episode_arrays(episode_dir)
        calibrated_ft, bias = process_ft(raw_ft, spec)
        state = concatenate_state(q_robot, calibrated_ft)
        current = (state.shape[1], action.shape[1])
        dimensions = current if dimensions is None else dimensions
        if current != dimensions or not (len(state) == len(action) == len(source_indices)):
            raise ValueError(f"{episode_dir}: inconsistent aligned dimensions")
        reports.append(
            {
                "episode": episode_dir.name,
                "frames": len(state),
                "state_dim": current[0],
                "action_dim": current[1],
                "first_source_row_index": int(source_indices[0]),
                "last_source_row_index": int(source_indices[-1]),
                "ft_bias": bias.tolist(),
                "ft_calibrated_mean": calibrated_ft.mean(axis=0).tolist(),
                "ft_calibrated_std": calibrated_ft.std(axis=0).tolist(),
                **metadata,
            }
        )

    assert dimensions is not None
    return {
        "raw_root": str(root),
        "episodes": len(reports),
        "state_dim": dimensions[0],
        "action_dim": dimensions[1],
        "normalization": {
            "offline_standardization_applied": False,
            "owner": "LeRobot ACT",
            "mode": "MEAN_STD",
        },
        "items": reports,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    report = validate_dataset(args.config, args.raw_root)
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        path = Path(args.report).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
