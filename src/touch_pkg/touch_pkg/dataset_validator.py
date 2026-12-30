"""Touch Step 7 data validation with explicit velocity-label provenance.

Preprocessing contract:
  * Proprioception: ``q_robot`` (6-D joint angles in rad) read directly from
    ``data.csv`` so legacy ``.npy`` files (e.g., position-valued actions) can
    never silently override labels.
  * Action targets: joint velocities (rad/s) differentiated from ``q_gello`` or
    ``q_robot`` over the complete episode timeline using ``act_pkg.common``
    (angle-wrapped finite differences + 4th-order zero-phase Butterworth filter
    + symmetric per-joint velocity clipping) BEFORE filtering any non-finite
    robot/F-T rows, preventing time compression.
  * Wrench (F/T): bias-calibrated, clipped, and optionally EMA-filtered in
    physical units (N, N*m); LeRobot ACT owns ``MEAN_STD`` normalization.
  * Images / DIS optical flow: generated downstream by ``touch_pkg.dataset_converter``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from act_pkg.common import finite_difference, lowpass_zero_phase

from .force import ForceTorqueSpec, concatenate_state, process_ft
from .step7_config import load_yaml, validate_step7_config

DOF = 6
Q_ROBOT_COLUMNS: tuple[str, ...] = tuple(f"q_robot_{i}" for i in range(DOF))
Q_GELLO_COLUMNS: tuple[str, ...] = tuple(f"q_gello_{i}" for i in range(DOF))
FT_COLUMNS: tuple[str, ...] = ("fx", "fy", "fz", "tx", "ty", "tz")
ACTION_SOURCES: tuple[str, str] = ("q_gello_velocity", "q_robot_velocity")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read all rows from an episode ``data.csv``, requiring a header and >= 3 frames."""
    if not path.is_file():
        raise FileNotFoundError(f"Episode CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header: {path}")
        rows = list(reader)

    if len(rows) < 3:
        raise ValueError(f"At least 3 CSV rows required: {path} (found {len(rows)})")
    return rows


def _matrix(
    rows: Sequence[dict[str, str]],
    columns: Sequence[str],
    path: Path,
) -> np.ndarray:
    """Extract numeric ``columns`` from CSV ``rows`` as a ``float64`` matrix ``[T, C]``."""
    missing = [name for name in columns if name not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing required column(s) {missing}")

    matrix = np.empty((len(rows), len(columns)), dtype=np.float64)
    for row_idx, row in enumerate(rows):
        for col_idx, col_name in enumerate(columns):
            raw_value = row.get(col_name)
            try:
                matrix[row_idx, col_idx] = float(raw_value)  # type: ignore[arg-type]
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"{path}: invalid numeric value {raw_value!r} in column "
                    f"'{col_name}' at row {row_idx}"
                ) from exc
    return matrix


def _validate_action_limits(limits: Sequence[float] | None) -> np.ndarray | None:
    """Validate optional per-joint symmetric velocity limits (rad/s)."""
    if limits is None:
        return None
    if any(isinstance(value, bool) for value in limits):
        raise ValueError("action_abs_limits must contain numeric values, not booleans")
    limit_arr = np.asarray(limits, dtype=np.float64)
    if limit_arr.shape != (DOF,) or not np.isfinite(limit_arr).all() or np.any(limit_arr <= 0.0):
        raise ValueError(
            f"action_abs_limits must contain {DOF} finite positive values, got {limits!r}"
        )
    return limit_arr


def _select_action(
    rows: Sequence[dict[str, str]],
    path: Path,
    source: str = "q_gello_velocity",
    cutoff_hz: float = 5.0,
    limits: Sequence[float] | None = None,
    *,
    preloaded_robot: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[str, ...], float, float]:
    """Derive filtered, clipped joint-velocity action targets over the full timeline.

    Returns:
        Tuple ``(actions_f32, source_columns, measured_fps, clipped_fraction)``.
    """
    if source not in ACTION_SOURCES:
        raise ValueError(f"action_source must be one of {ACTION_SOURCES}, got {source!r}")

    if source == "q_gello_velocity":
        position_columns = Q_GELLO_COLUMNS
        positions = _matrix(rows, position_columns, path)
    else:
        position_columns = Q_ROBOT_COLUMNS
        positions = (
            preloaded_robot
            if preloaded_robot is not None
            else _matrix(rows, position_columns, path)
        )

    # Refuse to differentiate across missing/NaN joint positions so no silent
    # interpolation corrupts velocity targets.
    if not np.isfinite(positions).all():
        raise ValueError(
            f"{path}: non-finite {source} positions; refusing to interpolate"
        )

    times = _matrix(rows, ("time",), path).reshape(-1)
    intervals = np.diff(times)
    if not np.isfinite(times).all() or np.any(intervals <= 0.0):
        raise ValueError(f"{path}: timestamps must be finite and strictly increasing")

    if isinstance(cutoff_hz, bool) or not math.isfinite(cutoff_hz) or cutoff_hz < 0.0:
        raise ValueError(
            f"action_lowpass_hz must be finite and nonnegative, got {cutoff_hz!r}"
        )

    measured_fps = float(1.0 / np.median(intervals))

    # 1. Angle-wrapped finite differences -> joint velocities (rad/s)
    # 2. Zero-phase 4th-order Butterworth low-pass filter (preserves timing)
    raw_velocity = finite_difference(positions, times)
    filtered_velocity = lowpass_zero_phase(raw_velocity, cutoff_hz, measured_fps)

    # 3. Optional symmetric per-joint operational velocity clipping
    limit_arr = _validate_action_limits(limits)
    if limit_arr is not None:
        clipped_fraction = float(np.mean(np.abs(filtered_velocity) > limit_arr))
        action = np.clip(filtered_velocity, -limit_arr, limit_arr)
    else:
        clipped_fraction = 0.0
        action = filtered_velocity

    if not np.isfinite(action).all():
        raise ValueError(f"{path}: non-finite action values after filtering")

    return action.astype(np.float32), position_columns, measured_fps, clipped_fraction


def episode_arrays(
    episode_dir: Path,
    *,
    action_source: str = "q_gello_velocity",
    action_lowpass_hz: float = 5.0,
    action_abs_limits: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return aligned ``(q_robot, raw_ft, velocity_actions, local_csv_indices, metadata)``.

    Explicitly reads ``data.csv`` even if legacy ``.npy`` arrays exist in the
    episode folder, preventing outdated position-valued labels from leaking in.
    """
    csv_path = Path(episode_dir) / "data.csv"
    rows = _read_csv_rows(csv_path)

    robot = _matrix(rows, Q_ROBOT_COLUMNS, csv_path)
    ft = _matrix(rows, FT_COLUMNS, csv_path)

    # Differentiate actions on the complete timeline BEFORE filtering out any
    # rows with non-finite robot or F/T readings so dt stays physically exact.
    action, source_columns, measured_fps, clipped_fraction = _select_action(
        rows,
        csv_path,
        source=action_source,
        cutoff_hz=action_lowpass_hz,
        limits=action_abs_limits,
        preloaded_robot=robot,
    )

    valid_mask = np.isfinite(robot).all(axis=1) & np.isfinite(ft).all(axis=1)
    indices = np.flatnonzero(valid_mask).astype(np.int64)
    if len(indices) < 3:
        raise ValueError(
            f"{csv_path}: fewer than 3 jointly finite robot/F-T rows "
            f"(retained {len(indices)} of {len(rows)})"
        )

    metadata: dict[str, Any] = {
        "source": "data.csv",
        "rows": len(rows),
        "retained_rows": len(indices),
        "dropped_nonfinite_rows": int((~valid_mask).sum()),
        "measured_fps": measured_fps,
        "action_source": action_source,
        "action_columns": list(source_columns),
        "action_units": "rad/s",
        "action_lowpass_hz": float(action_lowpass_hz),
        "clipped_fraction": clipped_fraction,
    }
    return (
        robot[valid_mask].astype(np.float32),
        ft[valid_mask].astype(np.float32),
        action[valid_mask],
        indices,
        metadata,
    )


def action_settings(
    document: Mapping[str, Any],
) -> tuple[str, float, Sequence[float] | None]:
    """Extract and validate ``(action_source, action_lowpass_hz, action_abs_limits)``."""
    dataset = document.get("dataset", {})
    if not isinstance(dataset, Mapping):
        raise ValueError("Configuration 'dataset' section must be a mapping")

    source = str(dataset.get("action_source", "q_gello_velocity"))
    if source not in ACTION_SOURCES:
        raise ValueError(
            f"dataset.action_source must be one of {ACTION_SOURCES}, got {source!r}"
        )

    raw_cutoff = dataset.get("action_lowpass_hz", 5.0)
    if isinstance(raw_cutoff, bool):
        raise ValueError(f"dataset.action_lowpass_hz must be numeric, got {raw_cutoff!r}")
    cutoff = float(raw_cutoff)
    if not math.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError(
            f"dataset.action_lowpass_hz must be finite and nonnegative, got {cutoff}"
        )

    limits = dataset.get("action_abs_limits")
    _validate_action_limits(limits)
    return source, cutoff, limits


def validate_dataset(config_path: str, raw_root: str) -> dict[str, Any]:
    """Validate all raw episodes against the Step 7 F/T and action-label contract."""
    document = load_yaml(config_path)
    ft_spec: ForceTorqueSpec = validate_step7_config(document)
    action_source, cutoff_hz, limits = action_settings(document)

    minimum_episodes = int(document.get("dataset", {}).get("minimum_episodes", 2))
    if minimum_episodes < 1:
        raise ValueError(
            f"dataset.minimum_episodes must be >= 1, got {minimum_episodes}"
        )

    root = Path(raw_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {root}")

    episodes = sorted(path for path in root.glob("episode_*") if path.is_dir())
    if len(episodes) < minimum_episodes:
        raise ValueError(
            f"At least {minimum_episodes} episodes required under {root}, "
            f"found {len(episodes)}"
        )

    episode_reports: list[dict[str, Any]] = []
    for directory in episodes:
        robot, raw_ft, action, indices, metadata = episode_arrays(
            directory,
            action_source=action_source,
            action_lowpass_hz=cutoff_hz,
            action_abs_limits=limits,
        )
        calibrated_ft, ft_bias = process_ft(raw_ft, ft_spec)
        state_12d = concatenate_state(robot, calibrated_ft)

        if state_12d.shape != (len(action), 12) or action.shape[1] != DOF:
            raise ValueError(
                f"{directory.name}: invalid aligned dimensions "
                f"(state={state_12d.shape}, action={action.shape})"
            )

        episode_reports.append(
            {
                "episode": directory.name,
                "frames": len(state_12d),
                "state_dim": 12,
                "action_dim": DOF,
                "first_source_row_index": int(indices[0]),
                "last_source_row_index": int(indices[-1]),
                "ft_bias": ft_bias.tolist(),
                "ft_calibrated_mean": calibrated_ft.mean(axis=0, dtype=np.float64).tolist(),
                "ft_calibrated_std": calibrated_ft.std(axis=0, dtype=np.float64).tolist(),
                **metadata,
            }
        )

    return {
        "raw_root": str(root),
        "episodes": len(episode_reports),
        "state_dim": 12,
        "action_dim": DOF,
        "action_source": action_source,
        "action_lowpass_hz": cutoff_hz,
        "normalization": {
            "offline_standardization_applied": False,
            "owner": "LeRobot ACT",
            "mode": "MEAN_STD",
        },
        "items": episode_reports,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Step 7 raw dataset validation."""
    parser = argparse.ArgumentParser(
        prog="touch_runner validate",
        description="Validate raw UR5e episodes against the Step 7 force/action contract",
    )
    parser.add_argument("--config", required=True, help="Path to step7_force_act.yaml")
    parser.add_argument("--raw-root", required=True, help="Directory containing episode_* folders")
    parser.add_argument("--report", help="Optional output path to write JSON validation report")
    args = parser.parse_args(argv)

    report = validate_dataset(args.config, args.raw_root)
    serialized = json.dumps(report, indent=2)
    print(serialized)

    if args.report:
        report_path = Path(args.report).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()