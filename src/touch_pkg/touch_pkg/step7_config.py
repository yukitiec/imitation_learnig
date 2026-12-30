"""Configuration loader and schema validator for Step 7 Force-Conditioned ACT."""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .force import ForceTorqueSpec

EXPECTED_STATE_FEATURES: list[str] = ["observation.q_robot", "observation.ft"]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and validate that its root is a mapping.

    The returned dictionary is intentionally never mutated by validation helpers.
    """
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {resolved}")

    with resolved.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)

    if value is None:
        raise ValueError(f"Configuration file is empty: {resolved}")
    if not isinstance(value, dict):
        raise ValueError(
            f"Configuration must contain a top-level mapping: {resolved}; "
            f"got {type(value).__name__}"
        )
    return value


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a YAML mapping")
    return value


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric; got boolean {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric; got {value!r}") from error
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {parsed}")
    return parsed


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer; got boolean {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an integer; got {value!r}") from error
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1; got {parsed}")
    return parsed


def build_force_torque_spec(value: Any) -> ForceTorqueSpec:
    """Validate the ``force_torque`` YAML section and construct a ``ForceTorqueSpec``."""
    force_config = _require_mapping(value, "force_torque")

    dimension = _positive_int(
        force_config.get("dimension", 6), "force_torque.dimension"
    )
    if dimension != 6:
        raise ValueError(
            "force_torque.dimension must be 6 for [fx, fy, fz, tx, ty, tz]; "
            f"got {dimension}"
        )

    frame = str(force_config.get("frame", "tool")).strip()
    if not frame:
        raise ValueError("force_torque.frame must be a non-empty string")

    calibration_samples = _positive_int(
        force_config.get("calibration_samples", 10),
        "force_torque.calibration_samples",
    )
    low_pass_alpha = _positive_float(
        force_config.get("low_pass_alpha", 1.0),
        "force_torque.low_pass_alpha",
    )
    if low_pass_alpha > 1.0:
        raise ValueError(
            f"force_torque.low_pass_alpha must lie in (0, 1]; got {low_pass_alpha}"
        )

    clip_force = _positive_float(
        force_config.get("clip_force_newton", 200.0),
        "force_torque.clip_force_newton",
    )
    clip_torque = _positive_float(
        force_config.get("clip_torque_newton_meter", 20.0),
        "force_torque.clip_torque_newton_meter",
    )
    if "standardization_epsilon" in force_config:
        _positive_float(
            force_config["standardization_epsilon"],
            "force_torque.standardization_epsilon",
        )

    return ForceTorqueSpec(
        calibration_samples=calibration_samples,
        low_pass_alpha=low_pass_alpha,
        clip_force_newton=clip_force,
        clip_torque_newton_meter=clip_torque,
    )


def validate_step7_config(value: dict[str, Any]) -> ForceTorqueSpec:
    """Validate the Step 7 force-conditioned ACT contract and return its F/T spec."""
    phase = value.get("phase")
    step = value.get("step")
    if phase != 4 or step != 7:
        raise ValueError(
            f"Configuration must declare phase: 4 and step: 7; "
            f"got phase={phase!r}, step={step!r}"
        )

    policy = _require_mapping(value.get("policy"), "policy")
    if policy.get("type") != "act":
        raise ValueError(
            f"Step 7 supports policy.type: act; got {policy.get('type')!r}"
        )

    dataset = _require_mapping(value.get("dataset"), "dataset")
    state_features = dataset.get("state_features")
    if state_features != EXPECTED_STATE_FEATURES:
        raise ValueError(
            f"dataset.state_features must be exactly {EXPECTED_STATE_FEATURES} "
            f"in that order; got {state_features!r}"
        )

    output_feature = dataset.get("output_state_feature", "observation.state")
    if output_feature != "observation.state":
        raise ValueError(
            f"dataset.output_state_feature must be 'observation.state'; "
            f"got {output_feature!r}"
        )

    # F/T must stay in physical units on disk so LeRobot ACT applies MEAN_STD once.
    prestandardize = dataset.get("prestandardize_force_torque", False)
    if prestandardize is not False:
        raise ValueError(
            "dataset.prestandardize_force_torque must be false because LeRobot ACT "
            "applies MEAN_STD normalization to observation.state"
        )

    normalization_owner = dataset.get("normalization_owner", "lerobot_act")
    if normalization_owner != "lerobot_act":
        raise ValueError(
            f"dataset.normalization_owner must be 'lerobot_act'; "
            f"got {normalization_owner!r}"
        )

    return build_force_torque_spec(value.get("force_torque"))