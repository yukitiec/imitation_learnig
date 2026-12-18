# Summary
- According to the update of `src/act_pkg`, please fully refactor the evaluation files in `src/touch_pkg`

## I need to elaborate on which metrics to use in evaluation of the model
- I will use 24 episodes for evaluation.
- 24 is composed of three settings:
    - 1~8 (episode idx = 101~108) : same four positions (a,b,c,d) as training but darker conditions (gain = 10 vs. trainining gain = 18-20)
    - 9~16 (episode idx = 109~116) : different four positions (e,f,g,h) from traing but the same brightness conditions (gain = 18)
    - 17~24 (episode idx = 117~124) : different four positions (e,f,g,h) and darker conditions (gain = 10)
- So, I wanna check the performance for 12 sub settings including two samples per setting in addition to holistic score.

## Metrics
### 1. Overall joint angle reconstruction error
- Q1, median (Q2), Q3 and Q4 values for box plots using joint angle error at all time steps.

### 2. Hitting-time joint angle reconstruction error.
- Q1, median (Q2), Q3 and Q4 values for box plots using joint angle error at 2 seconds before and after hitting.
- hitting image frame is saved in `workspace/datasets/lerobots/image_frame_index.csv`

### 3. Overall end-effector (EE) pose error
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle at all time steps.
- need UR5e forward kinematics.
    - use `act_pkg/act_pkg/ur5e_fk.py` to compute EE pose
    - position & orientation error.

### 4. Hitting-time joint angle reconstruction error.
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle  at 2 seconds before and after hitting.
- hitting image frame is saved in `workspace/datasets/lerobots/image_frame_index.csv`
- need UR5e FK : use `act_pkg/act_pkg/ur5e_fk.py` to compute EE pose
    - position & orientation error.

### 5. (Optional) Wrench (Force/Torque) Prediction and Error
- Force/Torque Prediction error for force-dreaming.
- Q1, median (Q2), Q3 and Q4 values for box plots using wrench error at all time steps.

### 6. (Optional) Wrench (Force/Torque) Prediction and Error at hitting frame
- Force/Torque Prediction error for force-dreaming.
- Q1, median (Q2), Q3 and Q4 values for box plots using pose error computed from joint angle at 0.5 seconds before and after hitting.
- Peak value difference from the hitting timing

## Update on `/src/act_pkg`
2. Configure evaluation references

- In evaluate_act_two_protocols.yaml:
```yaml
evaluation:
  execution_steps: 8
 
  references:
    action_prediction: q_gello
    joint_angle_reconstruction: q_robot
    acceleration: q_gello
 
  target_velocity_lowpass_hz: 5.0
```
- These are the defaults I recommend for your GELLO-supervised UR5e experiments.
```text
Evaluation	Default reference	Alternative
Action velocity prediction	q_gello	q_robot
Joint-angle reconstruction	q_robot	q_gello
EE position and orientation	FK of q_robot	FK of q_gello
Joint acceleration	q_gello	q_robot
```

The reference settings affect evaluation targets, not the observations supplied to the policy.

### 3. What changed?
Action prediction

The evaluator now calculates the reference velocity from the selected joint trajectory:
$$
\dot{\mathbf q}_{ref}(t)
=
\frac{d\mathbf q_{ref}(t)}{dt}
$$
By default:
$$
\boxed{
E_{\mathrm{action}}=
\left\|
\hat{\dot{\mathbf q}}-\dot{\mathbf q}_{gello}
\right\|
}
$$
- This corrects the previous implementation, which used robot-derived velocity despite your GELLO-based training supervision.

- Joint-angle reconstruction

Predicted velocities are integrated from the initial configuration of the selected reference.

By default:
$$
\boxed{
E_{\mathrm{reconstruction}}=
\left\|
\hat{\mathbf q}-\mathbf q_{robot}
\right\|
}
$$
- The reconstructed trajectory also feeds the UR5e forward-kinematics calculations.

- Acceleration
	- Acceleration uses an independently selected reference:
$$
\ddot{\mathbf q}_{ref}(t)
=
\frac{d\dot{\mathbf q}_{ref}(t)}{dt}
$$
- The evaluator compares this with acceleration derived from predicted velocities.

- An optional low-pass filter is applied to reference velocities before calculating acceleration.

### 4. Modular structure

The updated implementation separates responsibilities:
```text
Module	Responsibility
evaluate_act.py	Teacher-forced and chunked-replay evaluation
evaluation_references.py	Reference selection and trajectory derivatives
evaluation_metrics.py	Reconstruction and FK errors
evaluation_conditions.py	Episode and position grouping
evaluation_plots.py	Statistical figures
```
- Both protocols continue to use the same reference configuration.

- The evaluator also reports GELLO-to-robot joint tracking discrepancy, helping distinguish imitation error from physical tracking differences.

### 5. Run

- Install the updated files in your ACT package and configure the actual episode-to-position mapping.
Then execute:
```bash
act_runner evaluate \
  --config /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml
```
The evaluator produces separate teacher-forced and chunked-replay results for:
```text
All 24 episodes
Three generalization conditions
Twelve position-condition subsettings
Overall and ±2-second impact windows
6. Validation status
Python syntax compilation: Passed
Reference configuration: Implemented
GELLO-based velocity target: Implemented
Independent acceleration reference: Implemented
Robot-based reconstruction: Preserved
Full LeRobot/CUDA evaluation: Not tested
```
- Important: This refactor covers the ACT two-protocol evaluator. It does not yet provide complete model-specific inference integration for Diffusion Policy, CFM, or force-dreaming wrench heads.

### Summary

The key correction is that action prediction accuracy now defaults to GELLO-derived velocity, consistent with training, while joint-angle and EE reconstruction remain referenced to the measured UR5e trajectory.

This makes the evaluation targets independently configurable and avoids conflating GELLO imitation accuracy with physical robot tracking accuracy.

## Referential Implementations or Files required to revise

### `/src/touch_pkg/touch_pkg/step7_config.py`
```python
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from .force import ForceTorqueSpec


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load one YAML configuration as a mapping.

    The returned dictionary is intentionally not mutated by validation.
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


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a YAML mapping")
    return value


def _positive_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric; got {value!r}") from error
    if parsed <= 0.0:
        raise ValueError(f"{name} must be positive; got {parsed}")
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
    """Construct ForceTorqueSpec without requiring a from_mapping method.

    This keeps configuration parsing in config.py and the numerical processing
    implementation in force.py. It is compatible with the fully reimplemented
    dataclass whose public fields are calibration_samples, low_pass_alpha,
    clip_force_newton, and clip_torque_newton_meter.
    """

    force_config = _mapping(value, "force_torque")

    dimension = _positive_int(force_config.get("dimension", 6), "force_torque.dimension")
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
            "force_torque.low_pass_alpha must lie in (0, 1]; "
            f"got {low_pass_alpha}"
        )

    clip_force = _positive_float(
        force_config.get("clip_force_newton", 200.0),
        "force_torque.clip_force_newton",
    )
    clip_torque = _positive_float(
        force_config.get("clip_torque_newton_meter", 20.0),
        "force_torque.clip_torque_newton_meter",
    )

    # The current ForceTorqueSpec intentionally contains only parameters used by
    # preprocessing. dimension and frame remain validated configuration metadata.
    return ForceTorqueSpec(
        calibration_samples=calibration_samples,
        low_pass_alpha=low_pass_alpha,
        clip_force_newton=clip_force,
        clip_torque_newton_meter=clip_torque,
    )


def validate_step7_config(value: dict[str, Any]) -> ForceTorqueSpec:
    """Validate the complete force-conditioned ACT Step 7 contract."""

    phase = value.get("phase")
    step = value.get("step")
    if phase != 4 or step != 7:
        raise ValueError(
            f"Configuration must declare phase: 4 and step: 7; got phase={phase!r}, step={step!r}"
        )

    policy = _mapping(value.get("policy"), "policy")
    if policy.get("type") != "act":
        raise ValueError(
            f"Step 7 supports policy.type: act; got {policy.get('type')!r}"
        )

    dataset = _mapping(value.get("dataset"), "dataset")
    state_features = dataset.get("state_features")
    expected_features = ["observation.q_robot", "observation.ft"]
    if state_features != expected_features:
        raise ValueError(
            "dataset.state_features must be exactly "
            f"{expected_features} in that order; got {state_features!r}"
        )

    output_feature = dataset.get("output_state_feature", "observation.state")
    if output_feature != "observation.state":
        raise ValueError(
            "dataset.output_state_feature must be 'observation.state'; "
            f"got {output_feature!r}"
        )

    prestandardize = dataset.get("prestandardize_force_torque", False)
    if prestandardize is not False:
        raise ValueError(
            "dataset.prestandardize_force_torque must be false because LeRobot ACT "
            "applies MEAN_STD normalization to observation.state"
        )

    normalization_owner = dataset.get("normalization_owner", "lerobot_act")
    if normalization_owner != "lerobot_act":
        raise ValueError(
            "dataset.normalization_owner must be 'lerobot_act'; "
            f"got {normalization_owner!r}"
        )

    return build_force_torque_spec(value.get("force_torque"))

```

### `/src/touch_pkg/touch_pkg/evaluate_force_act.py`
```python
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .step7_config import (
    load_yaml,
    validate_step7_config,
)

EXPECTED_STATE_DIM = 12


def require_mapping(
    value: Any,
    name: str,
) -> dict[str, Any]:
    if not isinstance(
        value,
        dict,
    ):
        raise ValueError(
            f"{name} must be a YAML mapping"
        )

    return value


def validation_root(
    dataset_document: dict[str, Any],
) -> Path:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    splits = require_mapping(
        dataset.get(
            "splits"
        ),
        "dataset.splits",
    )

    validation = require_mapping(
        splits.get(
            "validation"
        ),
        "dataset.splits.validation",
    )

    output_root = validation.get(
        "output_root"
    )

    if not output_root:
        raise ValueError(
            "dataset.splits.validation."
            "output_root is required"
        )

    return Path(
        output_root
    ).expanduser().resolve()


def validation_ranges(
    dataset_document: dict[str, Any],
) -> list[list[int]]:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    splits = require_mapping(
        dataset.get(
            "splits"
        ),
        "dataset.splits",
    )

    validation = require_mapping(
        splits.get(
            "validation"
        ),
        "dataset.splits.validation",
    )

    ranges = validation.get(
        "ranges"
    )

    if (
        not isinstance(
            ranges,
            list,
        )
        or not ranges
    ):
        raise ValueError(
            "dataset.splits.validation."
            "ranges must be nonempty"
        )

    return ranges


def verify_force_dataset(
    root: Path,
) -> None:
    info_path = (
        root
        / "meta"
        / "info.json"
    )

    if not info_path.is_file():
        raise FileNotFoundError(
            "Force-conditioned validation "
            "dataset is missing: "
            f"{info_path}. Run "
            "`touch_runner convert "
            "--split validation` first."
        )

    info = json.loads(
        info_path.read_text(
            encoding="utf-8"
        )
    )

    features = info.get(
        "features",
        {}
    )

    state_feature = features.get(
        "observation.state",
        {},
    )

    shape = state_feature.get(
        "shape"
    )

    if shape != [
        EXPECTED_STATE_DIM
    ]:
        raise ValueError(
            "Expected force-conditioned "
            "observation.state shape [12], "
            f"but {info_path} reports "
            f"{shape!r}"
        )

    total_episodes = int(
        info.get(
            "total_episodes",
            0,
        )
    )

    if total_episodes < 1:
        raise ValueError(
            "Validation dataset contains "
            "no episodes: "
            f"{root}"
        )


def verify_raw_episode_mapping(
    dataset_document: dict[str, Any],
) -> list[Path]:
    dataset = require_mapping(
        dataset_document.get(
            "dataset"
        ),
        "dataset",
    )

    raw_root = Path(
        dataset.get(
            "raw_root",
            "",
        )
    ).expanduser().resolve()

    if not raw_root.is_dir():
        raise FileNotFoundError(
            "Raw dataset root is missing: "
            f"{raw_root}"
        )

    ranges = validation_ranges(
        dataset_document
    )

    selected: list[Path] = []

    for episode_dir in sorted(
        raw_root.glob(
            "episode_*"
        )
    ):
        if not episode_dir.is_dir():
            continue

        suffix = (
            episode_dir.name
            .removeprefix(
                "episode_"
            )
        )

        if not suffix.isdigit():
            continue

        episode_number = int(
            suffix
        )

        if any(
            int(first)
            <= episode_number
            <= int(last)
            for first, last
            in ranges
        ):
            selected.append(
                episode_dir
            )

    if not selected:
        raise ValueError(
            "The validation ranges "
            f"{ranges} selected no raw "
            f"episodes under {raw_root}"
        )

    for episode_dir in selected:
        csv_path = (
            episode_dir
            / "data.csv"
        )

        if not csv_path.is_file():
            raise FileNotFoundError(
                csv_path
            )

    return selected


def materialize_evaluation_configs(
    evaluation_path: Path,
    dataset_path: Path,
) -> tuple[
    tempfile.TemporaryDirectory[str],
    Path,
]:
    temporary = (
        tempfile.TemporaryDirectory(
            prefix=(
                "touch_force_evaluation_"
            )
        )
    )

    directory = Path(
        temporary.name
    )

    temporary_evaluation = (
        directory
        / "evaluate_force_act.yaml"
    )

    temporary_dataset = (
        directory
        / "dataset.yaml"
    )

    shutil.copy2(
        evaluation_path,
        temporary_evaluation,
    )

    shutil.copy2(
        dataset_path,
        temporary_dataset,
    )

    return (
        temporary,
        temporary_evaluation,
    )


def main(
    argv: list[str] | None = None,
) -> None:
    parser = argparse.ArgumentParser(
        prog=(
            "touch_runner evaluate"
        ),
        description=(
            "Evaluate force-conditioned "
            "ACT using act_pkg metrics "
            "and reconstruction plots."
        ),
    )

    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Force-ACT evaluation YAML"
        ),
    )

    parser.add_argument(
        "--dataset-config",
        default=(
            "/workspace/src/touch_pkg/"
            "config/dataset_force_act.yaml"
        ),
        help=(
            "Force dataset split YAML"
        ),
    )

    parser.add_argument(
        "--step7-config",
        default=(
            "/workspace/src/touch_pkg/"
            "config/step7_force_act.yaml"
        ),
        help=(
            "Step 7 preprocessing YAML"
        ),
    )

    arguments = parser.parse_args(
        argv
    )

    step7_path = Path(
        arguments.step7_config
    ).expanduser().resolve()

    evaluation_path = Path(
        arguments.config
    ).expanduser().resolve()

    dataset_path = Path(
        arguments.dataset_config
    ).expanduser().resolve()

    for path in (
        step7_path,
        evaluation_path,
        dataset_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                path
            )

    validate_step7_config(
        load_yaml(
            step7_path
        )
    )

    evaluation_document = (
        load_yaml(
            evaluation_path
        )
    )

    dataset_document = (
        load_yaml(
            dataset_path
        )
    )

    force_validation_root = (
        validation_root(
            dataset_document
        )
    )

    verify_force_dataset(
        force_validation_root
    )

    raw_episodes = (
        verify_raw_episode_mapping(
            dataset_document
        )
    )

    evaluation_dataset = (
        require_mapping(
            evaluation_document.get(
                "dataset"
            ),
            "evaluation dataset",
        )
    )

    configured_root = Path(
        evaluation_dataset.get(
            "root",
            "",
        )
    ).expanduser().resolve()

    if (
        configured_root
        != force_validation_root
    ):
        raise ValueError(
            "Evaluation dataset root does "
            "not match validation split: "
            f"{configured_root} != "
            f"{force_validation_root}"
        )

    print(
        "[touch_pkg] Force validation "
        f"dataset: {force_validation_root}"
    )

    print(
        "[touch_pkg] Raw validation "
        "episodes: "
        + ", ".join(
            episode.name
            for episode
            in raw_episodes
        )
    )

    temporary, temporary_config = (
        materialize_evaluation_configs(
            evaluation_path,
            dataset_path,
        )
    )

    from act_pkg.evaluate_act import (
        main as evaluate_act_main,
    )

    try:
        evaluate_act_main(
            [
                "--config",
                str(
                    temporary_config
                ),
            ]
        )
    finally:
        temporary.cleanup()


if __name__ == "__main__":
    main()
```

### `/src/touch_pkg/touch_pkg/runner.py`
```python
from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

COMMANDS = {
    "validate": "touch_pkg.dataset_validator",
    "prepare": "touch_pkg.prepare_force",
    "convert": "touch_pkg.dataset_converter",
    "train": "touch_pkg.train_force_act",
    "evaluate": "touch_pkg.evaluate_force_act",
    "dream-train": "touch_pkg.train_force_dreaming",
    "infer": "touch_pkg.inference_node",
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="touch_runner")
    parser.add_argument("command", choices=tuple(COMMANDS))
    args, remainder = parser.parse_known_args(argv)
    if remainder[:1] == ["--"]:
        remainder = remainder[1:]
    module = importlib.import_module(COMMANDS[args.command])
    entrypoint = getattr(module, "main", None)
    if not callable(entrypoint):
        raise RuntimeError(f"{COMMANDS[args.command]} has no callable main")
    entrypoint(list(remainder))


if __name__ == "__main__":
    main()

```

### `/src/touch_pkg/config/evaluate_force_act.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_validation
  root: /workspace/datasets/lerobot/ur5e_batting_force_validation
  raw_root: /workspace/datasets/raw
  fps: 60

evaluation:
  checkpoints:
    - /workspace/outputs/touch/step7_force_act/seed_0/checkpoints/last/pretrained_model
    #- /workspace/outputs/touch/step7_force_act/seed_1/checkpoints/last/pretrained_model
    #- /workspace/outputs/touch/step7_force_act/seed_2/checkpoints/last/pretrained_model
  device: cuda
  batch_size: 1
  num_workers: 4
  maximum_joint_velocity: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
  maximum_joint_acceleration: [4.71, 4.71, 4.71, 4.71, 4.71, 4.71]
  uncertainty_stop_threshold: [0.03, 0.03, 0.03, 0.05, 0.05, 0.05]
  reconstruction:
    lowpass_hz: 25.0
    action_abs_limits: [3.14, 3.14, 3.14, 3.14, 3.14, 3.14]
    plot_directory: /workspace/outputs/touch/step7_force_act/reconstruction_plots
  output: /workspace/outputs/touch/step7_force_act/evaluation.json

```

### `/src/touch_pkg/config/evaluate_force_dreaming.yaml`
```yaml
dataset:
  repo_id: local/ur5e_batting_force_validation
  root: /workspace/datasets/lerobot/ur5e_batting_force_validation
  raw_root: /workspace/datasets/raw
  fps: 60

evaluation:
  checkpoints:
    - /workspace/outputs/touch/step8_force_dreaming/lambda_0.1/seed_0/checkpoints/last/pretrained_model
    #- /workspace/outputs/touch/step8_force_dreaming/lambda_0.05/seed_1/checkpoints/050000/pretrained_model
    #- /workspace/outputs/touch/step8_force_dreaming/lambda_0.05/seed_2/checkpoints/050000/pretrained_model

  device: cuda
  batch_size: 1
  num_workers: 4

  maximum_joint_velocity:
    - 3.14
    - 3.14
    - 3.14
    - 3.14
    - 3.14
    - 3.14

  maximum_joint_acceleration:
    - 4.71
    - 4.71
    - 4.71
    - 4.71
    - 4.71
    - 4.71

  uncertainty_stop_threshold:
    - 0.03
    - 0.03
    - 0.03
    - 0.05
    - 0.05
    - 0.05

  reconstruction:
    lowpass_hz: 20.0

    action_abs_limits:
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14

    plot_directory: /workspace/outputs/touch/step8_force_dreaming/lambda_0.1/evaluation/reconstruction_plots

  output: /workspace/outputs/touch/step8_force_dreaming/lambda_0.1/evaluation/evaluation.json
```