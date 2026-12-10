# Phase 4 Step 7: Force-conditioned ACT

## Scope

This package deliberately implements Step 7 only. It adds a synchronized 6D force/torque vector to ACT conditioning. It does not claim tactile dreaming: the paper's touch-dreaming loss requires tactile observations and an EMA tactile encoder, while this project currently has no tactile sensor.

The state ordering is fixed and recorded:

```text
observation.state = concat(observation.q_robot, observation.ft)
observation.ft = [fx, fy, fz, tx, ty, tz]
```

`ft` must be expressed in one stable frame, configured as `tool` by default. Do not mix base-frame and tool-frame wrench samples.

## Install

```bash
cd ~/imitation_ws
unzip /path/to/touch_pkg_phase4_step7.zip -d /tmp/touch_step7
bash /tmp/touch_step7/scripts/install_step7.sh ~/imitation_ws
```

## Build the ROS workspace

The package itself has no ROS imports during training, but building registers its entry points:

```bash
python3 scripts/launch.py runtime -- bash -lc '
  set +u
  source /opt/ros/humble/setup.bash
  set -u
  cd /workspace
  colcon build --symlink-install --packages-select touch_pkg
  set +u
  source /workspace/install/setup.bash
  set -u
  touch_runner --help
'
```

## Rebuild training image

Only `h5py==3.14.0` is added. No ROS, XIMEA, RealSense, or ur_rtde dependency is added to the training image.

```bash
cd ~/imitation_ws
docker build --progress=plain \
  -f docker/Dockerfile.training \
  -t imitation-training:latest .
```

## Required raw episode layout

```text
datasets/raw/episode_000001/
├── q_robot.npy   # float32 [T, D]
├── ft.npy        # float32 [T, 6], [force N, torque N*m]
└── action.npy    # float32 [T, 6]
```

The existing image arrays/files remain owned by the ACT conversion pipeline. The Step 7 preparer creates canonical state archives and does not duplicate image conversion.

## Validate demonstrations

```bash
python3 scripts/launch.py training -- \
  touch_runner validate \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --raw-root /workspace/datasets/raw \
  --report /workspace/outputs/touch/step7_validation.json
```

## Prepare force-conditioned state archives

```bash
python3 scripts/launch.py training -- \
  touch_runner prepare \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --raw-root /workspace/datasets/raw \
  --output-root /workspace/datasets/touch_step7 \
  --overwrite
```

This produces one `episode_*.npz` per raw episode with:

```text
observation_q_robot
observation_ft
observation_state  # q_robot concatenated with ft
action
```

## Integrate with the existing LeRobot converter

Update the ACT converter's source mapping so that the LeRobot feature consumed by ACT is:

```text
observation.state <- episode NPZ key observation_state
```

Preserve the diagnostic features separately when the converter schema permits:

```text
observation.q_robot <- observation_q_robot
observation.ft      <- observation_ft
```

Do not append force/torque to `action`.

Then use the already validated ACT converter:

```bash
python3 scripts/launch.py training -- \
  act_runner convert \
  --config /workspace/src/act_pkg/config/dataset.yaml
```

Inspect one converted sample and confirm `observation.state.shape[-1] == q_dim + 6`.

## Train force-conditioned ACT

The wrapper validates the Step 7 contract and delegates optimization to `act_pkg.train_act`, avoiding a second divergent ACT trainer:

```bash
python3 scripts/launch.py training -- \
  touch_runner train \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --act-config /workspace/src/act_pkg/config/train_act.yaml \
  -- \
  --seed 0 \
  --overwrite
```

Run seeds 0, 1, and 2 only after the one-batch smoke test succeeds.

## Minimum acceptance tests

1. At least two episodes pass `touch_runner validate`.
2. All timestamps are synchronized and all arrays have identical `T` per episode.
3. Force values are in newtons, torque values in newton-meters, and all samples use the same coordinate frame.
4. The converted LeRobot dataset reports `state_dim = q_dim + 6`.
5. A one-batch forward/backward pass is finite.
6. Offline evaluation compares ACT RGB+q against ACT RGB+q+ft on the same held-out split.
7. Force ablation at evaluation is performed by replacing normalized force with zero, not raw zero before normalization.

## Step 8 boundary

The paper predicts future hand-joint forces and future tactile latents as auxiliary losses. Without tactile sensors, Step 8 should implement **force dreaming only**:

```text
L = L_ACT + lambda_F * SmoothL1(predicted_future_ft, future_ft)
```

The EMA tactile-teacher, tactile tokenizer, and latent cosine/magnitude losses should remain disabled. This is a principled ablation, not the complete HTD method.
