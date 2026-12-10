# Start Force Dreaming ACT

## Force-conditioned ACT
- Baseline ACT:
  - raw CSV
  → act_runner convert
  → observation.state=[q_robot]
  → /datasets/lerobot/ur5e_batting_ximea_train

- Force ACT:
  - raw CSV
  → touch_runner prepare
  → calibrated q_robot+F/T NPZ
  → touch_runner convert
  → observation.state=[q_robot, calibrated F/T]
  → /datasets/lerobot/ur5e_batting_force_train
### Start docker image

```bash
# runtime
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep

#training
cd ~/imitation_ws && python3 scripts/launch.py \
  training \
  --name imitation_training_touch \
  --keep
```


### Build and source

```bash
cd /workspace
set +u
source /opt/ros/humble/setup.bash
set -u
rm -rf build/touch_pkg install/touch_pkg
colcon build --symlink-install --packages-select touch_pkg --event-handlers console_direct+
set +u
source /workspace/install/setup.bash
set -u
```

### Prepare and validate

```bash
rm -rf /workspace/datasets/touch_step7

touch_runner prepare \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --raw-root /workspace/datasets/raw \
  --output-root /workspace/datasets/touch_step7 \
  --overwrite

touch_runner validate \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --raw-root /workspace/datasets/raw \
  --report /workspace/outputs/touch/step7_validation.json
```

### Convert the dedicated force splits

```bash
rm -rf \
  /workspace/datasets/lerobot/ur5e_batting_force_train \
  /workspace/datasets/lerobot/ur5e_batting_force_validation

touch_runner convert \
  --config /workspace/src/touch_pkg/config/dataset_force_act.yaml \
  --split all \
  --overwrite
```

Verify `observation.state` is `[12]` in both `meta/info.json` files before training.
```bash
python3 - <<'PY'
import json
from pathlib import Path

roots = (
    Path(
        "/workspace/datasets/lerobot/"
        "ur5e_batting_force_train"
    ),
    Path(
        "/workspace/datasets/lerobot/"
        "ur5e_batting_force_validation"
    ),
)

for root in roots:
    info_path = (
        root
        / "meta"
        / "info.json"
    )

    info = json.loads(
        info_path.read_text()
    )

    features = info["features"]

    state_shape = features[
        "observation.state"
    ]["shape"]

    q_shape = features[
        "observation.q_robot"
    ]["shape"]

    ft_shape = features[
        "observation.ft"
    ]["shape"]

    action_shape = features[
        "action"
    ]["shape"]

    print(
        root.name,
        "state:",
        state_shape,
        "q:",
        q_shape,
        "ft:",
        ft_shape,
        "action:",
        action_shape,
    )

    assert state_shape == [12]
    assert q_shape == [6]
    assert ft_shape == [6]
    assert action_shape == [6]
PY
```
- Expected
```text
ur5e_batting_force_train state: [12] q: [6] ft: [6] action: [6]
ur5e_batting_force_validation state: [12] q: [6] ft: [6] action: [6]
```
- Verify the converted force datasets
```bash
python3 - <<'PY'
import json
from pathlib import Path

roots = (
    Path(
        "/workspace/datasets/lerobot/"
        "ur5e_batting_force_train"
    ),
    Path(
        "/workspace/datasets/lerobot/"
        "ur5e_batting_force_validation"
    ),
)

for root in roots:
    info_path = (
        root
        / "meta"
        / "info.json"
    )

    info = json.loads(
        info_path.read_text()
    )

    state = info[
        "features"
    ][
        "observation.state"
    ]

    print(
        root.name,
        "episodes:",
        info[
            "total_episodes"
        ],
        "frames:",
        info[
            "total_frames"
        ],
        "state:",
        state[
            "shape"
        ],
    )

    assert state[
        "shape"
    ] == [
        12
    ]
PY
```

### Dry run

```bash
touch_runner train \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
  --seed 0 \
  --dry-run
```

The command must reference `ur5e_batting_force_train` and `/outputs/touch/step7_force_act`.

### Ten-step smoke run

```bash
touch_runner train \
  --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
  --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
  --seed 0 \
  --max-steps 10 \
  --overwrite
```

### Full ensemble from the host

```bash
touch_runner train \
    --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
    --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
    --seed "0" \
    --overwrite
# for seed in 0 1 2; do
for seed in 0 1 2; do
    touch_runner train \
    --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
    --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
    --seed "${seed}" \
    --overwrite
done
```

### Evaluate

```bash
# outside docker image
python3 scripts/launch.py training -- \
  touch_runner evaluate \
  --config \
  /workspace/src/touch_pkg/config/evaluate_force_act.yaml \
  --step7-config \
  /workspace/src/touch_pkg/config/step7_force_act.yaml

# inside docker image
touch_runner evaluate \
  --config \
  /workspace/src/touch_pkg/config/evaluate_force_act.yaml \
  --step7-config \
  /workspace/src/touch_pkg/config/step7_force_act.yaml
```

### Training stats by Wandb
```bash
# Inspect the W&B log
grep -R -E \
  'View run at|View project at|wandb.ai|project|entity' \
  ~/imitation_ws/outputs/act/batting_v1/seed_2/wandb \
  --exclude='*.wandb' \
  2>/dev/null

# Links are usually shown at the tail
# look for View run at: https://wandb.ai/<entity>/<project>/runs/wz5ue2j0
# The URL printed by W&B is the easiest way to open the training dashboard.
```

### Start Force-conditioned ACT

```bash
cd ~/imitation_ws && ./start_imitation_tmux.sh

# terminal 1 : run UR controller
ros2 run ur_pkg ur_driver_node \
  --ros-args \
  --params-file  /workspace/src/ur_pkg/config/ur_driver.yaml

#terminal 2 : ACT inference
act_runner infer \
  --ros-args \
  --params-file  /workspace/src/act_pkg/config/deploy_act.yaml

#terminal 3 : Filter ACT commands
act_runner filter \
  --ros-args \
  --params-file  /workspace/src/act_pkg/config/deploy_act.yaml

#terminal 4 : Dashboard, image capturing, logging
ros2 launch cam_pkg \
  data_collection.launch.py \
  config:=/workspace/src/cam_pkg/config/data_collection.yaml

#terminal 5 : start gello-based ur controller if alignment is precise enough
# Reset if required
ros2 service call \
  /learning_controller/reset_stop \
  std_srvs/srv/Trigger \
  "{}"

# Arm (Start teleoperation)
ros2 service call \
  /learning_controller/arm \
  std_srvs/srv/SetBool \
  "{data: true}"
 
# Disarm (stop)
ros2 service call \
  /learning_controller/arm \
  std_srvs/srv/SetBool \
  "{data: false}"

#terminal 6: Monitor
ros2 topic hz /q_robot
ros2 topic hz /camera/synchronized_images
ros2 topic hz /learned_qdot_raw
ros2 topic hz /robot_qdot_cmd
```


### Build the ROS workspace
- Build the workspace
```bash
# Launch Docker image
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep

# Inside the docker
set +u && source /opt/ros/humble/setup.bash && set -u
cd /workspace && colcon build \
  --symlink-install \
  --packages-select touch_pkg \
  --event-handlers console_direct+

# Source
set +u && source /workspace/install/setup.bash && set -u

# Verification
touch_runner --help
# Expected : {validate,prepare,train}
```

### Build Docker Image
```bash
## build both training and inference
cd ~/imitation_ws && ./scripts/build_images.sh

# Training
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.training \
  --tag imitation-training:latest \
  .

## Runtime
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.runtime \
  --tag imitation-runtime:latest \
  .
```

### Experimental Procedure in Step 7
- Baseline A
	- ACT
```text
RGB + q_robot
```
- Baseline B
	- force-conditioned ACT
```text
RGB + q_robot + force/torque
```
- Force Ablation Connect
```text
RGB + q_robot + normalized-zero force
```
	- For the ablation, zero force after normalization
```python3
normalized_ft = torch.zeros_like(
    normalized_ft
)
```

#### Evaluation metrics
- metrics
	- held-out L1 action error
	- per-joint action error
	- action-chunk endpoint error
	- prediction smoothness
	- inference latency
	- physical success rate
	- contact-phase success rate
- for the force contribution
	- non-contact
	- contact onset
	- sustained contact
	- contact release