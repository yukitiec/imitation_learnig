## Start ACT training
- **convet**
```bash
python3 scripts/launch.py training --keep

# convert all the data
act_runner convert \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --split all
  
# convert training data
act_runner convert \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --split train

#convert only validation
python3 scripts/launch.py training -- \
  act_runner convert \
  --config \
  /workspace/src/act_pkg/config/dataset.yaml \
  --split validation
```
- **training**
```bash
# if overwrite the json file
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner train \
  --config \
  /workspace/src/act_pkg/config/train_act.yaml \
  --seed 2 \
  --overwrite

# Not overwrite the existing file
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner train \
  --config \
  /workspace/src/act_pkg/config/train_act.yaml \
  --seed 2 
```
- **train five ensemble models with five seeds**
```bash
python3 scripts/launch.py \
  training \
  --name imitation_training_seeds 
  --keep
# inside docker image
for seed in 0 1 2
do
    act_runner train \
    --config \
    /workspace/src/act_pkg/config/train_act.yaml \
    --seed "${seed}" \
	--overwrite
done

## Select the best model based on the training loss
act_runner train \
  --config /workspace/src/act_pkg/config/train_act.yaml \
  --seed 0 \
  --select-best-only
```
- **Offline evaluation**
```bash
python3 scripts/launch.py training -- \
	act_runner evaluate \
	--config /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml
```
- **Training stats by Wandb**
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

## Start ACT deployment
### AsyncACT implementations
The adapter now:
- Uses one GPU worker.
- Separates inference from action publication.
- Supports prefetch_remaining=0.
- Supports positive prefetch thresholds.
- Rejects temporal-ensembling checkpoints.
- Discards stale action prefixes at chunk handoff.
- Reports the number of discarded actions.
- Important limitation: 
```text
The current handoff implementation uses processed-observation tick indices rather than a fully validated wall-clock scheduler. It is suitable for software testing, but its timing behavior must be validated before physical deployment.
```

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
  camera_pipeline.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  consumer_config:=/workspace/src/cam_pkg/config/display_logger_qos.yaml \
  enable_logger:=true \
  enable_display:=true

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

## Build Docker image
```bash
## build both training and inference
cd ~/imitation_ws && ./scripts/build_images.sh

# Build training docker image
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.training \
  --tag imitation-training:latest \
  .

# build runtime docker image
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.runtime \
  --tag imitation-runtime:latest \
  .

```

## Build ROS workspace
```bash
cd ~/imitation_ws && python3 scripts/launch.py runtime --name imitation_runtime_build --keep

set +u && source /opt/ros/humble/setup.bash && set -u
# build
cd /workspace 
## Optional
rm -rf \
  build/act_pkg \
  build/cam_pkg \
  install/act_pkg \
  install/cam_pkg

#build
colcon build \
  --symlink-install \
  --packages-select \
  ur_pkg \
  cam_pkg \
  act_pkg \
  --event-handlers console_direct+
# source
cd /workspace
set +u
source /opt/ros/humble/setup.bash
source /workspace/install/setup.bash
set -u
```