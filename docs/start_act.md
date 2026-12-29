## Start ACT training

- **Convert**
```bash
python3 scripts/launch.py training --keep

# Convert all data
act_runner convert \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --split all

# Convert training data only
act_runner convert \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --split train

# Convert validation data only (one-shot container run)
python3 scripts/launch.py training -- \
  act_runner convert \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --split validation
```

- **Training**
```bash
# Overwrite existing run directory
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner train \
  --config /workspace/src/act_pkg/config/train_act.yaml \
  --seed 2 \
  --overwrite

# Do not overwrite existing run directory
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner train \
  --config /workspace/src/act_pkg/config/train_act.yaml \
  --seed 2
```

- **Train ensemble models across multiple seeds**
```bash
python3 scripts/launch.py \
  training \
  --name imitation_training_seeds \
  --keep

# Inside Docker container (use `0 1 2 3 4` for a 5-seed ensemble)
for seed in 0 1 2
do
  act_runner train \
    --config /workspace/src/act_pkg/config/train_act.yaml \
    --seed "${seed}" \
    --overwrite
done

# Select the best checkpoint based on training loss
act_runner train \
  --config /workspace/src/act_pkg/config/train_act.yaml \
  --seed 0 \
  --select-best-only
```

- **Offline evaluation (single checkpoint, 24 episodes, two protocols)**
```bash
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner evaluate \
  --config /workspace/src/act_pkg/config/evaluate_act_two_protocols.yamlc
```

- **Cross-formulation & inter-model comparison (`evaluation_compare.py`)**
```bash
# 1. Model-formulation comparison within one backbone
#    (e.g., baseline vs. wrench_conditioned vs. wrench_dreaming)
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner compare \
  --eval-dirs \
    /workspace/outputs/act/batting_v1_baseline/evaluation_two_protocols \
    /workspace/outputs/touch/batting_v1_wrench_cond/evaluation_two_protocols \
    /workspace/outputs/touch/batting_v1_wrench_dream/evaluation_two_protocols \
  --output-dir /workspace/outputs/comparisons/act_formulations \
  --protocol chunked_replay \
  --level frame

# 2. Full inter-model comparison across backbones (ACT, Touch, Diffusion, Flow)
#    Generates:
#      - formulation_comparison/          (within each backbone)
#      - inter_model_same_formulation/    (same formulation across backbones)
#      - inter_model_best/                (best formulation per backbone)
#      - comparison_summary.csv
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner compare \
  --eval-dirs \
    /workspace/outputs/act/batting_v1_baseline/evaluation_two_protocols \
    /workspace/outputs/touch/batting_v1_wrench_cond/evaluation_two_protocols \
    /workspace/outputs/touch/batting_v1_wrench_dream/evaluation_two_protocols \
    /workspace/outputs/diffusion/batting_v1_baseline/evaluation_two_protocols \
    /workspace/outputs/diffusion/batting_v1_wrench_cond/evaluation_two_protocols \
    /workspace/outputs/diffusion/batting_v1_wrench_dream/evaluation_two_protocols \
    /workspace/outputs/flow/batting_v1_baseline/evaluation_two_protocols \
    /workspace/outputs/flow/batting_v1_wrench_cond/evaluation_two_protocols \
    /workspace/outputs/flow/batting_v1_wrench_dream/evaluation_two_protocols \
  --output-dir /workspace/outputs/comparisons/all_models_chunked \
  --protocol chunked_replay \
  --level frame \
  --selection-metric ee_position_mm \
  --selection-window hitting_pm2s

# 3. Episode-balanced comparison for teacher_forced protocol (inside container)
act_runner compare \
  --eval-dirs \
    /workspace/outputs/act/batting_v1_baseline/evaluation_two_protocols \
    /workspace/outputs/diffusion/batting_v1_baseline/evaluation_two_protocols \
    /workspace/outputs/flow/batting_v1_baseline/evaluation_two_protocols \
  --output-dir /workspace/outputs/comparisons/baseline_teacher_forced_ep \
  --protocol teacher_forced \
  --level episode
```

- **Training stats by W&B**
```bash
# Inspect the W&B log
grep -R -E \
  'View run at|View project at|wandb.ai|project|entity' \
  ~/imitation_ws/outputs/act/batting_v1/seed_2/wandb \
  --exclude='*.wandb' \
  2>/dev/null

# Links are usually shown at the tail:
#   View run at: [https://wandb.ai/](https://wandb.ai/)<entity>/<project>/runs/<run_id>
```

---

## Start ACT deployment

### AsyncACT implementation notes
The refactored runtime adapter:
- Uses a single dedicated GPU worker thread for all PyTorch/CUDA calls.
- Separates asynchronous policy inference from nominal 60 Hz action publication.
- Supports `prefetch_remaining = 0` as well as positive thresholds with adaptive P95 latency prefetching (`N_p^eff`).
- Rejects temporal-ensembling checkpoints (`temporal_ensemble_coeff != None`).
- Discards stale action prefixes (`k_stale`) at chunk handoff and reports `discarded_prefix`, `total_discarded`, and `effective_prefetch_threshold`.
- Applies L2 transition-jump rejection (`max_transition_jump`) and cubic smoothstep blending (`blend_steps`) across overlapping chunks.
- Important limitation:
```text
Plans are anchored to monotonic observation-receipt time rather than hardware-calibrated camera exposure timestamps. Timing and smoothstep handoffs must be validated in dry-run mode (physically_disabled: true, start_armed: false) before physical deployment.
```

```bash
cd ~/imitation_ws && ./start_imitation_tmux.sh

# Terminal 1: Run UR5e driver
ros2 run ur_pkg ur_driver_node \
  --ros-args \
  --params-file /workspace/src/ur_pkg/config/ur_driver.yaml

# Terminal 2: AsyncACT inference node (RGB or RGB+DIS optical flow)
act_runner infer \
  --ros-args \
  --params-file /workspace/src/act_pkg/config/deploy_act.yaml

# Terminal 3: Command safety filter node (watchdog, LPF, vel/accel limits)
act_runner filter \
  --ros-args \
  --params-file /workspace/src/act_pkg/config/deploy_act.yaml

# Terminal 4: Dashboard, synchronized camera publishing, and logging
ros2 launch cam_pkg \
  camera_pipeline.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  consumer_config:=/workspace/src/cam_pkg/config/display_logger_qos.yaml \
  enable_logger:=true \
  enable_display:=false

# Terminal 5: Policy reset & filter arm/disarm controls
# Step 5a: Clear any prior latched stops
ros2 service call /learning_controller/reset_stop std_srvs/srv/Trigger "{}"
ros2 service call /ur_driver/reset_software_stop std_srvs/srv/Trigger "{}"

# Step 5b: Arm the ACT command filter (starts 100 Hz /learning_controller/armed=true)
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: true}"

# Step 5c: Explicitly enable UR5e speedJ streaming
ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool "{data: true}"

# Disarm (stop robot command output)
ros2 service call \
  /learning_controller/arm \
  std_srvs/srv/SetBool \
  "{data: false}"

# Terminal 6: Monitor topic rates and runtime telemetry
ros2 topic hz /q_robot
ros2 topic hz /camera/synchronized_images
ros2 topic hz /learned_qdot_raw
ros2 topic hz /robot_qdot_cmd
ros2 topic echo /learning_controller/status
ros2 topic echo /learning_controller/filter_status
```

---

## Build Docker images

```bash
# Build both training and runtime images
cd ~/imitation_ws && ./scripts/build_images.sh

# Build training Docker image
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.training \
  --tag imitation-training:latest \
  .

# Build runtime Docker image
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.runtime \
  --tag imitation-runtime:latest \
  .
```

---

## Build ROS workspace

```bash
cd ~/imitation_ws && python3 scripts/launch.py runtime --name imitation_runtime_build --keep

set +u && source /opt/ros/humble/setup.bash && set -u
cd /workspace

# Optional clean rebuild
rm -rf \
  build/act_pkg \
  build/cam_pkg \
  install/act_pkg \
  install/cam_pkg

# Build packages
colcon build \
  --symlink-install \
  --packages-select \
    ur_pkg \
    cam_pkg \
    act_pkg \
  --event-handlers console_direct+

# Source workspace
cd /workspace && set +u && source /opt/ros/humble/setup.bash && source /workspace/install/setup.bash && set -u
```