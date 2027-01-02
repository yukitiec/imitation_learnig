# Diffuision policy commands.
 
- **Start docker image**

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

**Baseline data reuse**
- data convertion from raw data, `data.csv`:
- ~/imitation_ws/datasets/raw/ -> ~/imitation_ws/datasets/lerobot/
```bash
diffusion_runner convert --config /workspace/src/act_pkg/config/dataset.yaml --split all
```
Force data reuse:
- ~/imitation_ws/datasets/raw/ -> - ~/imitation_ws/datasets/touch_step07
```bash
diffusion_runner force-convert --config /workspace/src/touch_pkg/config/dataset_force_act.yaml --split all --overwrite

#If don't wanna overwrite the data
diffusion_runner force-convert --config /workspace/src/touch_pkg/config/dataset_force_act.yaml --split all
```

## Training
- Investigate the number of inference steps for DDIM
	- **sample quality** versus **inference latency**
	- Diffusion Policy will execute `num_inference_steps` denoising iterations per action prediction cycle.
		- DDIM 4 steps
		- DDIM 8 steps
		- DDIM 16 steps

Baseline DP smoke/full:
- use only proprioception (q_robot) & image
- training model
```bash
# if do not want to overwrite the model, remove --overwrite, but should not use the same seed.

# smoke test
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml --seed 1 --max-steps 10 --overwrite

# full test.
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml --seed 0 --overwrite

# Full baseline ensemble
for seed in 0 1 2
do
  diffusion_runner train \
    --config \
    /workspace/src/diffusion_pkg/config/train_diffusion.yaml \
    --seed "${seed}" \
    --overwrite
done

## select best model
diffusion_runner train \
  --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml \
  --seed 0 \
  --select-best-only
```

- **Force-conditioned DP**:
- Force is injected to the input
```bash
# Full
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_force_diffusion.yaml --seed 0 --overwrite

# ensemble
for seed in 0 1 2
do
  diffusion_runner train \
    --config \
    /workspace/src/diffusion_pkg/config/train_force_diffusion.yaml \
    --seed "${seed}" \
    --overwrite
done

## select best model
diffusion_runner train \
  --config /workspace/src/diffusion_pkg/config/train_force_diffusion.yaml \
  --seed 0 \
  --select-best-only
```
- **Force-dreaming DP**:
- Force is predicted based on MLP(512,512) force head on top of action (U-Net).
```bash
# full with lambda_force = 0.05
diffusion_runner dream-train --config /workspace/src/diffusion_pkg/config/train_force_dreaming_diffusion.yaml --lambda-force 0.05 --seed 0 --max-steps 10 --overwrite

# force lambda sweeping
for lambda_force in 0.01 0.05 0.1
do
  for seed in 0 
  do
    diffusion_runner dream-train \
      --config \
      /workspace/src/diffusion_pkg/config/train_force_dreaming_diffusion.yaml \
      --lambda-force "${lambda_force}" \
      --seed "${seed}" \
      --overwrite
  done
done
```

### Force-dreaming integration
- Converted image-feature compatibility.
- Pretrained policy image-feature compatibility.
- Shared visual encoder structure.
- Augmented training episode resolution.
- Its auxiliary force head receives global conditioning from the Diffusion Policy model, which includes the visual and proprioceptive observations.
- The force prediction target remains:
$$
\hat F_{t+1:t+H}
$$
- The optical-flow features contribute through the shared conditioning representation.

## Evaluation:
- Fair comparison requires one of these protocols:
	- fixed noise per validation sample;
	- average over multiple noise seeds;
	- report both action error and sample diversity.
- The provided initial evaluator resets the action queue but does not yet inject a fixed noise tensor. 
- Before treating its numbers as final paper results, extend it to use deterministic DDIM noise.
- Recommended final protocol:
	- 5 fixed noise seeds per validation frame
	- mean action error
	- best-of-5 action error
	- prediction standard deviation
	- pairwise sample distance
- This is materially different from deterministic ACT evaluation.

```bash
# 1. Baseline Diffusion Policy (2 protocols, 5 fixed DDIM noise seeds)
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml

# 2. Force-Conditioned Diffusion Policy
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml

# 3. Force-Dreaming Diffusion Policy (runs two-protocol action + isolated chunked wrench eval)
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml

# Optional: standalone wrench evaluation (both chunked and one_step t+1)
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  diffusion_runner wrench-evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml \
  --wrench-mode all

# 4. Formulation-level comparison within Diffusion Policy
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  diffusion_runner compare \
  --eval-dirs \
    /workspace/outputs/diffusion/baseline/evaluation_two_protocols \
    /workspace/outputs/diffusion/force_conditioned/evaluation_two_protocols \
    /workspace/outputs/diffusion/force_dreaming/lambda_0.1/evaluation_two_protocols \
  --output-dir /workspace/outputs/comparisons/diffusion_formulations \
  --protocol chunked_replay \
  --level frame

# 5. Cross-backbone comparison (e.g., ACT vs Diffusion baseline)
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  diffusion_runner compare \
  --eval-dirs \
    /workspace/outputs/act/batting_v1/evaluation_two_protocols \
    /workspace/outputs/diffusion/baseline/evaluation_two_protocols \
  --output-dir /workspace/outputs/comparisons/baseline_act_vs_diffusion \
  --protocol chunked_replay \
  --level frame
```

## Deployment
- Launch Dockere Image
```bash
# on building
cd ~/imitation_ws && ./run_imitation.sh

# on deployment
cd ~/imitation_ws && ./start_imitation_tmux.sh
```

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

### Diffusion Policy real-robot deployment

Build once in runtime:
```bash
set +u && source /opt/ros/humble/setup.bash && set -u

cd /workspace && colcon build \
  --symlink-install \
  --packages-select \
  ur_pkg \
  cam_pkg \
  act_pkg \
  touch_pkg \
  diffusion_pkg \
  --event-handlers console_direct+

set +u && source /opt/ros/humble/setup.bash && source /workspace/install/setup.bash &&set -u
```

- Preflight:
```bash
ros2 topic hz /q_robot
ros2 topic hz /camera/synchronized_images
ros2 topic hz /ur_ft   # force variants only
```

Physically-disabled inference, select exactly one:
```bash
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_baseline.yaml
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_force.yaml
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_force_dreaming.yaml
```

Monitor:
```bash
ros2 topic hz /learned_qdot_raw
ros2 topic echo /learning_controller/status
ros2 topic echo /learning_uncertainty
ros2 topic info /robot_qdot_cmd --verbose
```

Robot-enabled: set `physically_disabled: false`, then start:
```bash
# Terminal 1
ros2 run ur_pkg ur_driver_node --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml

# Terminal 2: one diffusion configuration
# Asynchronous version
# Baseline DP
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_baseline.yaml
# Force-conditioned DP
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_force.yaml
# Force Dreaming
diffusion_runner infer --ros-args --params-file /workspace/src/diffusion_pkg/config/deploy_diffusion_async_force_dreaming.yaml

#terminal 3 : Filter ACT commands
act_runner filter \
  --ros-args \
  --params-file  /workspace/src/act_pkg/config/deploy_act.yaml
  
# Terminal 4: Dashboard, synchronized camera publishing, and logging
ros2 launch cam_pkg \
  camera_pipeline.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  consumer_config:=/workspace/src/cam_pkg/config/display_logger_qos.yaml \
  enable_logger:=true \
  enable_display:=true

#terminal 5 : Safe robot enable sequence (after /learning_controller/status shows ft_calibrated=true
#    and /learned_qdot_raw is steady at ~60 Hz)
ros2 service call /learning_controller/reset_stop std_srvs/srv/Trigger "{}"
ros2 service call /ur_driver/reset_software_stop std_srvs/srv/Trigger "{}"
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: true}"
ros2 service call /ur_driver/set_enabled std_srvs/srv/SetBool "{data: true}"
 
# Disarm (immediately stops ur_driver_node speedJ)
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: false}"

```

- Terminal 6 : 
	- Reset policy queues, and force calibration for force modes:
```bash
ros2 service call /diffusion_policy/reset std_srvs/srv/Trigger "{}"
```

### Latency in DP inference
![Real-time DP Inference](DP_deploy_diagram.png)

- latency
```python
started = time.perf_counter()
action, uncertainty = adapter.predict(observation)
latency = time.perf_counter() - started
```
- Even when n_action_steps=6, the current implementation does not sample the next trajectory asynchronously while executing the present chunk.
- The stronger version
```text
execute current chunk
             │
             └── asynchronously generate next chunk
                       │
                       ▼
             swap queues before exhaustion
```
- t =   0 ms  Pop A4; asynchronously start generating B1–B6
- t =  50 ms  Pop A5
- t = 100 ms  Pop A6
- t = 110 ms  B1–B6 become ready
- t = 150 ms  Pop B1
- t = 200 ms  Pop B2
- t = 250 ms  Pop B3
- t = 300 ms  Pop B4; start generating C1–C6

![Async. DP Inference (1st & 2nd)](async_dp_inference.png)
![Async. DP Inference (after 2nd)](async_dp_inference_2.png)
- GPU worker
 	- preprocessing
 	- image/state transfer to CUDA
	- DDIM denoising
	- postprocessing
	- ensemble averaging
	- copy completed chunk to CPU
- CPU ROS thread
	- copy latest observation
	- poll worker Future
	- pop one NumPy action
	- publish action and uncertainty

```text
State	Meaning
PREFILLING	Initial chunk is being generated
INFERENCE_OK_DISABLED	Action published while physically disabled
INFERENCE_OK_RAW_ONLY	Action published for the downstream filter
SAMPLING_OVERRUN	Last GPU sampling exceeded the configured 150 ms limit
HANDOFF_MISSED	Current queue emptied before the next chunk completed
INFERENCE_BLOCKED	Stale input, calibration, shape, or policy error
```

- DP may regenerate a chunk only every n_action_steps, 
- but regeneration latency can be hundreds of milliseconds. 
- Measure status `latency_ms`; 
- use DDIM 4 or 8 inference steps if 16 steps exceeds the watchdog.

- The adapter calls select_action() every control tick, 
- but LeRobot Diffusion Policy only performs a new trajectory sample when its internal action queue is empty. 
- It then executes n_action_steps sequential actions.

With:

- n_action_steps: 6
- inference_rate_hz: 20
- the policy regenerates approximately every:
	- 6 / 20 = 0.3 seconds

- The intervening action selections should be inexpensive queue pops.
- However, the regeneration tick may take substantially longer because it executes multiple denoising U-Net passes. 
- The provided configurations start with:
	- maximum_inference_age_sec: 0.50
- This is suitable for physically disabled profiling, not necessarily robot control.
```text
Measure:

{
  "latency_ms": ...
}
```
- in /learning_controller/status.

- If 16-step DDIM sampling exceeds the acceptable watchdog:
	- train or configure an 8-step inference policy;
	- then test 4 steps;
	- compare offline action error and physical performance;
	- tighten maximum_inference_age_sec only after observing normal latency.
- Do not simply raise the latency limit to hide periodic 500 ms stalls.

### Limitations
3. Dataset rate versus control rate

Cnverted datasets appear to use approximately 60 Hz, while deployment publishes at 20 Hz. Consecutive predicted actions in the model were trained approximately 16.7 ms apart, but deployment applies them 50 ms apart.

That is a separate temporal mismatch from sampling latency.

You should eventually do one of the following:

- train the Diffusion Policy action deltas at 20 Hz;
- downsample demonstrations to 20 Hz;
- or select every third predicted action for 20 Hz control.

- Do not change this simultaneously with the asynchronous prefetch test. First validate the scheduler physically disabled, then evaluate the action-rate correction separately.