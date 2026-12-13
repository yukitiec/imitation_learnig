# flow_pkg: installation and command list

**Status:** initial integration implementation. 
- The network is an original conditional flow-matching baseline, not the exact HRI-EU affordance model.

## Rebuild images only if required

```bash
cd ~/imitation_ws
./scripts/build_images.sh
python3 scripts/launch.py training --name imitation_training_flow --keep
python3 scripts/launch.py runtime --name imitation_runtime_flow --keep
```

## Launch Docker Image
```bash
#training
cd ~/imitation_ws && python3 scripts/launch.py \
  training \
  --name imitation_training_touch \
  --keep

# runtime
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep
```

## ROS package build (runtime container)

```bash
# inside the docker image
cd /workspace 
set +u && source /opt/ros/humble/setup.bash && set -u
colcon build --symlink-install --packages-select act_pkg touch_pkg diffusion_pkg flow_pkg cam_pkg ur_pkg --event-handlers console_direct+
set +u source /workspace/install/setup.bash && set -u
ros2 pkg executables flow_pkg
```

## Reuse datasets

```bash
## dataset from raw to lerobot-compatible datast
diffusion_runner convert --config /workspace/src/act_pkg/config/dataset.yaml --split all
# force-included dataset
diffusion_runner force-convert --config /workspace/src/touch_pkg/config/dataset_force_act.yaml --split all
```

## Train (training container)

```bash
## Baseine smoke training
flow_runner train --config /workspace/src/flow_pkg/config/train_baseline.yaml --seed 0 --max-steps 10 --overwrite
## Full baseline training
flow_runner train --config /workspace/src/flow_pkg/config/train_baseline.yaml --seed 0 --overwrite

# Full Force-conditioned Conditional Flow matching
flow_runner train --config /workspace/src/flow_pkg/config/train_force.yaml --seed 0 --overwrite

# Force-dreaming CFM
flow_runner train --config /workspace/src/flow_pkg/config/train_force_dreaming.yaml --seed 0 --overwrite

for seed in 0 1 2; do
  flow_runner train --config /workspace/src/flow_pkg/config/train_baseline.yaml --seed "$seed" --overwrite
done

flow_runner train --config /workspace/src/flow_pkg/config/train_baseline.yaml --seed 0 --overwrite && flow_runner train --config /workspace/src/flow_pkg/config/train_force.yaml --seed 0 --overwrite && flow_runner train --config /workspace/src/flow_pkg/config/train_force_dreaming.yaml --seed 0 --overwrite
```

## Evaluate (training container)

```bash
# Baseline
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml

# Force-conditioned
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force.yaml

# Force-dreaming
flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml


flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml && flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force.yaml && flow_runner evaluate --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml
```

## Physically disabled runtime

```bash
ros2 topic hz /camera/synchronized_images
ros2 topic hz /q_robot
ros2 topic hz /ur_ft
ros2 run flow_pkg flow_infer --ros-args --params-file /workspace/src/flow_pkg/config/deploy_baseline.yaml
# or select one:
ros2 run flow_pkg flow_infer --ros-args --params-file /workspace/src/flow_pkg/config/deploy_force.yaml
ros2 run flow_pkg flow_infer --ros-args --params-file /workspace/src/flow_pkg/config/deploy_force_dreaming.yaml
```

## Monitor / reset

```bash
ros2 topic echo /learning_controller/status
ros2 topic hz /learned_qdot_raw
ros2 topic echo /learning_uncertainty
ros2 service call /flow_policy/reset std_srvs/srv/Trigger '{}'
```

**Do not arm** until image QoS, state timing, output units, physical action limits, inference deadlines and trained policy quality have been verified. The unchanged `act_runner filter` is the downstream command filter, but the flow model must first be validated in a physically disabled test.

## Deployment by moving robot
- Launch Dockere Image
```bash
# on building
cd ~/imitation_ws && ./run_imitation.sh

# on deployment
cd ~/imitation_ws && ./start_imitation_tmux.sh
```

```bash
# Terminal 1
ros2 run ur_pkg ur_driver_node --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml

# Terminal 2: one diffusion configuration
# Asynchronous version
# Baseline Flow Matching (CFM)
ros2 run flow_pkg flow_infer \
  --ros-args \
  --params-file \
  /workspace/src/flow_pkg/config/deploy_baseline.yaml

# Force-conditioned CFM
ros2 run flow_pkg flow_infer \
  --ros-args \
  --params-file \
  /workspace/src/flow_pkg/config/deploy_force.yaml

# Force Dreaming CFM
ros2 run flow_pkg flow_infer \
  --ros-args \
  --params-file \
  /workspace/src/flow_pkg/config/deploy_force_dreaming.yaml

# Terminal 3 : monitor the protocol
ros2 topic echo \
  /learning_controller/status

## Important fields
#queue_remaining=5, worker_running=false
#queue_remaining=4, worker_running=false
#queue_remaining=3, worker_running=false
#queue_remaining=2, worker_running=true
#queue_remaining=1, worker_running=true
#queue_remaining=0, worker_running=true or false
#queue_remaining=5, worker_running=false


# Terminal 4: unchanged model-independent filter
act_runner filter --ros-args --params-file /workspace/src/act_pkg/config/deploy_act.yaml

# Terminal 5 : dashboard and camera handling
ros2 launch cam_pkg \
  camera_pipeline.launch.py \
  camera_config:=/workspace/src/cam_pkg/config/cam_publish_runtime.yaml \
  consumer_config:=/workspace/src/cam_pkg/config/display_logger_qos.yaml \
  enable_logger:=true \
  enable_display:=false
```

- Terminal 6 : 
	- Reset policy queues, and force calibration for force modes:
```bash
ros2 service call /diffusion_policy/reset std_srvs/srv/Trigger "{}"
```

	- Arm only after status is healthy and raw actions are finite:
```bash
ros2 service call /learning_controller/reset_stop std_srvs/srv/Trigger "{}"
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: true}"
```
	- Disarm:
```bash
ros2 service call /learning_controller/arm std_srvs/srv/SetBool "{data: false}"
```

## Known integration limitations

1. (DONE) The training data bridge assumes LeRobot `observation.images.left/right`, `observation.state`, and `action` keys and matching `delta_timestamps`. Verify these against your installed LeRobot dataset metadata.
2. The flow model uses raw state/action values; production parity with Diffusion requires explicitly transferring dataset normalization statistics to inference. **Do not use robot-enabled deployment until this is implemented and validated.**
> Does this mean that I should not standardize the input? LeRobot-based implementation does MEAN_SD normalization internally, so I just send raw information to the model. 
3. (DONE in `\touch_pkg`) Force-dreaming targets are future six wrench channels from the 12D state. Verify the force dataset is calibrated and that episode boundaries and padding are masked. This initial training code does not mask padded future targets.
4. The training and runtime rate must match. Current YAML uses 60 Hz target samples and 20 Hz publication, which time-stretches the learned trajectory. Train 20 Hz targets or implement a correct 60 Hz action consumer before physical deployment.
> I will use 60 Hz in runtime to prevent action streching. To this end, I will increase n_action_steps from 6 to 12 (0.2 sec)
5. Evaluation is a development protocol; it does not yet provide episode-disjoint split enforcement, pairwise sample distance, joint reconstruction, or contact-phase metrics.
> Future work.
6. The implementation is not the exact HRI-EU architecture. The upstream repo was available through public README only; its local source tree was not mounted in this environment.
> Got it.



## Backgournd of Conditional Flow Matching

### Model
- The flow-matching objective is:
$$
x_t=(1-t)x_0+tx_1
\mathcal{L}_{FM}
=
\mathbb{E}
\left[
\left\|
v_\theta(x_t,t,o)
-
(x_1-x_0)
\right\|^2
\right]
$$

where:

- $x_0$			: Gaussian noise
- $x_1$			: demonstration action trajectory
- $o$			: image and robot-state observations
- $v_\theta$	: learned conditional velocity field

## File Structure
```text
flow_pkg/
├── flow_pkg/
│   ├── __init__.py 		(DONE)
│   ├── data.py 			(DONE)
│   └── inference_node.py	(DONE)
│   ├── model.py			(DONE)
│   ├── observation_buffer.py	(DONE)
│   ├── policy_adapter.py	(DONE)
│   ├── runner.py			(DONE)
├── config/
│   ├── train_baseline.yaml			(DONE)
│   ├── train_force.yaml			(DONE)
│   ├── train_force_dreaming.yaml	(DONE)
│   ├── evaluate_baseline.yaml		(DONE)
│   ├── evaluate_force.yaml			(DONE)
│   ├── evaluate_force_dreaming.yaml	(DONE)
│   ├── deploy_baseline.yaml		(DONE)
│   ├── deploy_force.yaml			(DONE)
│   └── deploy_force_dreaming.yaml	(DONE)
├── resource/ 						(DONE)
├── package.xml 					(DONE)
├── setup.py						(DONE)
└── setup.cfg						(DONE)
```

## Implementation Details

### Normalization Architecture
```text
ROS observation buffers
    |
    | q_robot: physical joint positions
    | F/T: calibrated physical wrench
    | RGB: image values
    v
FlowPolicy
    |
    +-- Normalize observation.state
    |      (state - mean) / std
    |
    +-- Encode RGB observations
    |
    +-- Conditional flow matching
    |      Predict normalized action trajectory
    |
    +-- Denormalize predicted actions
    |      action * std + mean
    v
Physical joint velocities [rad/s]
    |
    v
Existing ACT command filter
```

### Runtime FLow
```text
/camera/synchronized_images
/q_robot
/ur_ft (force variants)
        |
        v
ACT / Touch ObservationBuffer
        |
        v
AsyncFlowPolicyAdapter
        |
        v
FlowInferenceNode
        |
        +--> /learned_qdot_raw
        +--> /learning_uncertainty
        +--> /learning_controller/status
        |
        v
Existing ACT command filter
```

**Component	Implementation**
-Baseline flow model	
	- Conditional flow-matching objective
- Force-conditioned model	
	- 12D state input
- Force-dreaming model	
	- Auxiliary future F/T prediction head
- Training	
	- AdamW, checkpoint saving, seed selection
- Evaluation	
	- Fixed-noise sampling, MAE, sample variation, latency
- Deployment	
	- Asynchronous action queue and GPU worker
- ROS integration	
	- Reuses ACT/touch observation buffers
- Dependencies	
	- Separate training/runtime additions


