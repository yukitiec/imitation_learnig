# Overall
- Hugging Face LeRobot currently provides standardized robot datasets, ACT, training infrastructure, and Hub integration.

## Design Decisions
- Two docker images
### imitation-training
- What is included
	- CUDA 11.8 development base;
	- PyTorch with CUDA 11.8 wheels;
	- LeRobot with dataset/training extras;
	- requirements_train.txt;
	- FFmpeg;
	- Git LFS;
	- TensorBoard and other packages from your training requirements.

- It intentionally excludes:
	- ROS 2;
	- XIMEA SDK;
	- RealSense ROS;
	- ur_rtde;
	- DynamixelSDK;
	- MuJoCo;
	- X11 forwarding.

### imitation-runtime
- What is included
	- ROS 2 Humble;
	- PyTorch CUDA 11.8;
	- LeRobot;
	- XIMEA SDK;
	- RealSense ROS wrapper;
	- OpenCV and cv_bridge;
	- ur_rtde;
	- requirements.txt;
	- ROS build tools.

- It intentionally excludes:
	- DynamixelSDK;
	- GELLO hardware dependencies;
	- MuJoCo;
	- X11 forwarding.

### PyTorch and CUDA selection
```text
torch==2.6.0
torchvision==0.21.0
torchaudio==2.6.0
CUDA 11.8 wheels
```


# Workspace Architecture
```text
~/imitation_ws/
├── .dockerignore
│
├── docker/
│   ├── Dockerfile.runtime
│   └── Dockerfile.training
│
├── scripts/
│   ├── build_images.sh
│   ├── container_entrypoint.sh
│   └── launch.py
│
├── external/
│   └── lerobot/
│
├── src/
│   ├── ur_pkg/
│   ├── cam_pkg/
│   └── act_pkg/
│
├── datasets/
├── outputs/
│
├── requirements.txt
├── requirements_dev.txt
└── requirements_train.txt
```

```
~/imitation_ws/
├── src/
│   ├── ur_pkg/
│   ├── cam_pkg/
│   │
│   ├── act_pkg/
│   │   ├── act_pkg/
│   │   │   ├── __init__.py
│   │   │   ├── runner.py
│   │   │   ├── dataset_converter.py
│   │   │   ├── train_act.py
│   │   │   ├── evaluate_act.py
│   │   │   ├── inference_node.py
│   │   │   ├── observation_buffer.py
│   │   │   └── policy_adapter.py
│   │   ├── config/
│   │   │   ├── dataset.yaml
│   │   │   ├── train_act.yaml
│   │   │   └── deploy_act.yaml
│   │   ├── launch/
│   │   │   └── act_deployment.launch.py
│   │   ├── package.xml
│   │   ├── setup.cfg
│   │   └── setup.py
│   │
│   ├── touch_pkg/
│   │   └── implement only after ACT works
│   │
│   ├── diffusion_pkg/
│   │   └── implement only after ACT works
│   │
│   └── safety_filter_pkg/
│       └── implement after model deployment
│
├── external/
│   ├── lerobot/
│   ├── act/
│   ├── touch_dreaming/
│   └── flow_matching/
│
├── datasets/
│   ├── raw/
│   │   └── episode_000001/
│   └── lerobot/
│
├── outputs/
│   ├── act/
│   ├── touch/
│   └── flow_matching/
│
├── docker/
│   ├── Dockerfile.runtime
│   └── Dockerfile.training
│
├── requirements-runtime.txt
├── requirements-training.txt
└── scripts/
```

# Implementation procedure
- I will start from **Phase 0** to **Phase 7** one by one.

**Phase 0**
- (DONE) Step 0 Docker image creation.
`Dockerfile` 
`.docker_ignore` 
`scripts/container_entrypoint.sh` 
`scripts/launch.py`
`requirements.txt` : done
`requirements_dev.txt` : Done
`requirements_train.txt` : Done
- [lerobot](https://huggingface.co/docs/lerobot/en/installation)
```bash
mkdir -p ~/imitation_ws/external

cd ~/imitation_ws/external

git clone \
  https://github.com/huggingface/lerobot.git

cd lerobot

git checkout <tested-commit>

# Install relevant extras
python3 -m pip install \
  --no-cache-dir \
  --editable \
  ".[dataset,training]"
```
- Regarding this, you are right but I want to add `runner.py` for each model, to make it easy to manage both offline trainingand online inference. What do you think? Please refactor the docker file according to the current custom. These three are necessary for online deployment, but the following three are unnecessary: DynamixelSDK, X11, and MuJoCo.
```text
The training image does not need:
XIMEA SDK;
RealSense ROS;
ur_rtde;
```

**Phase 1**
- Step 1  Freeze and validate raw demonstrations
	- Expected LeRobot Datasets
```python
features = {
    "observation.state": {
        "dtype": "float32",
        "shape": (6,),
        "names": {
            "axes": [
                "shoulder_pan",
                "shoulder_lift",
                "elbow",
                "wrist_1",
                "wrist_2",
                "wrist_3",
            ],
        },
    },
    "observation.ee_pose": {
        "dtype": "float32",
        "shape": (7,),
        "names": {
            "axes": [
                "x",
                "y",
                "z",
                "qx",
                "qy",
                "qz",
                "qw",
            ],
        },
    },
    "observation.ee_twist": {
        "dtype": "float32",
        "shape": (6,),
        "names": {
            "axes": [
                "vx",
                "vy",
                "vz",
                "wx",
                "wy",
                "wz",
            ],
        },
    },
    "observation.ft": {
        "dtype": "float32",
        "shape": (6,),
        "names": {
            "axes": [
                "fx",
                "fy",
                "fz",
                "tx",
                "ty",
                "tz",
            ],
        },
    },
    "observation.images.left": {
        "dtype": "video",
        "shape": (3, 480, 640),
        "names": [
            "channels",
            "height",
            "width",
        ],
    },
    "observation.images.right": {
        "dtype": "video",
        "shape": (3, 480, 640),
        "names": [
            "channels",
            "height",
            "width",
        ],
    },
    "action": {
        "dtype": "float32",
        "shape": (6,),
        "names": {
            "axes": [
                "shoulder_pan_velocity",
                "shoulder_lift_velocity",
                "elbow_velocity",
                "wrist_1_velocity",
                "wrist_2_velocity",
                "wrist_3_velocity",
            ],
        },
    },
}
```

- Step 2  Convert raw episodes to LeRobotDataset
**Phase 2**
- Step 3  Train ACT
- image will be downsampled from 1024-by-1024 to 512-by-512.
	- or maybe adjusted to 
	- Common capture sizes: 640×480 is a standard baseline across RGB cameras for overhead and workspace views, while some setups use 360×640 across dual overhead and wrist/gripper feeds
```yaml
dataset:
  fps: 60
  cameras:
    - left
    - right

policy:
  type: act

  observation_horizon: 1

  # 30 frames = 0.5 s at 60 FPS.
  chunk_size: 30

  # Execute only a short prefix before replanning.
  execution_horizon: 6

  state_dim: 6
  action_dim: 6

  use_ee_pose: false
  use_ee_twist: false
  use_ft: false

training:
  batch_size: 16
  learning_rate: 0.0001
  weight_decay: 0.0001
  steps: 100000

  log_every_steps: 100
  evaluate_every_steps: 5000
  checkpoint_every_steps: 5000

  device: cuda
  precision: bf16

output:
  directory: /gello/outputs/act/batting_v1
```
- Step 4  Evaluate ACT offline
$$
\mathrm{MAE}_i = \frac{1}{N} \sum_t \left| \hat{\dot q}_i(t)-\dot q_i(t) \right|
$$
and 
- per-joint MAE
- per-joint RMSE
- chunk consistency
- maximum predicted velocity
- velocity-limit violation rate
- acceleration-limit violation rate
- inference latency

- For uncertainty about ACT
	- Train five models and for each action dimension
$$
\mu_i = \frac{1}{M} \sum_m \dot q_i^{(m)} \\

\sigma_i = \sqrt{ \frac{1}{M-1} \sum_m \left( \dot q_i^{(m)}-\mu_i \right)^2 }
$$
- Start with cautionus uncertainty of $σ_i > 0.03 rad/s$.

**Phase 3**
- Step 5  Deploy ACT in ROS 2 with the robot physically disabled
- Step 6  Deploy ACT at reduced velocity
	- Depolyment architecture
```text
XIMEA pair
/q_robot
/robot_ee_pose
/robot_ee_twist
/ur_ft
        │
        ▼
act_inference_node
        │
        ├── /learned_qdot_raw
        ├── /learning_uncertainty
        └── /learning_controller/status
                 │
                 ▼
learned_safety_controller
                 │
                 ├── watchdog
                 ├── velocity limits
                 ├── acceleration limits
                 ├── joint limits
                 ├── uncertainty gating
                 └── later CBF/CLF QP
                 │
                 ▼
        /robot_qdot_cmd
                 │
                 ▼
          URDriverNode
```
	- Initial Deployment Parameters
```yaml
inference_rate_hz: 20.0

maximum_inference_age_sec: 0.10
maximum_image_age_sec: 0.10
maximum_state_age_sec: 0.05

maximum_joint_velocity:
  - 0.03
  - 0.03
  - 0.03
  - 0.05
  - 0.05
  - 0.05

maximum_joint_acceleration:
  - 0.15
  - 0.15
  - 0.15
  - 0.25
  - 0.25
  - 0.25

uncertainty_stop_threshold:
  - 0.03
  - 0.03
  - 0.03
  - 0.05
  - 0.05
  - 0.05
```
**Phase 4**
- This is different from ACT, and newly proposed method, [whose publish repository is open-sourced](https://github.com/chrisyrniu/humanoid-touch-dream).
- Step 7  Add force/torque conditioning
- Step 8  Implement touch-dreaming auxiliary prediction
**Phase 5**
- Step 9  Implement flow-matching action generation
- Context
```text
left image
right image
q_robot
optional ee_pose
optional ft
```
- Target
```text
A ∈ R^(H×6)
```
- Sample
$$
A_0 \sim \mathcal{N}(0,I)
$$
- Interpolate
$$
A_t = (1-t)A_0 + tA_1
$$
- Target vector field
$$
u_t = A_1-A_0
$$
- Train
$$
L_{\mathrm{FM}} = \mathbb E \left[ \|v_\theta(A_t,t,c)-u_t\|^2 \right]
$$
- At inference
$$
\frac{dA_t}{dt} = v_\theta(A_t,t,c)
$$
- Integrate with
	- test with
		- ACT
		- Flow matching, 4 ODE steps
		- Flow matching, 8 ODE steps
		- Flow matching, 16 ODE steps
```text
Euler: 4, 8, 16 steps
midpoint: 4, 8 steps
```
- Evaluation
```text
held-out action error
multimodal coverage
inference latency
control smoothness
physical success rate
```
**Phase 6**
- Step 10 Add optical flow
- Do not overlay flow color directly onto RGB for the first experiment because that destroys some raw color information.
- Use separate inputs
```text
observation.images.left_rgb
observation.images.right_rgb
observation.flow.left
observation.flow.right
```
- Or concatenate : This may be preferrable.
```text
RGB: 3 channels
flow: 2 channels, dx and dy
total: 5 channels per camera
```
- Experimental order
```text
A: current RGB only
B: stacked current and previous RGB
C: RGB + optical flow
D: RGB + flow + force
```
**Phase 7**
- Step 11 Add CBF/CLF safety filtering

$$
\dot q_{\mathrm{safe}} = \arg\min_{\dot q} \frac{1}{2} \|\dot q-\dot q_{\mathrm{learned}}\|_W^2 + \rho\delta^2
$$
subject to
```text
joint velocity limits \\
joint acceleration limits \\
joint position barrier constraints \\
self-collision barrier constraints \\
bat-to-robot barrier constraints \\
workspace obstacle constraints \\
uncertainty-scaled constraints \\
CLF task-progress constraint with slack δ \\
```
- Workspace definition for CBF
- An offline feasible 3D end-effector workspace alone is insufficient for the bat:
	- the same end-effector position can correspond to different orientations;
	- the bat is an extended rigid body;
	- self-collision depends on the complete robot configuration;
	- environmental clearance depends on the swept volume.
- Use configuration-dependent signed-distance constraints:
$$
h_k(q)=d_k(q)-d_{\mathrm{safe}}
$$
- and velocity-level CBF constraints:
$$
\nabla h_k(q)^T\dot q + \alpha h_k(q) \ge 0
$$
- Model the bat as a capsule or a chain of capsules attached to the tool frame.
- For the first version:
```text
robot links: capsules
bat: capsule
ball machine / environment: boxes or capsules
```
- Collision library
```text
hpp-fcl
Pinocchio collision geometry
```

- CLF caution
	- candidate task coordinates
```text
bat sweet-spot position error \\
bat orientation error \\
impact-time error \\
swing-plane error
```

- Use slack on the CLF constraint. 
- Safety CBF constraints should remain hard where possible.

## Phase 0: seup procedure
- give authority to the shell scripts
```bash
cd ~/imitation_ws

chmod +x \
  ~/imitation_ws/scripts/build_images.sh \
  ~/imitation_ws/scripts/container_entrypoint.sh \
  ~/imitation_ws/scripts/launch.py
```
- Clone LeRobot
```bash
mkdir -p ~/imitation_ws/external && cd ~/imitation_ws/external && git clone https://github.com/huggingface/lerobot.git && cd lerobot

# Select and record a tested commit by running this
# git log --oneline
# I tested with the following commit.
git checkout 0b067df57

#Retrieve the commit hash of that version.
#and Save the hash in lerobot.commit.
# This is useful for reproducibility in software development and machine learning experiments.
git rev-parse HEAD \
  > ~/imitation_ws/external/lerobot.commit
```
- Docker image for training
```text
dataset validation
LeRobot conversion
ACT training
offline evaluation
TensorBoard
ensemble experiments
later flow-matching training
```
- Build
```bash
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.training \
  --tag imitation-training:latest \
  .
```
- Docker image for runtime
```text
ROS 2 Humble
XIMEA xiAPI
RealSense ROS
ur_rtde
OpenCV
cv_bridge
message_filters
PyTorch
LeRobot
```
- build
```bash
cd ~/imitation_ws && docker build \
  --progress=plain \
  --file docker/Dockerfile.runtime \
  --tag imitation-runtime:latest \
  .
```
- build both training and inference
```bash
cd ~/imitation_ws && ./scripts/build_images.sh
```
- Verification
```bash
python3 scripts/launch.py training -- \
  python3 - <<'PY'
import sys

import lerobot
import torch
import torchvision

print("Python:", sys.version)
print("LeRobot:", lerobot.__file__)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA wheel:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

## Expected
# Python: 3.10.x
# LeRobot: /workspace/external/lerobot/...
# PyTorch: 2.6.0+cu118
# Torchvision: 0.21.0+cu118
# CUDA wheel: 11.8
# CUDA available: True
# GPU: NVIDIA GeForce RTX 3080

python3 scripts/launch.py training -- \
  python3 -m pip check

# Expected : No broken requirements found.

#verify image exists
docker image inspect \
  imitation-training:latest \
  >/dev/null

docker image inspect \
  imitation-runtime:latest \
  >/dev/null

#verify training gpu
python3 scripts/launch.py training -- \
  python3 -c \
  "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

#verify lerobot
python3 scripts/launch.py training -- \
  python3 -c \
  "import lerobot; print(lerobot.__file__)"

#verify tensorboard
python3 scripts/launch.py training -- \
  tensorboard \
  --logdir /workspace/outputs \
  --host 0.0.0.0 \
  --port 6006

# verify runtime ros
python3 scripts/launch.py training -- \
  tensorboard \
  --logdir /workspace/outputs \
  --host 0.0.0.0 \
  --port 6006
# ximea
python3 scripts/launch.py runtime -- \
  bash -lc \
  "test -f /opt/XIMEA/include/m3api/xiApi.h && ldconfig -p | grep m3api"
```

- Launch interface
**Credentials**
- `HF_TOKEN` and `WANDB_API_KEY` in `scripts/launch.py` should be set manually by  `export HF_TOKEN=<your-token>` or in running from CLI.
- Training shell
```bash
cd ~/imitation_ws && python3 scripts/launch.py training
# this creates : imitation_training_<user> ; ex : imitation_training_yuki
# moutns ~/imitation_ws:/workspace
```
- Runtime shell
```bash
cd ~/imitation_ws && python3 scripts/launch.py runtime
# This creates : 
# And add for runtime access to: ximea, realsense, host ros2 network, large image transport buffers
#--privileged
#/dev/bus/usb:/dev/bus/usb
#--network=host
#--ipc=host
```

## Phase 1

### Setup
```bash
python3 scripts/launch.py runtime

#inside docker image
cd /workspace && source /opt/ros/humble/setup.bash
##resolve dependencies
rosdep install \
  --from-paths src \
  --ignore-src \
  --skip-keys "ur_rtde" \
  -r \
  -y

#build
colcon build \
  --symlink-install \
  --packages-select \
  ur_pkg \
  cam_pkg \
  act_pkg \
  --event-handlers console_direct+

#source
source /workspace/install/setup.bash
```

## Phase 1 & 2
- Step 1  Freeze and validate raw demonstrations
	- Expected LeRobot Datasets
- Step 2  Convert raw episodes to LeRobotDataset
- Step 3  Train ACT
- image will be downsampled from 1024-by-1024 to 512-by-512.
	- or maybe adjusted to 
	- Common capture sizes: 640×480 is a standard baseline across RGB cameras for overhead and workspace views, while some setups use 360×640 across dual overhead and wrist/gripper feeds
- Step 4  Evaluate ACT offline

### Setup
#### Place raw episodes
```text
~/imitation_ws/datasets/raw/
├── episode_000001/
│   ├── data.csv
│   ├── metadata.json
│   ├── dashboard.mp4
│   └── images/
│       ├── image1/
│       └── image2/
├── episode_000002/
└── ...
```
```text
mkdir -p \
  ~/imitation_ws/datasets/raw

cp -r \
  /path/to/episode_000001 \
  ~/imitation_ws/datasets/raw/
```
#### Procedure to build
```bash
# build act_pkg
# For training
python3 scripts/launch.py training -- \
  python3 -c \
  "import act_pkg; print(act_pkg.__file__)"
# expected : /workspace/src/act_pkg/act_pkg/__init__.py
cd ~/imitation_ws && python3 scripts/launch.py training
# expected output:
# Workspace: /home/<usr>/imitation_ws
# Mode: training
# Image: imitation-training:latest
# Container: imitation_training_yuki
# GPU: enabled

# CPU version
cd ~/imitation_ws && python3 scripts/launch.py \
  training \
  --no-gpu

# For runtime
python3 scripts/launch.py runtime
cd /workspace && set +u && source /opt/ros/humble/setup.bash && set -u
colcon build \
  --symlink-install \
  --packages-select act_pkg
```

##### 1.1 Validate raw demonstrations
- `act_pkg/act_pkg/dataset_converter.py`
- The converter validates each episode before creating the LeRobot dataset.
	- data.csv exists and is not empty;
	- all required columns exist;
	- first elapsed time is approximately zero;
	- elapsed time is strictly increasing;
	- frame indices are contiguous from zero;
	- both image files exist for every row;
	- at least three samples exist;
	- timestamps are finite;
	- no nonpositive interval is accepted;
	- output is not overwritten unless explicitly enabled.
- Each converted episode report includes:
	- frame count
	- median measured frame rate
	- maximum frame gap
	- velocity-clipping fraction
	- SHA-256 of data.csv

- Run Validation
```bash
# convert both training and validation
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner convert \
  --config \
  /workspace/src/act_pkg/config/dataset.yaml \
  --split all
# This produces
#datasets/lerobot/
#├── ur5e_batting_ximea_train/
#│   └── conversion_report.json
#│
#├── ur5e_batting_ximea_validation/
#│   └── conversion_report.json
#│
#└── conversion_summary.json
# convert only training
python3 scripts/launch.py training -- \
  act_runner convert \
  --config \
  /workspace/src/act_pkg/config/dataset.yaml \
  --split train
#convert only validation
python3 scripts/launch.py training -- \
  act_runner convert \
  --config \
  /workspace/src/act_pkg/config/dataset.yaml \
  --split validation

# Verify the split outputs
# train
python3 scripts/launch.py training -- \
  python3 -m json.tool \
  /workspace/datasets/lerobot/ur5e_batting_ximea_train/conversion_report.json
# validation
python3 scripts/launch.py training -- \
  python3 -m json.tool \
  /workspace/datasets/lerobot/ur5e_batting_ximea_validation/conversion_report.json
# summary
python3 scripts/launch.py training -- \
  python3 -m json.tool \
  /workspace/datasets/lerobot/conversion_summary.json
```

##### 1.2 Inspect the converted dataset
- Expected output of 1.1
```text
datasets/lerobot/
├── ur5e_batting_ximea_train/
│   └── conversion_report.json
│
├── ur5e_batting_ximea_validation/
│   └── conversion_report.json
│
└── conversion_summary.json
```
```bash
python3 scripts/launch.py training -- \
  python3 -m json.tool \
  /workspace/datasets/lerobot/ur5e_batting_ximea/conversion_report.json

# Example
{
  "repo_id": "local/ur5e_batting_ximea",
  "source_action": "centered finite difference of q_robot with wrapped angles",
  "episodes": [
    {
      "name": "episode_000001",
      "frames": 1800,
      "measured_fps": 59.9,
      "max_gap_sec": 0.021,
      "clipped_fraction": 0.002
    }
  ]
}
# Investigate the episode if
# measured_fps < 55 Hz
# max_gap_sec > 0.05 s
# clipped_fraction > 0.05
```

####### Train/validation split
- 20 to 30 demonstrations for pipeline development
- 50 to 100 for an initial physical baseline
- Split by episode, not by frame.
- 80% for training, 20% for validation

- For 5 ensemble models, keep the same train/validation episode split and change only
- **model initialization seed**
- **data shuffling seed**

- The current converter combines all episodes into one local 
- LeRobot dataset. Depending on your pinned LeRobot version,
- use its episode-aware splitting tools or create separate converted roots:
```text
datasets/lerobot/ur5e_batting_train
datasets/lerobot/ur5e_batting_validation
```

##### Step 2.3 : ACT training
- call LeRobot's training wrapper
```text
lerobot-train
```
- manages the **policy, dataset, optimizer, checkpoints, and policy configuration**. 
- Current LeRobot documentation uses this CLI-based training pattern.

- Check available CLI options
```bash
python3 scripts/launch.py training -- \
  lerobot-train \
  --help
## Expected flags
dataset.repo_id
dataset.root
policy.type
policy.chunk_size
policy.n_action_steps
batch_size
steps
log_freq
save_freq
output_dir
job_name
seed
device
```
- Run training
```bash
# run training
# dry run
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  act_runner train \
  --config \
  /workspace/src/act_pkg/config/train_act.yaml \
  --dry-run
## expected output
## --dataset.repo_id=local/ur5e_batting_ximea_train
## --dataset.root=/workspace/datasets/lerobot/ur5e_batting_ximea_train

# inspect the output
cd ~/imitation_ws && python3 scripts/launch.py training -- \
  python3 -m json.tool \
  /workspace/outputs/act/batting_v1/seed_0/training_manifest.json
## {
##  "training_dataset_repo_id": "local/ur5e_batting_ximea_train",
##  "training_dataset_root": "/workspace/datasets/lerobot/ur5e_batting_ximea_train"
## }

# normal running.
# When training fail, remove the failed output
# rm -rf \
#  ~/imitation_ws/outputs/act/batting_v1/seed_1
# override the seed.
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

## Check GPU usage on host machine
watch -n 1 nvidia-smi
# batch_size: 16
# steps: 100000
```
- Train the three-model ensemble
```text
# Seeds
0, 1, 2
```
- Command
```bash
for seed in 0 1 2
do
  python3 scripts/launch.py training -- \
    act_runner train \
    --config \
    /workspace/src/act_pkg/config/train_act.yaml \
    --seed "${seed}" \
	--overwrite
done
# Expected outputs
outputs/act/batting_v1/
├── seed_0/
├── seed_1/
├── seed_2/
```
- Check training stats in wandb
```bash

# Authentication
python3 scripts/launch.py training -- \
  python3 - <<'PY'
import os
import wandb

print("W&B version:", wandb.__version__)
print("WANDB_MODE:", os.environ.get("WANDB_MODE", "online"))
print("WANDB_PROJECT:", os.environ.get("WANDB_PROJECT"))
print("WANDB_ENTITY:", os.environ.get("WANDB_ENTITY"))
print("API key provided:", bool(os.environ.get("WANDB_API_KEY")))
PY

# Inspect the W&B log
grep -R -E \
  'View run at|View project at|wandb.ai|project|entity' \
  ~/imitation_ws/outputs/act/batting_v1/seed_2/wandb \
  --exclude='*.wandb' \
  2>/dev/null

# Links are usually shown at the tail
# look for View run at: https://wandb.ai/<entity>/<project>/runs/wz5ue2j0
# The URL printed by W&B is the easiest way to open the training dashboard.

# If the logs containe no url, inspect the run metadata
find \
  ~/imitation_ws/outputs/act/batting_v1/seed_2/wandb \
  -type f \
  \( \
    -name 'wandb-metadata.json' \
    -o \
    -name 'wandb-summary.json' \
    -o \
    -name 'config.yaml' \
  \) \
  -print

# web W&B dashboard
# open https://wandb.ai/
# find the run with ID. ex_) wz5ue2j0
```

##### Step 2.4 : Offline Evaluation
- Change the checkpoints in `act_pkg/config/evaluate_act.yaml`
```bash
# Change the path to the pretrained model
cd ~/imitation_ws && \
python3 scripts/launch.py training -- \
  act_runner evaluate \
  --config \
  /workspace/src/act_pkg/config/evaluate_act.yaml

# Output
# outputs/act/batting_v1/evaluation.json
# outputs/act/batting_v1/reconstruction_plots/*.png
find \
  ~/imitation_ws/outputs/act/batting_v1/seed_2/wandb \
  -type f \
  -maxdepth 3 \
  -print
```

- Evaluation metrics
- **Per-joint MAE**
$$
\mathrm{MAE}_{i} = \frac{1}{N} \sum_t \left| \hat{\dot q}_{t,i} - \dot q_{t,i} \right|
$$
​​
- **Per-joint RMSE**
$$
\mathrm{RMSE}_i = \sqrt{ \frac{1}{N} \sum_t \left( \hat{\dot q}_{t,i}-\dot q_{t,i} \right)^2 }​
$$

- **Maximum predicted velocity**
```text
maximum_abs_predicted_velocity
```
- **Velocity-limit violation fraction**
```text
Velocity-limit violation fraction
```
- **Acceleration-limit violation fraction**
$$
\ddot{q}_{t} = f_{\mathrm{dataset}\left( \dot{q}_{t} - \dot{q}_{t-1} \right)}
$$

- **Mean inference latency**
```text
Mean inference latency
```
- **Ensemble Uncertainty**
```text
per_joint_ensemble_std_mean
uncertainty_threshold_exceedance_fraction
```
$$
\mu_i = \frac{1}{M} \sum_m \dot q_i^{(m)}
$$
$$
​\sigma_i = \sqrt{ \frac{1}{M-1} \sum_m \left( \dot q_i^{(m)}-\mu_i \right)^2 }
$$

- **Important limitation in the current evaluator**
- The evaluator resets each ACT policy before each batch and evaluates the immediate action selected from that observation. 
- This makes per-frame error and ensemble comparison deterministic.

- It does not yet measure:
	- full action-chunk overlap consistency;
	- temporal ensembling over overlapping chunks;
	- episode-aware acceleration across batch boundaries;
	- closed-loop ball-batting success.
- Those require either raw chunk access from the pinned ACT 
- implementation or an offline rollout environment.

- The first version still covers core safety metrics:	
	- MAE;
	- RMSE;
	- maximum velocity;
	- velocity-limit violations;
	- acceleration-limit violations;
	- inference latency;
	- ensemble output variance.

- Further what i need
- refactor `act_pkg/act_pkg/evaluate_act.py` to include
- Example outputs
```text
outputs/act/batting_v1/reconstruction_plots/
├── episode_000009_action_reconstruction.png
└── episode_000010_action_reconstruction.png
```
- json reposrts
```text
measured FPS
maximum frame gap
per-joint clipping fraction
maximum raw qdot
maximum filtered qdot
plot path
```

##### Summary commands
- **convet**
```bash
python3 scripts/launch.py training -- \
  act_runner convert \
  --config \
  /workspace/src/act_pkg/config/dataset.yaml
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
  --name imitation_training_seeds \
  --overwrite

# inside docker image
for seed in 0 1 2
do
  python3 scripts/launch.py training -- \
    act_runner train \
    --config \
    /workspace/src/act_pkg/config/train_act.yaml \
    --seed "${seed}" \
	--overwrite
done
```
- **Offline evaluation**
```bash
python3 scripts/launch.py training -- \
  act_runner evaluate \
  --config \
  /workspace/src/act_pkg/config/evaluate_act.yaml
```
- **Tensorboard by Wandb**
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

## Phase 3 : online deployment of ACT

### Setup
- Test the image without normal entrypoint
```bash
docker run \
  --rm \
  --gpus all \
  --entrypoint /bin/bash \
  imitation-runtime:latest \
  -lc '
    set -e

    set +u
    source /opt/ros/humble/setup.bash
    set -u

    python3 -m pip check

    python3 - <<"PY"
import numpy as np
import packaging
import rclpy
import setuptools
import torch

from cv_bridge import CvBridge

bridge = CvBridge()

message = bridge.cv2_to_imgmsg(
    np.zeros(
        (4, 4, 3),
        dtype=np.uint8,
    ),
    encoding="bgr8",
)

image = bridge.imgmsg_to_cv2(
    message,
    desired_encoding="bgr8",
)

assert image.shape == (
    4,
    4,
    3,
)

print(
    "NumPy:",
    np.__version__,
)

print(
    "packaging:",
    packaging.__version__,
)

print(
    "setuptools:",
    setuptools.__version__,
)

print(
    "PyTorch:",
    torch.__version__,
)

print(
    "CUDA build:",
    torch.version.cuda,
)

print(
    "CUDA available:",
    torch.cuda.is_available(),
)

print(
    "cv_bridge round trip: OK"
)
PY
  '
```
- Expected output
```text
No broken requirements found.
pycairo: OK
cv_bridge: OK
rclpy: OK
setuptools: 79.0.1
PyTorch: 2.6.0+cu118
CUDA available: True
```
- Verify the LeRobot dependencies
```bash
docker run \
  --rm \
  --gpus all \
  --entrypoint /bin/bash \
  imitation-runtime:latest \
  -lc '
    python3 - <<"PY"
import accelerate
import av
import datasets
import deepdiff
import diffusers
import draccus
import einops
import gymnasium
import huggingface_hub
import imageio
import jsonlines
import lerobot
import serial
import torchcodec
import wandb

print(
    "LeRobot runtime imports: OK"
)
PY
  '

## Expected : LeRobot runtime imports: OK
```
- Python OpenCV check
```bash
docker run \
  --rm \
  --entrypoint /bin/bash \
  imitation-runtime:latest \
  -lc '
    python3 - <<"PY"
import cv2
import numpy

print(
    "OpenCV:",
    cv2.__version__,
)

print(
    "OpenCV module:",
    cv2.__file__,
)

print(
    "NumPy:",
    numpy.__version__,
)
PY
  '

## Expected
# OpenCV: 4.11.0
# OpenCV module: /usr/local/lib/python3.10/dist-packages/cv2/__init__.py
# NumPy: 1.26.4
```

- Build the runtime workspace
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

# verify the generated custom message and ACT modules
python3 - <<'PY'
import rclpy

from cam_pkg.msg import (
    SynchronizedImages,
)

from act_pkg.filter_node import (
    ACTCommandFilterNode,
)

from act_pkg.inference_node import (
    ACTInferenceNode,
)

print("Workspace runtime imports: OK")
PY

# Expected
#~/imitation_ws/build
#~/imitation_ws/install
#~/imitation_ws/log

# Test the command filter
cd ~/imitation_ws && python3 scripts/launch.py runtime -- \
  act_runner filter \
  --ros-args \
  --params-file \
  /workspace/src/act_pkg/config/deploy_act.yaml
# Expected : ACT command filter started DISARMED

# Test inference
python3 scripts/launch.py runtime -- \
  act_runner infer \
  --ros-args \
  --params-file \
  /workspace/src/act_pkg/config/deploy_act.yaml
```

- Verify topics before ACT
```bash
cd ~/imitation_ws && ./start_imitation_tmux.sh
# terminal 1 : run UR controller
ros2 run ur_pkg ur_driver_node --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml

# In another terminal
# check robot state
ros2 topic hz /q_robot
# expected : 500 Hz

# check finite position
ros2 topic echo \
  /q_robot \
  --once
# camera pair
ros2 topic hz \
  /camera/synchronized_images

# expected:  60 Hz
```
- Start ACT inference
```bash
cd ~/batting_ws && ./start_imitation_tmux.sh
# terminal 1 : run UR controller
ros2 run ur_pkg ur_driver_node --ros-args --params-file /workspace/src/ur_pkg/config/ur_driver.yaml

# terminal 2: runs act inference
ros2 run act_pkg inference_node \
  --ros-args \
  --params-file /workspace/src/act_pkg/config/deploy_act.yaml

# terminal 3 : check the output of ACT action
ros2 topic echo \
  /learned_qdot_raw

# check the rate
ros2 topic hz \
  /learned_qdot_raw

# Expected : about 20 Hz

# inspect status
ros2 topic echo \
  /learning_controller/status

# inspect uncertainty
ros2 topic echo \
  /learning_uncertainty

# check no node publish `/robot_qdot_cmd`
ros2 topic info \
  /robot_qdot_cmd \
  --verbose
```
- Move the robot by ACT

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


- `act_pkg/infenrece_node.py`: ROS2-based act inference
	- publish action of `/learned_qdot_raw` : For now, boundary check (within maximum joint velocity and acceleration) and low pass filter is necessary for `/robot_qdot_cmd`
	- `act_pkg/filter_node.py` : if raw output is selected, `filter_node.py` will be run. 
	- `act_pkg/policy_adapter.py` : 
		- loads one or more ACT checkpoints;
		- verifies six finite outputs;
		- computes ensemble mean and standard deviation.
		- $\mu_i=\frac{1}{M}\sum_m \dot q_i^{(m)}$
		- $\sigma_i=\sqrt{\frac{1}{M-1}\sum_m(\dot q_i^{(m)}-\mu_i)^2}$
```bash
ros2 run act_pkg act_inference_node \
  --ros-args \
  --params-file \
  /workspace/src/act_pkg/config/deploy_act.yaml
```

### File Structure
```text
├── act_pkg/
│   ├── act_pkg/
│   │   ├── inference_node.py 		(DONE)
│   │   ├── observation_buffer.py 	(DONE)
│   │   ├── policy_adapter.py 		(DONE)
│   │   └── runner.py 				(DONE)
│   │   └── filter_node.py 			(DONE)
│   └── config/
│       └── deploy_act.yaml			(DONE)
├── cam_pkg/
│   └── src/
│       ├── data_logger_node.cpp  	(DONE)
│       └── display_node.cpp 		(DONE)
    │   ├── config/
    │   │   ├── data_collection.yaml					(DONE)
    │   │   └── data_collection.batting_reference.yaml	(DONE)
└── README_PHASE3.md
```

### Architecture
```text
XIMEA camera pair
/q_robot
/robot_ee_pose
/robot_ee_twist
/ur_ft
        │
        ▼
ObservationBuffer
        │
        ▼
ACTPolicyAdapter
        │
        ▼
ACTInferenceNode
        │
        ├── /learned_qdot_raw
        ├── /learning_uncertainty
        └── /learning_controller/status
```
```text
GELLO demonstrations:
  gello_ur_safety_controller
  remains available

ACT deployment:
  act_inference_node
        │
        ▼
  learned_safety_controller
        │
        ▼
  /robot_qdot_cmd
```
- `filter_node.py`
1. finite-value and shape validation;
2. prediction watchdog;
3. 20 Hz first-order low-pass filtering;
	- variable-time-step exponential first-order update
	- $\alpha = 1-e^{-2\pi f_c\Delta t}$
	- $y_k = y_{k-1}+ \alpha(x_k-y_{k-1})$
4. per-joint velocity clipping;
5. per-joint acceleration limiting;
$$
\dot q_{cmd,k}
\in
[
\dot q_{cmd,k-1}-a_{max}\Delta t,\,
\dot q_{cmd,k-1}+a_{max}\Delta t
]
$$
6. explicit arming;
7. latched stop;
8. zero output while disarmed or faulted.

```text
raw ACT action
    ↓
low-pass filter
    ↓
velocity clipping
    ↓
acceleration limiting
    ↓
final velocity clipping
    ↓
/robot_qdot_cmd
```

### File Structure
```text
act_pkg/
├── act_pkg/
│   ├── __init__.py
│   ├── common.py 				(DONE)
│   ├── dataset_converter.py 	(DONE)
│   ├── train_act.py 			(DONE)
│   ├── evaluate_act.py 		(DONE)
│   ├── runner.py 				(DONE)
│   ├── splits.py 				(DONE)
│   ├── inference_node.py  		# For phase 3.
│   ├── observation_buffer.py 	# For phase 3.
│   └── policy_adapter.py  		# For phase 3.
│
├── config/
│   ├── dataset.yaml 			(DONE)
│   ├── train_act.yaml 			(DONE)
│   └── evaluate_act.yaml 		(DONE)
│
├── resource/ 
│   └── act_pkg 				(DONE)
│
├── package.xml 				(DONE)
├── setup.cfg 					(DONE)
└── setup.py 					(DONE)
```

### Implementation Details
- Important action-label decision
- If CSV does not contain /robot_qdot_cmd, the converter therefore derives the action from the demonstrated robot motion:

$$
\dot{q}_t \sim \frac{\mathrm{wrapToPi⁡}\left(q_{t+1}−q_{t−1}\right)}{t_{t+1}−t_{t−1}}​
$$

It uses:

- forward difference for the first frame;
- centered difference for interior frames;
- backward difference for the final frame;
- actual time values, not a hard-coded 60 Hz interval;
- wrapped angular differences;
- a fourth-order zero-phase Butterworth filter;
- configurable velocity clipping.

- The resulting action describes the realized UR5e joint velocity, reconstructed from q_robot. 
- It does not claim to reconstruct the exact safety-controller command.


# Data Input
```text
# Proprioception
observation.state:
    q_robot[6]

# Additional information
observation.ee_pose:
    [x, y, z, qx, qy, qz, qw]

observation.ee_twist:
    [vx, vy, vz, wx, wy, wz]

observation.ft:
    [fx, fy, fz, tx, ty, tz]

# Images
observation.images.left
observation.images.right

# Action
action:
    robot_qdot_cmd[6]
```
- Current dataset includes time_stamp, so computing the joint velocity is possible. Therefore, I did not include `qdot_cmd` in data.csv.