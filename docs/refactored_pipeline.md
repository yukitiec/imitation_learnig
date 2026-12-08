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
- Step 0 Docker image creation.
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
```csv
time,frame_index,stamp_ns,camera_source,image1_name,image2_name,sync_error_sec,q_gello_0,q_gello_1,q_gello_2,q_gello_3,q_gello_4,q_gello_5,gripper_gello,q_robot_0,q_robot_1,q_robot_2,q_robot_3,q_robot_4,q_robot_5,ee_x,ee_y,ee_z,ee_qx,ee_qy,ee_qz,ee_qw,ee_vx,ee_vy,ee_vz,ee_wx,ee_wy,ee_wz,fx,fy,fz,tx,ty,tz,image1_path,image2_path
0.000000000,0,1796368891804052964,ximea,left,right,0.000000000,3.032680018,-0.123863463,0.022620731,-1.608037578,-4.706475096,1.592253692,0.001209077,3.032726526,-0.123869376,0.022626225,-1.608011385,-4.706461970,1.592273831,0.906096930,0.030432535,0.367930246,-0.069374036,0.003606076,0.996575248,0.044855485,-0.004550832,-0.025675890,0.012317031,-0.013982085,-0.040393799,-0.006487946,36.774282433,12.500938953,-20.933167646,0.104355779,-0.784588840,-0.538214922,images/image1/0000000000.png,images/image2/0000000000.png
0.015231073,1,1796368891819284037,ximea,left,right,0.000000000,3.032680018,-0.123863463,0.022620731,-1.608037578,-4.706475096,1.592253692,0.001209077,3.032762289,-0.123841004,0.022585217,-1.607975145,-4.706437771,1.592229247,0.906099155,0.030462103,0.367921075,-0.069363166,0.003590465,0.996575897,0.044859135,-0.001587385,0.018403440,0.001742645,0.017789968,-0.008016900,0.004327545,36.660930375,12.502878384,-20.962007456,0.104359996,-0.781780944,-0.536079066,images/image1/0000000001.png,images/image2/0000000001.png
```
