## Diffusioin Policy implementation in `diffusion_pkg`
- FUndamental implementation can be obtained from `lerobot`, so almost everything should be the same for dataset, training, evaluation, and deployment protocol.
- To verify the effectiveness of force-conditioned DP, DP force dreaming as we did in `\touch_pkg`, I want you to make a unified interface for DP.
- You can reflect common implementations from `act_pkg` and `touch_pkg` as I attach the zip file which contains the existing implementations. Please take a closer loot at them.
- Here, Please implemente everythin from dataset creation (i guess same as `act_pkg`), training (tweak model construction, optimizer, and loss computation should be enough from `\act_pkg` and `touch_pkg`), evaluation (same as `act_pkg` and `touch_pkg` I guess), and deployment. 
	- This may seem massive, but almost everythin should be similar to existing implementations, so if you are unsure abouth the implementation rule, please refer to the exisiting implementations by unzipping files.

## Implementation overview
- The implemented models use LeRobot Diffusion Policy:
	- DDPM or DDIM noise scheduler;
	- random diffusion timestep during training;
	- noisy action trajectory;
	- U-Net noise or sample prediction;
	- masked MSE denoising loss;
	- iterative denoising during inference.

### Objective function
- Force-dreaming DP architecture
-The model computes:
$$
L =
L_{\mathrm{DP}}
+
\lambda_F L_{\mathrm{future\ F/T}}
$$

where:
$$
L_{\mathrm{future\ F/T}}
=
\frac{
\sum_{b,k,d}m_{b,k}
\operatorname{SmoothL1}
\left(
\hat f_{b,k,d},
f_{b,k,d}
\right)
}{
6\sum_{b,k}m_{b,k}
}
$$

- The auxiliary force head consumes the shared global conditioning representation:
```text
robot state
        │
camera encoders
        │
        ▼
global conditioning (context, shared information which shape the action chunk)
    ├── diffusion U-Net → action denoising loss
    └── force head      → future F/T loss
```
- LeRobot Diffusion Policy exposes `_prepare_global_conditioning()`, which concatenates state, image features, and optional environment state. Its training path passes the same conditioning into the denoising U-Net.
- The auxiliary force loss therefore updates:
	- the force head (2-layer MLP (512,512,D_act*H_ahead));
	- the image encoder;
	- the conditioning representation.
- It does not directly supervise the deeper U-Net blocks. 
- This is an intentional first implementation because the future-force objective concerns the observation representation.

## Setup



## Specifications and we are now in phase 5.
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
```
~/imitation_ws/
├── src/
│   ├── ur_pkg/
│   ├── cam_pkg/
│   │
│   ├── act_pkg/
│   │   ├── act_pkg/
│   │   │   ├── __init__.py
│   │   │   ├── common.py
│   │   │   ├── splits.py
│   │   │   ├── runner.py
│   │   │   ├── dataset_converter.py
│   │   │   ├── train_act.py
│   │   │   ├── evaluate_act.py
│   │   │   ├── inference_node.py
│   │   │   ├── filter_node.py
│   │   │   ├── observation_buffer.py
│   │   │   └── policy_adapter.py
│   │   ├── config/
│   │   │   ├── dataset.yaml
│   │   │   ├── train_act.yaml
│   │   │   └── evaluate_act.yaml
│   │   │   └── deploy_act.yaml
│   │   ├── resource/
│   │   │   └── act_pkg
│   │   ├── package.xml
│   │   ├── setup.cfg
│   │   └── setup.py
│   │   └── pyproject.toml
│   │
│   ├── touch_pkg/ # Debug later
│   │   └── implement only after ACT works
│   │ 
│   ├── diffusion_pkg/ #Now we are here.
│   │   └── implement only after ACT works
│   │
│   └── safety_filter_pkg/
│       └── implement after model deployment
│
├── external/
│   ├── lerobot/ #already cloned and used for act_pkg
│   ├── humanoid-touch-dream/ # for touch dreaming
│   └── flow_matching/ #not implemened yet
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
- Step 2  Convert raw episodes to LeRobotDataset
**Phase 2**
- Step 3  Train ACT
- image will be downsampled from 1024-by-1024 to 512-by-512.
	- or maybe adjusted to 
	- Common capture sizes: 640×480 is a standard baseline across RGB cameras for overhead and workspace views, while some setups use 360×640 across dual overhead and wrist/gripper feeds
- Step 4  Evaluate ACT offline
**Phase 3**
- Step 5  Deploy ACT in ROS 2 with the robot physically disabled
- Step 6  Deploy ACT at reduced velocity
**Phase 4**
- This is different from ACT, and newly proposed method, [whose publish repository is open-sourced](https://github.com/chrisyrniu/humanoid-touch-dream).
- Step 7  Add force/torque conditioning
- Step 8  Implement touch-dreaming auxiliary prediction
**Phase 5**
- Step 9  Implement Diffusion Policy (DP) (We start DP first, and flow-matching is optional) action generation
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


## Diffusion Policy : LeRobot

### example about DP training in LeRobot
```python
"""This script demonstrates how to train Diffusion Policy on a real-world dataset."""

from pathlib import Path

import torch

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors


def make_delta_timestamps(delta_indices: list[int] | None, fps: int) -> list[float]:
    if delta_indices is None:
        return [0]

    return [i / fps for i in delta_indices]


def main():
    output_directory = Path("outputs/robot_learning_tutorial/diffusion")
    output_directory.mkdir(parents=True, exist_ok=True)

    # Select your device
    device = torch.device("mps")  # or "cuda" or "cpu"

    dataset_id = "lerobot/svla_so101_pickplace"

    # This specifies the inputs the model will be expecting and the outputs it will produce
    dataset_metadata = LeRobotDatasetMetadata(dataset_id)
    features = dataset_to_policy_features(dataset_metadata.features)

    output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}

    cfg = DiffusionConfig(input_features=input_features, output_features=output_features)
    policy = DiffusionPolicy(cfg)
    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_metadata.stats)

    policy.train()
    policy.to(device)

    # To perform action chunking, ACT expects a given number of actions as targets
    delta_timestamps = {
        "observation.state": make_delta_timestamps(cfg.observation_delta_indices, dataset_metadata.fps),
        "action": make_delta_timestamps(cfg.action_delta_indices, dataset_metadata.fps),
    }

    # add image features if they are present
    delta_timestamps |= {
        k: make_delta_timestamps(cfg.observation_delta_indices, dataset_metadata.fps)
        for k in cfg.image_features
    }

    # Instantiate the dataset
    dataset = LeRobotDataset(dataset_id, delta_timestamps=delta_timestamps)

    # Create the optimizer and dataloader for offline training
    optimizer = cfg.get_optimizer_preset().build(policy.parameters())
    batch_size = 32
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=device.type != "cpu",
        drop_last=True,
    )

    # Number of training steps and logging frequency
    training_steps = 1
    log_freq = 1

    # Run training loop
    step = 0
    done = False
    while not done:
        for batch in dataloader:
            batch = preprocessor(batch)
            loss, _ = policy.forward(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if step % log_freq == 0:
                print(f"step: {step} loss: {loss.item():.3f}")
            step += 1
            if step >= training_steps:
                done = True
                break

    # Save the policy checkpoint, alongside the pre/post processors
    policy.save_pretrained(output_directory)
    preprocessor.save_pretrained(output_directory)
    postprocessor.save_pretrained(output_directory)

    # Save all assets to the Hub
    policy.push_to_hub("<user>/robot_learning_tutorial_diffusion")
    preprocessor.push_to_hub("<user>/robot_learning_tutorial_diffusion")
    postprocessor.push_to_hub("<user>/robot_learning_tutorial_diffusion")


if __name__ == "__main__":
    main()
```

### example of usage of DP
```python
import torch

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

MAX_EPISODES = 5
MAX_STEPS_PER_EPISODE = 20


def main():
    device = torch.device("mps")  # or "cuda" or "cpu"
    model_id = "<user>/robot_learning_tutorial_diffusion"

    model = DiffusionPolicy.from_pretrained(model_id)

    dataset_id = "lerobot/svla_so101_pickplace"
    # This only downloads the metadata for the dataset, ~10s of MB even for large-scale datasets
    dataset_metadata = LeRobotDatasetMetadata(dataset_id)
    preprocess, postprocess = make_pre_post_processors(
        model.config, model_id, dataset_stats=dataset_metadata.stats
    )

    # # find ports using lerobot-find-port
    follower_port = ...  # something like "/dev/tty.usbmodem58760431631"

    # # the robot ids are used the load the right calibration files
    follower_id = ...  # something like "follower_so100"

    # Robot and environment configuration
    # Camera keys must match the name and resolutions of the ones used for training!
    # You can check the camera keys expected by a model in the info.json card on the model card on the Hub
    camera_config = {
        "side": OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30),
        "up": OpenCVCameraConfig(index_or_path=1, width=640, height=480, fps=30),
    }

    robot_cfg = SO100FollowerConfig(port=follower_port, id=follower_id, cameras=camera_config)
    robot = SO100Follower(robot_cfg)
    robot.connect()

    for _ in range(MAX_EPISODES):
        for _ in range(MAX_STEPS_PER_EPISODE):
            obs = robot.get_observation()
            obs_frame = build_inference_frame(
                observation=obs, ds_features=dataset_metadata.features, device=device
            )

            obs = preprocess(obs_frame)

            action = model.select_action(obs)
            action = postprocess(action)
            action = make_robot_action(action, dataset_metadata.features)
            robot.send_action(action)

        print("Episode finished! Starting new episode...")


if __name__ == "__main__":
    main()
```

### Document for DP
#### Paper

https://diffusion-policy.cs.columbia.edu

