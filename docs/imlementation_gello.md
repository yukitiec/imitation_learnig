## ROS2-based software setup
- I will implement Imitation Learning-based controller by using dataset which is obtained by teleoperation demonstration, **[GELLO](https://github.com/wuphilipp/gello_software)**-based robot controller. 
- Now, I have completed hardware gello-based data collection as follows:
	- XIMEA version
```text
episode_000001/
├── data.csv
├── metadata.json
├── dashboard.mp4
└── images/
    ├── image1/             # XIMEA left
    │   ├── 0000000000.png
    │   └── ...
    └── image2/             # XIMEA right
        ├── 0000000000.png
        └── ...

# For ACT and Hugging Face Preparation
## For ximea mode

observation.images.left
observation.images.right

## state
observation.state:
    q_robot[6]
    gripper state[1]

action:
    q_gello[6]
    gripper_gello[1]

## additional observations
ee_pose[7]
ee_twist[6]
ft[6]
```
- I will use the same pakcages of ur_pkg and cam_pkg as in gello-based data collection phase.
	- image capturing, display and ur controller.
- I will newly add imitation learning controller first and deployment code.
	- for training, I will use [hugging face](https://huggingface.co/) and [LeRobot](https://huggingface.co/lerobot) for data registration.
	- for depolyment, the imitation learning-based controller will obtain sensor information such as robot proprioception, images and force/torque (optional) to run its inference, and output joint angular velocity (6DoF).
	- For images, I will add optical flow to capture the historical target object motion, but this will also be optional to investigate the effectiveness of motion information in learning efficiency.
		- first focus on raw image input.
		- (after completing overall pipeline) second, raw + optical flow-overlaid image or relevant input such as raw image + optical flow image.

## Imitation Learning Framework
1. [Action Chunking with Transformer (ACT)](https://github.com/tonyzhaozh/act)
	- which will be `/act_pkg`
	- I will clone the opensource repository to enable cusomized implementation instead of using lerobot libraries.

2. [Touch Dreaming](https://github.com/chrisyrniu/humanoid-touch-dream)
	- which will be `/touch_pkg`
	- The original paper investigate this method for humanoid robot of G1, but I will use this for arm robot, UR5e.
	- I interpret this framework as extension of ACT to touch information such as tactile latents and force. I will use only EE force and torque (if necessary) for enalbing robot to understand the force transition during the task execution.

3. [Flow Matching-based model](https://github.com/HansPolo113/FAIL)
	- which will be `/diffusion_pkg`
	- The original paper is not related to robot, but by modifying its original code, I guess I can transfer this to robot control.
	- It is usually reported that flow matching-based method is bettern than behavior cloning due to its high expression about multimodality and faster inference time than [diffusion policy](https://github.com/real-stanford/diffusion_policy)
	- The posterior parametrization adopted by Diffusion Models (DMs) proved traditionally effective, yet it raised concerns circa its efficiency at inference time, where a possibly large number (hundreds) of compute-expensive denoising steps are needed in order to recover a sample from the target distribution. 
	- Flow Matching (FM) (Lipman et al., 2023) extends DMs to the general case of arbitrary likelihood and posteriors, and in this defines a superseding class of GMs providing a unified framework for learning continuous transformations between distributions, encompassing and generalizing DMs. Instead of a **stochastic, discrete, multi-step denoising process**, FM aims to learn a **deterministic, continuous, differentiable flow**. 
		- FM can be fully characterized by an ordinary differential equation (ODE) relating instantaneous variations of flows with the underlying vector field, and hence providing complete trajectories over the distributions’ support when integrating over time
		- The inherent flexibility of FM is one of their key advantages over DMs, as it opens up the possibility of learning more efficient paths.

## Safety Mechanism (But after completing imitation learning framework)
- After completing all the imitation learning implementations, I will also consider safety mechanism by incorporating quadratic programming such as Control Lyapunov Function (CLF) for stability and convergence guarantee and Control Barrier FUnction (CBF) for safety guarantee.
- [Reference paper](https://arxiv.org/pdf/2609.38133)
	- this is not for robot, but I think I can apply this to robot learning-based control

- I will consider safety about kinematic feasible workspace to avoid self collision and collision with external environment.
	- I will train the model for batting a ball by UR5e. In this case, bat has a length and it will collide with robot, which will make dangerous to run in real-world withouth safety mechanism. So, I want to compute the safe feasible region in robot configuration space and incororate this into learning controller framework using CBF.
	- But with only CBF, it may deteriorate the performance, so I am thinking of incorporating CLF to improve task performance.
	- **feasible workplace**
		- offline computed feasible 3D workspace.
	- **uncertainty of Learning-based controller**
		- check the uncertainty of outputs of learning-based controller for the same inputs
		- bounded by uncertainty using standard deviation or stuff like that.
	- CBF may be able to bound the action within a safe feasible set.

## Procedure from training DL model to deploy
0. Environmental setup for DL model trainig and deployment using Docker
	- almost all are same as the gello_ws
	- `Dockerfile`, `.docker_ignore`, `scripts/container_entrypoint.sh`, `scripts/launch.py`, `requirements.txt`, `requirements_dev.txt`
	- need add `lerobot` , `tensorboard` and `torch` like that.
	- need to install proper pytorch according to the CUDA version in docker
	- local cuda version
```bash
	(base) yuki@tk-Endeavor-MR8300-W:~/batting_ws$ nvidia-smi
Mon Dec  7 16:49:09 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.112.07             Driver Version: 595.112.07     CUDA Version: 13.2     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3080        Off |   00000000:01:00.0  On |                  N/A |
| 32%   31C    P8             26W /  320W |    1343MiB /  10240MiB |      5%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            1371      G   /usr/lib/xorg/Xorg                      816MiB |
|    0   N/A  N/A            1890      G   /usr/bin/gnome-shell                     68MiB |
|    0   N/A  N/A            2725      G   .../9269/usr/lib/firefox/firefox        161MiB |
|    0   N/A  N/A            2832      G   /usr/share/cursor/cursor                137MiB |
+-----------------------------------------------------------------------------------------+
(base) yuki@tk-Endeavor-MR8300-W:~/batting_ws$ 
```
1. Dataset Creation and commit to [LeRobot dataset](https://huggingface.co/spaces/lerobot/robot-learning-tutorial)
2. Train the model
	- trained model
		2.1 ACT (2.1 : start with ACT)
			- training
			- (evaluation) run offline inference using the trained dataset, and check the output variance.
		2.2 Touch Dreaming (2.2)
			- training
			- (evaluation) run offline inference using the trained dataset, and check the output variance.
		2.3 Flow matching based model (2.3)
			- training
			- (evaluation) run offline inference using the trained dataset, and check the output variance.
	- Log the training stats via `lerobot` or [tensorboard](https://www.tensorflow.org/tensorboard)
3. Add optical flow extraction using the sequential image dataset, and add this to the input of the model.
4. Deploy the model using `cam_pkg`(camera image capturing and data logging), `ur_pkg`(robot safe control) and DL model (`act_pkg`, `touch_pkg`, or `diffusion_pkg`)
5. Explore safety mechanism using quadratic programming (CBF, CLF)


## 1: Dataset Creation and commit to LeRobot dataset
- You can use `lerobot.datasets` libraries for managing data.
- Keep in mind that I will clone the official repository to increase the customizability.
```python
from pathlib import Path

import torch

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


def make_delta_timestamps(delta_indices: list[int] | None, fps: int) -> list[float]:
    if delta_indices is None:
        return [0]

    return [i / fps for i in delta_indices]


output_directory = Path("outputs/robot_learning_tutorial/act")
output_directory.mkdir(parents=True, exist_ok=True)

# Select your device
device = torch.device("mps")  # or "cuda" or "cpu"

dataset_id = "lerobot/svla_so101_pickplace"

# This specifies the inputs the model will be expecting and the outputs it will produce
dataset_metadata = LeRobotDatasetMetadata(dataset_id)
features = dataset_to_policy_features(dataset_metadata.features)

output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
input_features = {key: ft for key, ft in features.items() if key not in output_features}

cfg = ACTConfig(input_features=input_features, output_features=output_features)
policy = ACTPolicy(cfg)
preprocessor, postprocessor = make_pre_post_processors(
    cfg, dataset_stats=dataset_metadata.stats
)

policy.train()
policy.to(device)

# To perform action chunking, ACT expects a given number of actions as targets
delta_timestamps = {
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
policy.push_to_hub("fracapuano/robot_learning_tutorial_act_example_model")
preprocessor.push_to_hub("fracapuano/robot_learning_tutorial_act_example_pipeline")
postprocessor.push_to_hub("fracapuano/robot_learning_tutorial_act_example_pipeline")
```
- The original data structure
```text
## <rootDir> : designated in .yaml file
<rootDir>/episode_000001/
├── data.csv
├── metadata.json
├── dashboard.mp4
└── images/
    ├── image1/             # XIMEA left
    │   ├── 0000000000.png
    │   └── ...
    └── image2/             # XIMEA right
        ├── 0000000000.png
        └── ...
```

## 2. Train the model
- trained model
	2.1 ACT (2.1 : start with ACT)
	2.2 Touch Dreaming (2.2)
	2.3 Flow matching based model (2.3)
- Log the training stats via `lerobot` or [tensorboard](https://www.tensorflow.org/tensorboard)

### 2.1 ACT (After Step1 has completed)

## Model training


#### Rule
- Mainly, please follow the official implementations:​‌
Your Step 1 architecture is reasonable, but one interface should be corrected before implementation: GelloAgent.act() returns joint positions, not joint velocities. Therefore, publishing its output as /qdot_gello would be misleading. For Step 1, I recommend publishing:
/q_gello: six GELLO joint positions in radians
/gripper_gello: normalized gripper command
/joint_states: GELLO state for ROS 2 visualization
Later, the robot-control node can derive a velocity command or map /q_gello to the simulated UR5e joint target.​‌

## File Structure
```text
~/imitation_ws/
│
├── src/
│   │
│   └── ur_pkg/ # Same ur_pkg as in gello 
│       │
│       ├── src/
│       │   │
│       │   ├── robot/
│       │   │   ├── ur_custom.cpp (done)
│       │   │   └── ik.cpp (done)
│       │   │
│       │   ├── ur_driver_node.cpp (done)
│       │   │
│       │   ├── gello_ur_safety_controller_node.cpp
│       │   │
│       │   ├── dashboard_logger_node.cpp
│       │   │
│       │   └── camera_sync_node.cpp
│       │
│       ├── include/
│       │   └── ur_pkg/
│       │       └── robot/
│       │           ├── ur_custom.h (done)
│       │           └── ik.h (done)
│       │   └── common_include.h (done) -> need to update Dockerfile & CMakeLists.txt
│       │
│       ├── config/
│       │   ├── ur_driver_gello.yaml (done)
│       │   └── gello_ur_safety.yaml
│       │
│       ├── launch/
│       │   ├── ur_driver.launch.py
│       │   ├── gello_teleop.launch.py
│       │   └── data_collection.launch.py
│       │
│       ├── package.xml
│       └── CMakeLists.txt (Need to revise torch settings in DockerFile.)
│   └── cam_pkg/ # Same ur_pkg as in gello
│       │
│       ├── src/
│       │   │
│       │   ├── display_node.cpp (need to implement)
│       │   │
│       │   ├── cam_publish_node.cpp (need to implement)
│       │   │
│       │   ├── data_logger_node.cpp (need to implement)
│       │
│       ├── include/
│       │   └── cam_pkg/ 
│       │       └── ximea/ (necessary files are implemented : done)
│       │       ├── common_include.h # need update
│       │       └── cam_publish_node.h # need update
│       │
│       ├── config/
│       │   ├── data_collection.yaml #basic settings for data collection
│       │
│       ├── launch/
│       │   ├── data_collection.launch.py (proper name and necessary launch file)
│       │
│       ├── package.xml (done)
│       └── CMakeLists.txt (done)
│
└── install/
```

```

- Structure
```text
GELLO hardware
    |
    v
gello_publisher
    |
    +--> /q_gello [rad]
    +--> /gripper_gello [unused]
              |
              v
gello_ur_safety_controller
    |
    +--> /robot_qdot_cmd [rad/s]
              |
              v
URDriverNode
    |
    +--> speedJ()
    +--> /q_robot
    +--> /robot_ee_pose
    +--> /robot_ee_twist
    +--> /ur_ft
```


#### XIMEA mode
```text
XIMEA leader ─────┐
                  ├── hardware-synchronized capture
XIMEA follower ───┘
                          │
                          ▼
            /camera/synchronized_images
          image1 = left, image2 = right
                          │
                ┌─────────┴─────────┐
                ▼                   ▼
        data_logger_node      display_node
```


#### File Structure

##### URDriverNode
- **Publish**
```text
/q_robot
/robot_ee_pose
/robot_ee_twist
/ur_ft
/ur_manipulability
/ur_driver_status
```
- **Subscribe**
```text
/robot_qdot_cmd
/ur_driver/enable
/ur_driver/software_stop
```

##### GelloUrSafetyController
- latched software stop for a likely GELLO drop. 
- A drop is inferred when any of these occurs:
	- leader joint step exceeds 0.25 rad between received messages;
	- leader inferred velocity exceeds 2.0 rad/s;
	- leader inferred acceleration exceeds 20 rad/s²;
	- tracking error exceeds 0.30 rad;
	- GELLO or robot message becomes stale;
	- nonfinite data is received;
	- driver reports insufficient manipulability;
	- joint position enters the configured hard-limit margin.
- The stop publishes
```text
/robot_qdot_cmd = [0, 0, 0, 0, 0, 0]
/ur_driver/software_stop = true
```