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
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml --seed 0 --max-steps 10 --overwrite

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
# Baseline
diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml

# Force-conditioned Diffusion
diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml

# force-dreaming Diffusion policy
diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml
```

## Runtime build:
```bash
colcon build --symlink-install --packages-select act_pkg touch_pkg diffusion_pkg
```
Deployment keeps `act_runner filter`; only the raw policy producer changes.

## Deployment
- The package includes the deployment adapter and ROS entry point, but I would not enable robot motion with the included inference_node.py yet.

- Reason: the initial node inherits ACTInferenceNode, whose constructor creates an ACTPolicyAdapter. Merely subclassing it does not replace the already-created ACT adapter with DiffusionPolicyAdapter. That node is therefore architectural scaffolding, not yet a safe final deployment node.

Before reduced-velocity deployment, refactor it using the same structure as your force node:
```text
standalone DiffusionInferenceNode
→ declare checkpoints
→ select baseline or force observation buffer
→ instantiate DiffusionPolicyAdapter
→ publish only /learned_qdot_raw
```