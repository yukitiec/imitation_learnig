# Shell script to run training in a unified shell script

## ACT
- [Baseline](https://forge.coreweave.com/wandb/kawawaki-yuki628-the-university-of-tokyo/lerobot/runs/un4eiyo2?nw=nwuserkawawakiyuki628)


## FLOW MATCHING
- [Baseline](https://wandb.ai/kawawaki-yuki628-the-university-of-tokyo/ur5e_flow_baseline_batting)
- [Force conditioned](https://wandb.ai/kawawaki-yuki628-the-university-of-tokyo/ur5e_flow_force_batting)
- [Force-dreaming (0.1)](https://wandb.ai/kawawaki-yuki628-the-university-of-tokyo/ur5e_flow_force_dreaming_batting)
- [Force-dreaming (0.5)](https://wandb.ai/kawawaki-yuki628-the-university-of-tokyo/ur5e_flow_force_dreaming_batting/runs/k196kshc)

- **Run training of all models** 
```bash
chmod +x ~/imitation_ws/scripts/train_all_models.sh
# simply use "sudo" removes global variable
cd ~/imitation_ws && sudo \
  --preserve-env=WANDB_API_KEY,HF_TOKEN \
  ./scripts/train_all_models.sh
```
- **Run training of the designated models**
```bash
# run only act
cd ~/imitation_ws && sudo --preserve-env=WANDB_API_KEY,HF_TOKEN \
  env MODELS=act \
  ./scripts/train_all_models.sh

# Run training all except act_pkg
cd ~/imitation_ws && sudo --preserve-env=WANDB_API_KEY,HF_TOKEN \
  env MODELS=force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,flow,force_flow,force_dream_flow \
  ./scripts/train_all_models.sh

cd ~/imitation_ws && sudo --preserve-env=WANDB_API_KEY,HF_TOKEN \
  env MODELS=diffusion,force_diffusion,force_dream_diffusion,flow,force_flow,force_dream_flow \
  ./scripts/train_all_models.sh
```
- **Run training of designated models**
```bash
cd ~/imitation_ws && sudo --preserve-env=WANDB_API_KEY,HF_TOKEN \
  env MODELS=flow,force_flow,force_dream_flow \
  ./scripts/train_all_models.sh
```
- **Run training inside training docker image**
```bash
chmod +x /workspace/scripts/train_all_models_docker.sh

# Dry-run all 9 model families first
DRY_RUN=1 SEED=0 /workspace/scripts/train_all_models_docker.sh

# Full run with custom seed and lambda sweep
SEED=0 LAMBDAS="0.001 0.002" /workspace/scripts/train_all_models_docker.sh

# Run a subset of models
SEED=2 MODELS=force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,flow,force_flow,force_dream_flow /workspace/scripts/train_all_models_docker.sh
```
- **Update lambda_force**
	- update values in `scripts/train_all_models.sh`
```sh
LAMBDAS="0.001 0.005"
```
	- From terminal
```bash
sudo --preserve-env=WANDB_API_KEY,HF_TOKEN \
  env LAMBDAS="0.001 0.005 0.01" \
  ./scripts/train_all_models.sh
```

- Launch Training Docker Image
```bash
python3 scripts/launch.py \
  training \
  --name imitation_training_seeds 
  --keep
```

- ACT (baseline)
```bash
# inside docker image
# all the model is seed = 0
# not overwrite
act_runner train \
  --config \
  /workspace/src/act_pkg/config/train_act.yaml \
  --seed 0 \
  --overwrite

# if overwrite the preceding results
act_runner train \
  --config \
  /workspace/src/act_pkg/config/train_act.yaml \
  --seed 0 \
  --overwrite
```
- Force-conditioned ACT
```bash
touch_runner train \
    --config /workspace/src/touch_pkg/config/step7_force_act.yaml \
    --act-config /workspace/src/touch_pkg/config/train_force_act.yaml \
    --seed 0 \
    --overwrite
```
- Force-dreaming ACT
```bash
for lambda_force in 0.001 0.005; do
	touch_runner dream-train \
      --config /workspace/src/touch_pkg/config/step8_force_dreaming.yaml \
      --lambda-force "${lambda_force}" \
      --seed 0 \
      --overwrite
done
```

- Baseline Diffusion
```bash
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml --seed 0 --overwrite
```
- Force-conditioned Diffusion
```bash
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_force_diffusion.yaml --seed 0 --overwrite
```
- Force-dreaming Diffusion
```bash
for lambda_force in 0.001 0.005
do
	diffusion_runner dream-train \
		--config \
		/workspace/src/diffusion_pkg/config/train_force_dreaming_diffusion.yaml \
		--lambda-force "${lambda_force}" \
		--seed 0 \
		--overwrite
done
```

- Baseline Conditional FLow Matching (CFM)
```bash
flow_runner train --config /workspace/src/flow_pkg/config/train_baseline.yaml --seed 0 --overwrite
```

- Force CFM
```bash
flow_runner train --config /workspace/src/flow_pkg/config/train_force.yaml --seed 0 --overwrite
```

- Force-Dreaming CFM
```bash
for lambda_force in 0.001 0.005
do
    flow_runner train \
        --config /workspace/src/flow_pkg/config/train_force_dreaming.yaml \
        --lambda-force "${lambda_force}" \
        --seed 0 \
        --overwrite
done
```