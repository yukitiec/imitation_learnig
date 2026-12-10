# Shell script to run training in a unified shell script
```bash
chmod +x ~/imitation_ws/scripts/train_all_models.sh
# simply use "sudo" removes global variable
cd ~/imitation_ws && sudo \
  --preserve-env=WANDB_API_KEY,HF_TOKEN \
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
for lambda_force in 0.01 0.05 0.1; do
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