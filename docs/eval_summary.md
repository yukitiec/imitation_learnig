# Shell script to run training in a unified shell script
```bash
chmod +x ~/imitation_ws/scripts/eval_all_models.sh
# simply use "sudo" removes global variable
cd ~/imitation_ws && sudo \
  --preserve-env=WANDB_API_KEY,HF_TOKEN \
  ./scripts/eval_all_models.sh
```
- logs
```text 
outputs/evaluation_logs/
└── evaluation_YYYYMMDD_HHMMSS/
    ├── run_inside_container.sh
    ├── summary.tsv
    ├── act.log
    ├── force_act.log
    ├── force_dream_act.log
    ├── diffusion.log
    ├── force_diffusion.log
    └── force_dream_diffusion.log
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
act_runner evaluate \
  --config \
  /workspace/src/act_pkg/config/evaluate_act.yaml
```
- Force-conditioned ACT
```bash
touch_runner evaluate \
  --config /workspace/src/touch_pkg/config/evaluate_force_act.yaml \
  --dataset-config /workspace/src/touch_pkg/config/dataset_force_act.yaml \
  --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml
```
- Force-dreaming ACT
```bash
touch_runner evaluate \
  --config /workspace/src/touch_pkg/config/evaluate_force_dreaming.yaml \
  --dataset-config /workspace/src/touch_pkg/config/dataset_force_act.yaml \
  --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml
```

- Baseline Diffusion
```bash
# Baseline
diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml
```
- Force-conditioned Diffusion
```bash
# Force-conditioned Diffusion
diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml
```
- Force-dreaming Diffusion
```bash
# force-dreaming Diffusion policy
diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml
```