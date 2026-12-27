# Shell script to run training in a unified shell script
```bash
chmod +x ~/imitation_ws/scripts/eval_all_models.sh
# simply use "sudo" removes global variable
cd ~/imitation_ws && sudo --preserve-env=WANDB_API_KEY,HF_TOKEN env MAX_PARALLEL=3 ./scripts/eval_all_models.sh
```
- Run designated model
```bash
cd ~/imitation_ws && sudo --preserve-env=WANDB_API_KEY,HF_TOKEN \
  env MODELS=force_dream_act \
  ./scripts/eval_all_models.sh

# evaluate diffusion policy and flow matching.
cd ~/imitation_ws && sudo --preserve-env=WANDB_API_KEY,HF_TOKEN \
  env \
  MODELS=diffusion,force_diffusion,force_dream_diffusion,baseline_cfm,force_cfm,force_dream_cfm \
  MAX_PARALLEL=1 \
  ./scripts/eval_all_models.sh

# evaluate three models concurrently
sudo --preserve-env=WANDB_API_KEY,HF_TOKEN \
  env MODELS=force_act,force_dream_act,diffusion,force_diffusion,force_dream_diffusion,baseline_cfm,force_cfm,force_dream_cfm \
  MAX_PARALLEL=1 \
  ./scripts/eval_all_models.sh

```
- model list
```text
Baseline ACT	act
Force-conditioned ACT	force_act
Force-dreaming ACT	force_dream_act
Baseline Diffusion	diffusion
Force-conditioned Diffusion	force_diffusion
Force-dreaming Diffusion	force_dream_diffusion
Baseline CFM	baseline_cfm
Force-conditioned CFM	force_cfm
Force-dreaming CFM	force_dream_cfm
Diffusion wrench evaluation	force_dream_diffusion_wrench
```

- logs
```text 
outputs/evaluation_logs/
└── evaluation_YYYYMMDD_HHMMSS_PID/
    ├── run_inside_container.sh
    ├── summary.tsv
    ├── act.log
    ├── force_act.log
    ├── force_dream_act.log
    ├── diffusion.log
    ├── force_diffusion.log
    ├── force_dream_diffusion.log
    ├── baseline_cfm.log
    ├── force_cfm.log
    └── force_dream_cfm.log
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
act_runner evaluate --config /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml

## to suppress out-of-memory error
cd /workspace && bash scripts/run_act_safe.sh /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml
```
- Force-conditioned ACT

```bash
OMP_NUM_THREADS=2 \
MKL_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 \
touch_runner evaluate \
  --config /workspace/src/touch_pkg/config/evaluate_force_act.yaml \
  --step7-config /workspace/src/touch_pkg/config/step7_force_act.yaml
```
- Force-dreaming ACT
```bash
OMP_NUM_THREADS=2 \
MKL_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 \
touch_runner dream-evaluate \
  --config /workspace/src/touch_pkg/config/evaluate_force_dreaming.yaml \
  --dataset-config /workspace/src/touch_pkg/config/dataset_force_act.yaml
```

- Baseline Diffusion
```bash
# Baseline
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml
```
- Force-conditioned Diffusion
```bash
# Force-conditioned Diffusion
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml
```
- Force-dreaming Diffusion
```bash
# force-dreaming Diffusion policy
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml

## Wrench evaluation only
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
diffusion_runner wrench-evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml
```
- output
```text
evaluation_two_protocols/
└── two_protocols/
    ├── summary.json
    ├── teacher_forced_actions.csv
    ├── chunked_replay_actions.csv
    ├── teacher_forced/
    │   ├── episode_000101_joint_reconstruction.png
    │   └── ...
    └── chunked_replay/
        ├── episode_000101_joint_reconstruction.png
        └── ...
```

- Baseline Conditional Flow Matching (CFM)
```bash
OMP_NUM_THREADS=2 \
MKL_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 \
flow_runner evaluate \
  --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml
```

- Force-conditioned CFM
```bash
OMP_NUM_THREADS=2 \
MKL_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 \
flow_runner evaluate \
  --config /workspace/src/flow_pkg/config/evaluate_force.yaml
```

- Force-dreaming CFM
```bash
OMP_NUM_THREADS=2 \
MKL_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 \
flow_runner evaluate \
  --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml
```

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml \
&& \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_force_conditioned_diffusion.yaml \
&& \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
diffusion_runner evaluate \
  --config /workspace/src/diffusion_pkg/config/evaluate_force_dreaming_diffusion.yaml \
&& \
OMP_NUM_THREADS=2 \
MKL_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 \
flow_runner evaluate \
  --config /workspace/src/flow_pkg/config/evaluate_baseline.yaml \
&& \
OMP_NUM_THREADS=2 \
MKL_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 \
flow_runner evaluate \
  --config /workspace/src/flow_pkg/config/evaluate_force.yaml \
&& \
OMP_NUM_THREADS=2 \
MKL_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 \
flow_runner evaluate \
  --config /workspace/src/flow_pkg/config/evaluate_force_dreaming.yaml
'''