# Diffuision policy commands.

Baseline data reuse:
```bash
diffusion_runner convert --config /workspace/src/act_pkg/config/dataset.yaml --split all
```
Force data reuse:
```bash
diffusion_runner force-convert --config /workspace/src/touch_pkg/config/dataset_force_act.yaml --split all --overwrite
```
Baseline DP smoke/full:
```bash
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml --seed 0 --max-steps 10 --overwrite
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_diffusion.yaml --seed 0 --overwrite
```
Force-conditioned DP:
```bash
diffusion_runner train --config /workspace/src/diffusion_pkg/config/train_force_diffusion.yaml --seed 0 --overwrite
```
Force-dreaming DP:
```bash
diffusion_runner dream-train --config /workspace/src/diffusion_pkg/config/train_force_dreaming_diffusion.yaml --lambda-force 0.05 --seed 0 --max-steps 10 --overwrite
```
Evaluation:
```bash
diffusion_runner evaluate --config /workspace/src/diffusion_pkg/config/evaluate_diffusion.yaml
```
Runtime build:
```bash
colcon build --symlink-install --packages-select act_pkg touch_pkg diffusion_pkg
```
Deployment keeps `act_runner filter`; only the raw policy producer changes.
