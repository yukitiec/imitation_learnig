## data convertion from raw to lerobot
- proprioception  + img
- include wrence

```bash
# proprioception
act_runner convert --config /workspace/src/act_pkg/config/dataset.yaml --split all

# include wrench
# prepare & validate
touch_runner prepare --config /workspace/src/touch_pkg/config/step7_force_act.yaml --raw-root /workspace/datasets/raw --output-root /workspace/datasets/touch_step7 --overwrite
# validate
touch_runner validate --config /workspace/src/touch_pkg/config/step7_force_act.yaml --raw-root /workspace/datasets/raw --report /workspace/outputs/touch/step7_validation.json
# convert
touch_runner convert --config /workspace/src/touch_pkg/config/dataset_force_act.yaml --split all --overwrite
```
- all at once including training all the models.
```bash
act_runner convert --config /workspace/src/act_pkg/config/dataset.yaml --split all && touch_runner prepare --config /workspace/src/touch_pkg/config/step7_force_act.yaml --raw-root /workspace/datasets/raw --output-root /workspace/datasets/touch_step7 --overwrite && touch_runner validate --config /workspace/src/touch_pkg/config/step7_force_act.yaml --raw-root /workspace/datasets/raw --report /workspace/outputs/touch/step7_validation.json && touch_runner convert --config /workspace/src/touch_pkg/config/dataset_force_act.yaml --split all --overwrite && SEED=2 /workspace/scripts/train_all_models_docker.sh
```
