# Step 8: Force-dreaming ACT without tactile sensing

This is a force-only ablation of HTD, not full touch dreaming. The model uses
RGB, q_robot, and current calibrated F/T exactly as Step 7. During training, an
auxiliary head predicts calibrated future F/T for t+1 ... t+H. No tactile input,
EMA tactile encoder, tactile tokenizer, or tactile-latent loss is instantiated.
At deployment, load only `pretrained_model`; the force head is discarded.

The force head reads the same decoder tokens that feed ACT's action head. Thus
its SmoothL1 loss updates the shared vision/Transformer representation.

Run a 10-step smoke test:

```bash
touch_runner dream-train \
  --config /workspace/src/touch_pkg/config/step8_force_dreaming.yaml \
  --seed 0 \
  --max-steps 10 \
  --overwrite
```

Then train the lambda sweep by copying the YAML or editing `lambda_force` to
0.01, 0.05, and 0.1. Use identical seeds and data splits.
