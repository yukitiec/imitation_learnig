# Training-only raw camera augmentation for ACT, Diffusion and Flow

## What it does
- Copies original train episodes to reserved raw/episode_100000+ indices.
- Brightness and rotation are sampled **once per derived episode** and applied
  consistently to both cameras and every image in that episode.
- Temporal skipping is simulated by **holding the previous camera frame** for
  1-3 rows. CSV time, stamp_ns, frame_index, q_robot, actions and force readings
  are not dropped or shifted. This preserves 60 Hz action alignment.
- Original and validation raw episodes are not modified.
- New train episode ranges are appended **in memory** by dataset_converter.py.
  The user's dataset.yaml split ranges remain the source of truth.
- An augmentation_manifest.json and per-episode augmentation.json are saved.

## Install

```bash
cd ~/imitation_ws
cp src/act_pkg/act_pkg/dataset_converter.py src/act_pkg/act_pkg/dataset_converter.py.backup
cp /path/to/act_augmentation/act_pkg/act_pkg/dataset_converter.py src/act_pkg/act_pkg/
cp /path/to/act_augmentation/act_pkg/act_pkg/augmentation.py src/act_pkg/act_pkg/
```

Merge `act_pkg/config/dataset_augment_example.yaml`'s `dataset.augment` mapping
under `dataset:` in your current config. Do NOT replace your entire YAML.

## Convert

```bash
cd ~/imitation_ws
python3 scripts/launch.py training -- \
  act_runner convert --config /workspace/src/act_pkg/config/dataset.yaml --split all
```

For train [2,8] and copies_per_episode=1, augmented indices are
100000..100006, and train contains 14 episodes while validation [9,9] remains
one original episode. The IDs are written in raw/augmentation_manifest.json.

## Force caveat

The original q_robot.npy, ft.npy, action.npy and CSV F/T values are preserved.
Run touch prepare **after** augmentation if you want prepared archives for the
new episode IDs. Ensure touch preparation and force converter use the augmented
train indices and exclude augmented episodes from validation. Current touch
preparation scans all raw episodes; review its split handling before force
training, because train-only camera augmentation must not leak into validation.

## Scientific cautions

- These are correlated copies, not independent demonstrations.
- Frame hold simulates camera dropout, not true missing robot-state messages.
- A rotation of static-camera images changes visual geometry without changing
  robot action labels; validate on held-out real camera displacement.
- Do not rotate cameras independently unless independently calibrated.
- The image transformations are deterministic per derived episode, and generated
  image files can substantially increase disk usage.
- Never calculate validation statistics using augmented training episodes.
