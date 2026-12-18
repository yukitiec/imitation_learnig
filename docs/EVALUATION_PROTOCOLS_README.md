# Two-protocol ACT evaluation

Install `act_pkg/*.py` into `/workspace/src/act_pkg/act_pkg/`. Place the YAML under `/workspace/src/act_pkg/config/`. Requires the existing `act_pkg.robot.ur5e_fk.URCustom` module, LeRobot, torch, matplotlib, and the converted validation dataset. Do not replace `ur5e_fk.py`.

**Required input:** create `/workspace/src/act_pkg/config/evaluation_episode_positions.csv` with columns `idx_episode,position` and all 24 real episode-to-position assignments. The template intentionally has no fabricated assignments. Each of a,b,c,d must appear twice in 101-108; e,f,g,h twice in each 109-116 and 117-124.

Run `act_runner evaluate --config /workspace/src/act_pkg/config/evaluate_act_two_protocols.yaml`.

Teacher-forced resets the ACT action queue every recorded frame. Chunked replay resets every 8 recorded frames and consumes the queued actions in between. Both consume *recorded* observations; neither simulates closed-loop dynamics, asynchronous inference, or real-time latency. The LeRobot ACT policy's `select_action()` must implement the usual queue semantics. **Important:** verify your installed LeRobot ACT's `select_action()` input preprocessing and `reset()` queue semantics in a smoke test. This implementation assumes `select_action()` accepts raw batched dataset observation tensors, as the prior evaluator did.

Outputs: `frame_metrics.csv`, `episode_metrics.csv`, `frame_distribution_summary.csv`, `episode_balanced_summary.csv`, `latency.csv`, `manifest.json`, and six boxplots. `frame_distribution` pools frames; `episode_balanced` aggregates episode means to prevent long-episode dominance. FK position is mm, orientation is quaternion geodesic angle in degrees. This package does not implement force-head inference, so wrench metrics are not fabricated. Force-ACT evaluation can reuse this evaluator by passing the force validation dataset in YAML and an ACT checkpoint with 12D state, after confirming force-specific episode order and preprocessing.

Caveat: LeRobot dataset order is assumed to match sorted raw episode IDs 101-124, matching the converter contract. If a different order was used, create an explicit mapping and update the evaluator before using results. The code checks episode/frame counts and frame_index where available but cannot independently establish mapping when metadata lacks raw IDs.
