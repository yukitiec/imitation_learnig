# UR5e offline safety patch

This is a **standalone overlay** for the `offline_safety` branch, not a modification of your existing GELLO container. It requires the actual MuJoCo Menagerie UR5e assets in `third_party/mujoco_menagerie/universal_robots_ur5e/`. Copy all files into the root of `gello_software` and run:

```bash
# build Docker Image
cd ~/batting_ws/gello_software && ./scripts/build_offline_safety.sh
# launch Docker Image & run search
cd ~/batting_ws/gello_software && ./scripts/run_offline_safety.sh
# Interactive terminal
cd ~/batting_ws/gello_software && ./scripts/run_offline_safety.sh --keep

# Run safe set searching
cd /gello && python3 -m offline_safety --config /gello/offline_safety/config/offline_safety.yaml
#visualize safe and dangerous example
export MUJOCO_GL=osmesa && python3 offline_safety/render_examples.py \
  --xml /gello/third_party/mujoco_menagerie/universal_robots_ur5e/ur5e_with_racket_v2.xml \
  --npz /gello/outputs/offline_safety/joint_safe_set.npz \
  --out /gello/outputs/offline_safety/rendered_examples \
  --per-class 3
```

For a quick test, reduce `joint_samples`, `refinement_samples`, and `task_pose_samples` in `offline_safety.yaml`. Outputs go to `outputs/offline_safety/`:

- `joint_safe_set.npz`: joint angles, world TCP pose, racket tip/bottom positions, safety flags, distances and closest collision pair.
- `task_safe_set.npz`: successful 6D IK samples with safety labels, plus all requested IK targets and success/error records.
- `safe_set_projections.png`, `task_pose_samples.png`: headless visualization of safe/dangerous samples.
- `robot_safe.png`, `robot_danger.png`: optional MuJoCo offscreen robot snapshots (if rendering backend available).
- `summary.json`: sample counts.

## TCP frame and racket

The rigid racket frame coincides with the TCP. All offsets are expressed in TCP axes:

- Attachment: `[0, 0, 0]` m
- Tip: `[0, 0.165, 0.050]` m
- Bottom: `[0, -0.045, 0.050]` m

`T_world_racket = T_world_TCP`. The green collision proxy comprises two capsules. The real STL is **not included** in this patch; set `use_stl_visual: true` only after verifying that the STL mesh origin is the TCP attachment, units are meters, and the mesh axes match the TCP frame. Otherwise an additional mesh transform is required. The two capsules are *not* a validated conservative bound of the physical racket.

## Method and limitations

- Joint sampling: scrambled Sobol followed by nearest opposite-label interpolation.
- Task pose sampling: perturbed reachable FK poses in world `[x,y,z,rotation_vector_xyz]`, resolved by bounded least-squares IK; failed IK targets are recorded.
- Static safety: full robot collision geoms and racket proxy; signed geom distance via MuJoCo, with direct parent-child geom pairs excluded. **Review the resulting pair list** for model-specific exclusions and false collisions.
- Environment: `z_min <= z <= z_max` tested using conservative bounding spheres of collision geoms. This may reject genuinely safe poses and should be replaced by exact shape-plane distance before safety-critical use.
- Sampling is **not a complete or certified 6D safe set**. Multiple IK solutions can have different safety labels at the same TCP pose. Joint-space safety is primary; task-space results are labeled projections and sampled IK branches.
- No continuous trajectory collision checks, dynamics, stopping distance, human proximity or formal safety guarantee.

## Integrating with the existing branch

Do not replace `Dockerfile`, `scripts/launch.py`, or the GELLO ROS nodes. This patch adds an independent image and CLI. Optional ROS playback can consume the saved NPZ files later; offline search does not require ROS.

## Validation before publication

1. Confirm the original UR5e XML's `attachment_site` location and orientation.
2. Check racket mesh units and registration to the TCP.
3. Verify collision proxy fully bounds the actual racket, or use a validated convex decomposition.
4. Inspect pair exclusions and spot-check safe/dangerous samples in MuJoCo.
5. Replace conservative bounding-sphere Z tests with exact geometry-plane distances if false rejections are unacceptable.
6. Check results across multiple IK branches and add swept-path checks for planned motions.
