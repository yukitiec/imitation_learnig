# UR5e + Racket: Runtime Minimum-Distance Collision Checker

**Technical documentation | `offline_safety` branch | Setting A (current experiment)**

## 1. Purpose and scope

The runtime checker evaluates the geometric safety of a UR5e equipped with a fixed racket using the **current six-joint configuration**, rather than comparing that configuration against a large database of sampled dangerous states. The robot and racket collision geometry are loaded once from a MuJoCo MJCF model. A query updates forward kinematics and computes environmental and self-collision clearances.

**Current experimental setting (A):**
- UR5e self-collision, including the attached racket.
- Two horizontal world-frame boundaries: $Z_{\min}=0$ m and $Z_{\max}=1.3$ m.
- No additional obstacles (`obstacle_geom_names: []`).

**Optional extension (B):** named, known static obstacle geometries in the MJCF can be checked against the robot collision geoms. This extension is implemented as an optional query path, but the reported measurements below apply only to Setting A.

## 2. Required implementation files

| File | Role | Required for Setting A? |
|---|---|---|
| `offline_safety/model/ur5e_with_racket_v2.xml` | UR5e MJCF, green racket, collision meshes and TCP reference sites | Yes |
| `offline_safety/model/assets/*.obj` | UR5e mesh assets referenced by the MJCF | Yes, for model compilation |
| `offline_safety/config/offline_safety.yaml` | Model path, environmental bounds, collision margins and optional obstacle names | Yes |
| `offline_safety/model.py` | Loads the MJCF; indexes joints; updates MuJoCo kinematics via `mj_forward` | Yes |
| `offline_safety/collision.py` | Shared collision-pair list, geometry-aware world-Z extrema, MuJoCo distance queries | Yes |
| `offline_safety/runtime_collision.py` | Lightweight query interface, clearance labels and per-stage timing | Yes |
| `offline_safety/benchmark_runtime.py` | Runs repeated queries and calculates latency statistics | Yes for benchmarking |
| `offline_safety/search.py` | Offline Sobol/adaptive sampling and 6D IK; optional source of benchmark configurations | No for live queries |
| `offline_safety/__main__.py` | Offline dataset generation | No for live queries |
| `offline_safety/visualize.py` / `offline_safety/render_examples.py` | Offline figures and robot renderings | No |
| `outputs/offline_safety/joint_safe_set.npz` | Previously generated joint configurations for repeatable benchmark inputs | Optional |

The runtime files are **additive**: they do not replace the offline search and collision modules. `RuntimeCollisionChecker` reuses `CollisionChecker`'s geometry definitions and collision-pair selection.

## 3. Racket representation

The racket frame coincides with the UR5e TCP frame. The current geometric approximation is:

| Component | Local Y range | Width | Local Z range |
|---|---|---|---|
| Palm cylinder | −45 to 45 mm | Ø90 mm | 0–50 mm |
| Rectangular wrist | 0–45 mm | 90 mm | 20–50 mm |
| Tapered wrist | 45–55 mm | 90 → 140 mm | 20–50 mm |
| Tapered hitting plane | 55–215 mm | 140 → 150 mm | 20–50 mm |

Total Y extent: $215-(-45)=260$ mm. The tip reference site is $(0,0.215,0.050)$ m in TCP coordinates. The visual geometries are in MuJoCo group 2 and collision geometries in group 3. The taper meshes are inline MJCF assets; a separate racket OBJ/STL is unnecessary.

## 3A. Collision coverage with the added base geometry

The revised MJCF adds one **base collision cylinder** to the fixed `base` body, while preserving the original base OBJ meshes for visualization:

```xml
<geom name="base_collision" type="cylinder"
      pos="0 0 0.070" size="0.075 0.070"
      group="3" contype="1" conaffinity="1"
      rgba="0.35 0.35 0.35 0.20" mass="0"/>
```

This provisional cylinder has radius **75 mm**, height **140 mm**, and vertical extent **0–140 mm** in the base frame. **Its dimensions are modeling assumptions, not measurements from the UR5e CAD.** Verify that it covers the physical base before interpreting collision results.

### Collision-enabled bodies and geometry counts

| Body | Collision geometries | Count |
|---|---|---:|
| `base` | `base_collision` cylinder | 1 |
| `shoulder_link` | Capsule | 1 |
| `upper_arm_link` | Two capsules | 2 |
| `forearm_link` | Two capsules | 2 |
| `wrist_1_link` | Capsule | 1 |
| `wrist_2_link` | Two capsules | 2 |
| `wrist_3_link` | Cylinder | 1 |
| `racket` | Palm cylinder, wrist box, tapered wrist mesh, tapered hitting-plane mesh | 4 |
| **Total** | | **14** |

### Nominal body-pair matrix

The current `collision.py` includes collision-enabled geoms belonging to different bodies, except **direct parent–child** pairs, and applies `contype`/`conaffinity` compatibility. In this serial eight-body chain, the eligible pairs are:

| First body | Evaluated against |
|---|---|
| `base` | `upper_arm_link`, `forearm_link`, `wrist_1_link`, `wrist_2_link`, `wrist_3_link`, `racket` |
| `shoulder_link` | `forearm_link`, `wrist_1_link`, `wrist_2_link`, `wrist_3_link`, `racket` |
| `upper_arm_link` | `wrist_1_link`, `wrist_2_link`, `wrist_3_link`, `racket` |
| `forearm_link` | `wrist_2_link`, `wrist_3_link`, `racket` |
| `wrist_1_link` | `wrist_3_link`, `racket` |
| `wrist_2_link` | `racket` |

**Nominal total:** $\binom{8}{2}-7=21$ eligible **body pairs**, expanding to **65 geometry-pair distance queries** per configuration under the provided geometry counts and compatible collision bitmasks. The actual compiled model should be inspected to verify these counts.

**Intentionally excluded direct parent–child pairs:**

- `base` ↔ `shoulder_link`
- `shoulder_link` ↔ `upper_arm_link`
- `upper_arm_link` ↔ `forearm_link`
- `forearm_link` ↔ `wrist_1_link`
- `wrist_1_link` ↔ `wrist_2_link`
- `wrist_2_link` ↔ `wrist_3_link`
- `wrist_3_link` ↔ `racket`

Geometries within the same body are also excluded. These exclusions avoid intended mechanical contact, but they are **not a proof** that adjacent components cannot collide in unintended regions. The base-versus-racket pair is now included.

### Verify the compiled pair list

After loading the revised MJCF in your container:

```python
from collections import Counter
from offline_safety.model import Robot
from offline_safety.collision import CollisionChecker

robot = Robot(cfg)
checker = CollisionChecker(robot, cfg)
m = robot.model
print('Collision geoms:', len(checker.geomids))
print('Geometry pairs:', len(checker.pairs))
counts = Counter()
for a, b in checker.pairs:
    left = m.body(int(m.geom_bodyid[a])).name
    right = m.body(int(m.geom_bodyid[b])).name
    counts[(left, right)] += 1
for pair, n in sorted(counts.items()):
    print(pair, n)
```

**Performance implication:** The previously reported P99 **0.176 ms** and maximum **0.310 ms** were measured *before adding the base collider*. They must not be presented as measurements of this expanded collision-pair set. Re-run `benchmark_runtime.py` with the new MJCF and report the updated timing distribution.

---

## 4. Mathematical formulation

Let $\mathbf q=[q_1,\ldots,q_6]^\top\in\mathcal Q$ be the current joint configuration. For collision geometry $G_i(\mathbf q)$, define its world-frame vertical extrema:

$$
z_i^-(\mathbf q)=\min_{\mathbf p\in G_i(\mathbf q)}p_z,\qquad
z_i^+(\mathbf q)=\max_{\mathbf p\in G_i(\mathbf q)}p_z.
$$

The lower- and upper-boundary clearances are

$$
\begin{aligned}
d_{\mathrm{lower}}(\mathbf q)&=\min_i z_i^-(\mathbf q)-Z_{\min},\\
d_{\mathrm{upper}}(\mathbf q)&=Z_{\max}-\max_i z_i^+(\mathbf q),\\
d_{\mathrm{env}}(\mathbf q)&=\min\{d_{\mathrm{lower}}(\mathbf q),d_{\mathrm{upper}}(\mathbf q)\}.
\end{aligned}
$$

For eligible nonadjacent self-collision pairs $\mathcal P_{\mathrm{self}}$, the minimum signed separation is

$$
d_{\mathrm{self}}(\mathbf q)=\min_{(i,j)\in\mathcal P_{\mathrm{self}}}d(G_i(\mathbf q),G_j(\mathbf q)).
$$

Using the current nominal self-clearance margin $\delta_{\mathrm{self}}=0.010$ m, define

$$
\boxed{h_A(\mathbf q)=\min\left\{d_{\mathrm{env}}(\mathbf q),\ d_{\mathrm{self}}(\mathbf q)-\delta_{\mathrm{self}}\right\}}.
$$

A static configuration is classified as safe if $h_A(\mathbf q)\ge0$. For optional named static obstacles $O_k$,

$$
d_{\mathrm{obs}}(\mathbf q)=\min_{i,k}d(G_i(\mathbf q),O_k),\qquad
h_B(\mathbf q)=\min\{h_A(\mathbf q),d_{\mathrm{obs}}(\mathbf q)-\delta_{\mathrm{obs}}\}.
$$

The 10 mm margin is an initial analysis setting, **not a validated protective separation distance**.

## 5. Per-query processing

1. **Forward kinematics:** Set the six joint positions in MuJoCo and call `mj_forward()`; no `mj_step()` or real-time physics integration is required.
2. **Environmental clearance:** Compute world-Z extrema of each collision geom. Primitive geoms use analytical support formulas; inline mesh geoms use compiled vertex projections rather than bounding-sphere radii.
3. **Self-collision:** Evaluate eligible collision-geometry pairs using `mujoco.mj_geomDistance()` and retain the minimum distance and closest pair.
4. **Optional obstacles:** For explicitly configured obstacle geoms, evaluate robot–obstacle distances and retain the minimum.
5. **Classification:** Compare clearances against thresholds and return a structured result.

**Safety label bits:**

| Bit value | Meaning |
|---:|---|
| 1 | Lower Z boundary violated |
| 2 | Upper Z boundary violated |
| 4 | Self-collision clearance below margin |
| 8 | Named static-obstacle clearance below margin |

Multiple violations are represented by bitwise OR. If no obstacles are configured, obstacle distance is reported as $+\infty$ and bit 8 is never set.

## 6. Runtime configuration and API

Example YAML additions:

```yaml
robot:
  xml_path: /gello/offline_safety/model/ur5e_with_racket_v2.xml
  use_stl_visual: false
  unlimited_joint_bounds: [-6.28318530718, 6.28318530718]
environment:
  z_min: 0.0
  z_max: 1.3
collision:
  minimum_separation_m: 0.01
  distance_cutoff_m: 10.0
runtime_collision:
  obstacle_margin_m: 0.01
  obstacle_geom_names: []
```

Example Python usage (after loading `cfg` from YAML):

```python
from offline_safety.model import Robot
from offline_safety.runtime_collision import RuntimeCollisionChecker

robot = Robot(cfg)
checker = RuntimeCollisionChecker(robot, cfg)
q = [0.0, 0.0, 0.0, 4.712, -4.722, -1.571]
result = checker.check(q)

print('safe:', result.safe)
print('label:', result.label)
print('self clearance [m]:', result.self_distance)
print('environment clearance [m]:', result.environment_clearance)
print('query latency [ms]:', result.elapsed_ns / 1e6)
```

The `Robot`/`MjData` state is mutable. Do not share one checker across concurrent threads without synchronization; use a separate instance per worker.

## 7. Latency benchmark

The benchmark uses `time.perf_counter_ns()` to time forward kinematics, environment clearance, self-distance, optional obstacle distance and total query time. Warm-up queries are excluded. It supports either a saved NPZ configuration dataset or newly generated scrambled Sobol configurations.

```bash
cd /gello
python3 -m offline_safety.benchmark_runtime \
  --config /gello/offline_safety.yaml \
  --npz /gello/outputs/offline_safety/joint_safe_set.npz \
  --samples 4096 --warmup 200 --repeat 3 \
  --output /gello/outputs/offline_safety/runtime_benchmark
```

This command requests 200 warm-up queries and $4096\times3=12{,}288$ measured queries. Outputs:

- `runtime_latency_samples.csv`: per-query durations (nanoseconds), classification and clearances.
- `runtime_latency_summary.json`: **P1, mean, median, Q3/P75, P99, minimum and maximum** latency (milliseconds), overall and by processing stage.

### Preliminary measured results: Setting A (before adding base collision geometry)

| Metric | Observed latency |
|---|---:|
| P99 | **0.449 ms** |
| Maximum observed | **2.13 ms** |

*These values were reported from the user's local benchmark. The underlying CSV, CPU model, benchmark sample count and full latency distribution were not provided for independent verification. Mean, median, P1 and Q3 are deliberately not fabricated.*

At a nominal 100 Hz loop ($T=10$ ms), P99 collision-check latency occupies $0.176/10\times100=1.76\%$ of one period; the observed maximum occupies $3.10\%$. These figures are encouraging for integration, but they exclude ROS transport, sensing, controller inference, actuation and OS scheduling jitter. P99 is not a hard worst-case execution-time bound.

## 8. Limitations and validation before deployment

- **Static only:** A safe current configuration does not guarantee a safe trajectory to the next configuration. Check swept paths or sufficiently conservative interpolated states and account for stopping distance.
- **Known geometry only:** Setting A does not detect arbitrary workspace objects. Optional obstacle checks require named static geoms in the MJCF. Moving obstacles are not tracked by this implementation.
- **Pair exclusions:** Direct parent–child and same-body pairs are excluded; inspect whether any racket–wrist collision of interest is thereby omitted.
- **Mesh and distance fidelity:** Verify the compiled inline racket meshes, contact margins, `mj_geomDistance()` behavior near zero, and exact vertical extrema for representative robot poses.
- **Benchmark representativeness:** Re-run under deployment CPU load, with the same model, obstacle count, query frequency and container resource limits. Record the MuJoCo version and CPU characteristics.
- **No automatic intervention:** The checker reports a safety label and distances; it does not stop the robot, modify commands or implement a control barrier function.
- **No formal certification:** The output is a geometric clearance assessment, not a guarantee of physical collision avoidance.

## 9. Conclusion

For the current UR5e+racket Setting A, direct minimum-distance evaluation eliminates the need to search a large offline danger-point database for each runtime query. The **pre-base-model** preliminary **P99 = 0.176 ms** and **maximum observed = 0.310 ms** suggest that the computation itself is lightweight relative to a 10 ms control period. The next engineering step is to validate collision-pair completeness and clearance fidelity, then evaluate end-to-end timing and motion-aware safety filtering before robot deployment.
