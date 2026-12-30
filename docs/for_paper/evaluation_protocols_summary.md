# Offline Evaluation Protocols and Quantitative Metrics for Visuomotor Manipulation Policies

> **Purpose:** Publication-ready methodology specification defining the held-out dataset split, dual offline evaluation protocols, reference conventions, UR5e forward-kinematics error metrics, auxiliary wrench-forecast diagnostics, and hierarchical figure structure shared across `act_pkg`, `touch_pkg`, `diffusion_pkg`, and `flow_pkg`.

---

## 1. Held-Out Evaluation Dataset Design

All models are evaluated strictly on **24 held-out validation episodes** (raw episode IDs `101–124`), completely disjoint from the training split. The 24 episodes form a balanced $3 \times 4 \times 2$ factorial design covering **3 environmental conditions** and **12 spatial sub-settings** (two independent trials per sub-setting):

| Condition Name | Raw Episode IDs | Target Positions | Camera Gain (vs. Train 18–20) | Trials per Position |
| :--- | :---: | :---: | :---: | :---: |
| **`seen_dark`** | `101–108` | `a, b, c, d` (seen) | `10` (darker) | 2 (8 total) |
| **`unseen_normal`** | `109–116` | `e, f, g, h` (unseen) | `18` (same brightness) | 2 (8 total) |
| **`unseen_dark`** | `117–124` | `e, f, g, h` (unseen) | `10` (darker) | 2 (8 total) |

Every evaluation run validates exact episode coverage (`101–124`), consecutive frame indexing, two-trials-per-position balance from `evaluation_episode_positions.csv`, and valid hitting image frame indices $t_{\mathrm{hit}}$ from `image_frame_index.csv`.

---

## 2. Dual Offline Evaluation Protocols

Because offline evaluation replays recorded sensory observations rather than closed-loop robot dynamics, each policy is scored under two complementary protocols (averaged across 5 fixed, unique noise seeds $\{0, 1, 2, 3, 4\}$ for stochastic policies):

1. **`teacher_forced` (Single-Step Replanning):** The policy replans at every frame $i$ and executes the immediate action at chunk index $k_{\mathrm{offset}} = N_o - 1$. This isolates instantaneous visuomotor prediction accuracy free from open-loop compounding drift.
2. **`chunked_replay` (Open-Loop Chunk Execution):** The policy replans every $N_{\mathrm{exec}} = 8$ frames ($133.3\,\mathrm{ms}$ at $60\,\mathrm{Hz}$) and executes the predicted action chunk open-loop at indices $k_{\mathrm{offset}} + (i \bmod N_{\mathrm{exec}})$ between replans. This directly tests multi-step temporal consistency and chunk-boundary smoothness.

*Qualification:* Both protocols evaluate recorded observations; closed-loop contact dynamics and real-time latency effects are quantified separately during physical deployment.

---

## 3. Reference Trajectory Conventions

To maintain strict parity across all four architectures (`act_pkg`, `touch_pkg`, `diffusion_pkg`, and `flow_pkg`), the following ground-truth reference streams are used:

| Metric Category | Default Reference | Processing |
| :--- | :---: | :--- |
| **Action Velocity Prediction** | `q_gello` | 2nd-order central numerical derivative $\dot{\mathbf{q}}_{\mathrm{gello}}$ |
| **Joint-Angle Reconstruction** | `q_robot` | Trapezoidal integration from $\mathbf{q}_{\mathrm{robot}}(t_0)$ |
| **End-Effector (EE) Pose** | FK(`q_robot`) | Calibrated UR5e forward kinematics (`act_pkg.robot.ur5e_fk`) |
| **Joint Acceleration** | `q_gello` | Zero-phase 2nd-order Butterworth LPF ($f_c = 5.0\,\mathrm{Hz}$) + central derivative |

---

## 4. Quantitative Metrics

For every metric, distributions are summarized using **Q1 (25th percentile)**, **Median (Q2, 50th percentile)**, **Q3 (75th percentile)**, **Q4 (Maximum)**, **Mean**, and **RMSE**. Force $[\mathrm{N}]$ and torque $[\mathrm{Nm}]$ distributions are **never mixed**.

### 4.1 Overall Joint-Angle Reconstruction Error
Reconstructed joint angles $\hat{\mathbf{q}}(t)$ are obtained by trapezoidal integration of predicted joint velocities $\hat{\dot{\mathbf{q}}}(t)$ starting from $\mathbf{q}_{\mathrm{robot}}(t_0)$:

$$
e_q(t) = \frac{1}{6} \sum_{j=1}^{6} \left| \hat{q}_j(t) - q_{\mathrm{robot}, j}(t) \right| \quad [\mathrm{rad}].
$$

Evaluated across **all timesteps** (`overall`).

### 4.2 Hitting-Time Joint-Angle Reconstruction Error
Same metric $e_q(t)$ restricted to the dynamic impact window:

$$
\left| t - t_{\mathrm{hit}} \right| \le 2.0\,\mathrm{s} \quad (\text{window: } \texttt{impact\_pm2s}).
$$

### 4.3 Overall End-Effector (EE) Pose Error
Using the calibrated UR5e forward-kinematics transformation $T_{06}(\mathbf{q}) \in \mathrm{SE}(3)$:

- **TCP Position Error $[\mathrm{mm}]$:**
  $$
  e_{\mathrm{pos}}(t) = 1000 \cdot \left\| \mathbf{p}(\hat{\mathbf{q}}(t)) - \mathbf{p}(\mathbf{q}_{\mathrm{robot}}(t)) \right\|_2.
  $$
- **TCP Geodesic Orientation Error $[\mathrm{deg}]$:**
  $$
  e_{\mathrm{ori}}(t) = \frac{180}{\pi} \arccos\!\left(\operatorname{clip}\!\left(\frac{\operatorname{tr}\!\left(\hat{\mathbf{R}}(t)^\top \mathbf{R}(t)\right) - 1}{2},\; -1,\; 1\right)\right).
  $$

Evaluated across **all timesteps** (`overall`). Unwrapped ZYX Euler angles (Roll, Pitch, Yaw $[\mathrm{deg}]$) are computed solely for human-readable episode trace visualization.

### 4.4 Hitting-Time End-Effector (EE) Pose Error
Same position ($e_{\mathrm{pos}}$) and geodesic orientation ($e_{\mathrm{ori}}$) errors restricted to $\left| t - t_{\mathrm{hit}} \right| \le 2.0\,\mathrm{s}$ (`impact_pm2s`).

### 4.5 Auxiliary Wrench Prediction Error (Force-Dreaming Only)
For `force_dreaming` checkpoints, the auxiliary one-step ($t+1$) wrench forecast $\hat{\mathbf{F}}_{t+1} = [\hat{\mathbf{f}}_{t+1}, \hat{\boldsymbol{\tau}}_{t+1}]$ is scored strictly on **fresh planning steps** so that every sample shares an identical prediction lead time:

- **Force L2 Norm Error $[\mathrm{N}]$:** $e_F(t) = \|\hat{\mathbf{f}}_{t+1} - \mathbf{f}_{t+1}\|_2$
- **Torque L2 Norm Error $[\mathrm{Nm}]$:** $e_\tau(t) = \|\hat{\boldsymbol{\tau}}_{t+1} - \boldsymbol{\tau}_{t+1}\|_2$
- **Per-Axis Signed & Absolute Errors:** $F_x, F_y, F_z$ $[\mathrm{N}]$ and $T_x, T_y, T_z$ $[\mathrm{Nm}]$.

Evaluated across **all valid replanning steps** (`overall`).

### 4.6 Hitting-Time Wrench Prediction & Peak Diagnostics (Force-Dreaming Only)
Same wrench error distributions restricted to the tight contact window:

$$
\left| t - t_{\mathrm{hit}} \right| \le 0.5\,\mathrm{s} \quad (\text{window: } \texttt{impact\_pm0p5s}),
$$

plus **impact peak diagnostics** (exported to `wrench_impact_peaks.csv`) comparing predicted vs. measured peak force/torque norms and peak timing:

- Magnitude error (signed & absolute): $\max_t \|\hat{\mathbf{f}}(t)\|_2 - \max_t \|\mathbf{f}(t)\|_2$ $[\mathrm{N}]$ (and analogously $[\mathrm{Nm}]$).
- Timing error (signed & absolute): $\arg\max_t \|\hat{\mathbf{f}}(t)\|_2 - \arg\max_t \|\mathbf{f}(t)\|_2$ $[\mathrm{s}]$.

---

## 5. Three-Tier Comparison & Figure Hierarchy

1. **Model-Formulation Level** (generated directly by each package's `evaluate_figures.py`):
   - Per-episode reconstruction traces: `figures/joint_angles/`, `figures/ee_pose/`, and `figures/wrench/` (force-dreaming only).
   - 3-condition boxplots (`seen_dark`, `unseen_normal`, `unseen_dark`) and 12-subsetting boxplots (`seen_dark_a`..`unseen_dark_h`) for both `overall` and impact windows (`impact_pm2s` / `impact_pm0p5s`).
   - Per-axis wrench error boxplots (3-axis force $[\mathrm{N}]$ and 3-axis torque $[\mathrm{Nm}]$ kept separate).
2. **Intra-Backbone Holistic Level** (aggregating CSV outputs across formulations within one backbone):
   - Side-by-side boxplots comparing `baseline` vs. `force_conditioned` vs. `force_dreaming`.
3. **Inter-Backbone Comparison Level** (aggregating CSV outputs across all four backbones):
   - Same-formulation comparison across `ACT`, `Touch-ACT`, `Diffusion Policy`, and `Flow Matching`.
   - Best-formulation-per-backbone holistic comparison.

---

## 6. Publication-Ready Paragraph

> **Offline Evaluation Protocol.** All policies are evaluated on 24 held-out validation episodes (`101–124`) structured as a balanced $3 \times 4 \times 2$ design spanning three lighting/position conditions (`seen_dark`, `unseen_normal`, and `unseen_dark`) and 12 spatial sub-settings (two trials per position). Each model is assessed under two recorded-observation protocols averaged over five fixed noise seeds: `teacher_forced` single-step replanning and `chunked_replay` open-loop execution with $N_{\mathrm{exec}} = 8$ steps ($133.3\,\mathrm{ms}$ at $60\,\mathrm{Hz}$). Kinematic performance is quantified by joint-angle reconstruction MAE $[\mathrm{rad}]$ relative to `q_robot` and end-effector position $[\mathrm{mm}]$ and $\mathrm{SO}(3)$ geodesic orientation $[\mathrm{deg}]$ errors computed via calibrated UR5e forward kinematics, reported across both the full trajectory and a $\pm 2.0\,\mathrm{s}$ window centered at the annotated hitting frame. For force-dreaming policies, physical one-step ($t+1$) wrench forecasts are additionally evaluated separately for force $[\mathrm{N}]$ and torque $[\mathrm{Nm}]$ across the full episode and a $\pm 0.5\,\mathrm{s}$ contact window, including peak-magnitude and peak-timing errors. All metrics are reported as non-parametric boxplots (Q1, median, Q3, and maximum) alongside per-episode reconstruction traces.