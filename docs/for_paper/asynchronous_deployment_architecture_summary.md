# Asynchronous Visuomotor Policy Deployment with Latency-Aware Replanning, Full-Horizon Safety Buffering, and Smoothstep Trajectory Transitions

> **Purpose:** Publication-ready methodology section summarizing the refactored asynchronous deployment architecture shared by **AsyncDP** (`diffusion_pkg`) and **AsyncFlow** (`flow_pkg`) for 60 Hz dynamic robotic manipulation.

---

## 1. Overview

In dynamic robotic manipulation such as high-speed batting, iterative action-chunk generators—including Denoising Diffusion Implicit Models (DDIM) and Conditional Flow Matching (CFM) policies—often exhibit inference latencies exceeding a single robot control interval ($\Delta t = 1/60\,\mathrm{s} \approx 16.67\,\mathrm{ms}$). Under conventional synchronous chunk execution, newly inferred trajectories are delayed by the full inference time and applied only after the preceding chunk is exhausted, introducing open-loop staleness and inter-chunk velocity discontinuities.

To address these limitations, we employ a decoupled, multi-threaded asynchronous deployment framework consisting of four tightly integrated stages:

1. **Timestamped Observation-History Management** with compact `uint8` visual storage and optional real-time DIS optical flow.
2. **Asynchronous GPU Action Generation** using Automatic Mixed Precision (AMP) with `float32` numerical safeguards and startup warmup.
3. **Switchable Full-Horizon Storage with Nominal-Cadence Prefetching** that separates the safety cushion horizon from the replanning trigger rate.
4. **Timestamp-Aligned Action Replacement** governed by an $L_2$ action-disagreement guard and a finite-duration cubic smoothstep transition, followed by an independent motion-limit command filter.

---

## 2. System Architecture Diagram

```text
+---------------------------------------------------------------------------------+
|                         ROS 2 Multi-Threaded Executor                           |
|                                                                                 |
|  [Sensors @ >=60 Hz]                                                            |
|   - Stereo RGB (left/right)  --->  Optional Real-Time DIS Optical Flow (4 imgs) |
|   - Robot Joint State q_t    --->  ObservationBuffer / ForceObservationBuffer   |
|   - Calibrated F/T Wrench F_t      (baseline: 6D, force modes: 12D)             |
|                                           |                                     |
|                                           v  (compact uint8 CHW + float32 q/F)  |
|                            +-----------------------------+                      |
|                            |  ObservationHistory (N_o=2) |                      |
|                            |  gap guard: max_image_age   |                      |
|                            +-----------------------------+                      |
|                                           |                                     |
|                    window O_{t_o}         | (when N_rem <= N_p^{sched})         |
|                    (non-blocking submit)  v                                     |
|                 +--------------------------------------------+                  |
|                 |   Dedicated GPU Worker Thread (1 worker)   |                  |
|                 |   - uint8 [0,255] -> float32 [0,1] on GPU  |                  |
|                 |   - State MIN_MAX norm (float32)           |                  |
|                 |   - AMP Vision Encoder + 1D UNet (bf16)    |                  |
|                 |   - DDIM / Euler ODE step accum. (float32) |                  |
|                 |   - Action inverse MIN_MAX (float32)       |                  |
|                 +--------------------------------------------+                  |
|                                           |                                     |
|                                           v  ActionPlan (t_o, A^{new}, sigma)   |
|                            +-----------------------------+                      |
|                            | Overrun Guard:              |                      |
|                            | drop if T_inf > T_inf^{max} |---> update T_inf^95  |
|                            +-----------------------------+                      |
|                                           |                                     |
|                                           v                                     |
|  [60 Hz Control Timer]     +-----------------------------+                      |
|   monotonic time t_c  ---> |      ActionScheduler        |                      |
|                            |  - k_stale alignment        |                      |
|                            |  - L2 jump guard (d_max)    |                      |
|                            |  - Cubic smoothstep blend   |                      |
|                            +-----------------------------+                      |
|                                           |                                     |
|                                           v  /learned_qdot_raw  (60 Hz, 6D)     |
|                            +-----------------------------+                      |
|                            | Independent Command Filter  |                      |
|                            | (act_runner filter)         |                      |
|                            | arming, watchdogs, v/a lim. |                      |
|                            +-----------------------------+                      |
|                                           |                                     |
|                                           v  speedJ command                     |
|                                    [ UR5e Robot ]                               |
+---------------------------------------------------------------------------------+
```

---

## 3. Mathematical Formulation

### 3.1 Timestamped Observation History

At discrete control step $t$, the robot observation is represented as

$$
\mathbf{o}_t = \left[\mathbf{q}_t, \mathbf{F}_t, \mathbf{I}_t\right],
$$

where $\mathbf{q}_t \in \mathbb{R}^6$ denotes robot joint angles, $\mathbf{F}_t \in \mathbb{R}^6$ denotes calibrated end-effector force/torque measurements (omitted for the baseline formulation), and $\mathbf{I}_t$ denotes visual observations comprising either two raw RGB images (`none`) or two raw RGB images concatenated with two real-time Dense Inverse Search (DIS) optical-flow visualizations (`dis`).

For observation horizon $N_o$, the asynchronous history buffer maintains the contiguous temporal window

$$
\mathcal{O}_t = \left\{\mathbf{o}_{t-N_o+1}, \ldots, \mathbf{o}_t\right\}. \tag{1}
$$

To prevent transient camera-frame jitter from clearing the history prematurely, a maximum inter-observation gap $T_{\mathrm{gap}}$ is enforced; observations with non-monotonic timestamps trigger a reset of $\mathcal{O}_t$.

### 3.2 Asynchronous Action-Chunk Generation

Given $\mathcal{O}_{t_o}$ acquired at monotonic receipt time $t_o$, the policy generates a denoised future joint-velocity chunk

$$
\hat{\mathbf{A}}_{t_o} = \pi_\theta(\mathcal{O}_{t_o}) = \left[\hat{\mathbf{a}}_{t_o \mid t_o}, \hat{\mathbf{a}}_{t_o+1 \mid t_o}, \ldots, \hat{\mathbf{a}}_{t_o + N_{\mathrm{plan}} - 1 \mid t_o}\right], \tag{2}
$$

where $N_{\mathrm{plan}} \in [N_a^{\mathrm{nom}}, H - N_o + 1]$ is the configurable **stored plan horizon**, $H$ is the model's full prediction horizon, and $N_a^{\mathrm{nom}}$ is the checkpoint's nominal execution horizon.

- For **Diffusion Policy (AsyncDP)**, $\hat{\mathbf{A}}_{t_o}$ is produced via iterative reverse DDIM steps:
  $$
  \mathbf{A}^{(k-1)} = \mathcal{D}_\theta\!\left(\mathbf{A}^{(k)}, k, \mathcal{O}_{t_o}\right). \tag{3a}
  $$
- For **Conditional Flow Matching (AsyncFlow)**, $\hat{\mathbf{A}}_{t_o}$ is produced via $K$ explicit Euler ODE integration steps from $s = 0$ to $s = 1$:
  $$
  \mathbf{A}_{i+1} = \mathbf{A}_i + \frac{1}{K}\, v_\theta\!\left(\mathbf{A}_i, \frac{i}{K}, \mathcal{O}_{t_o}\right), \quad i = 0, \ldots, K-1. \tag{3b}
  $$

Under CUDA AMP, the vision encoder and temporal U-Net velocity/noise network operate in reduced precision (`bfloat16` on Ampere+ GPUs, `float16` otherwise), while state normalization, iterative state accumulation ($\mathbf{A}_{i+1}$), and action denormalization are strictly performed in `float32` to prevent numerical drift.

### 3.3 Latency-Aware Action Alignment

Let $t_c$ denote the current command-publication time and $\Delta t = 1 / f_c$ denote the nominal control period ($f_c = 60\,\mathrm{Hz}$). The elapsed number of control intervals since observation receipt is

$$
k_{\mathrm{stale}} = \left\lfloor \frac{t_c - t_o}{\Delta t} \right\rfloor. \tag{4}
$$

The first executable action from the newly completed plan is

$$
\hat{\mathbf{a}}_{t_o + k_{\mathrm{stale}} \mid t_o}, \tag{5}
$$

and all preceding prefix actions ($k < k_{\mathrm{stale}}$) are discarded. The remaining valid horizon of an active plan is

$$
N_{\mathrm{rem}}(t_c) = \max\!\left(0,\; N_{\mathrm{plan}} - k_{\mathrm{stale}}\right). \tag{6}
$$

A candidate plan is rejected if its sampling latency exceeds $T_{\mathrm{inf}}^{\max}$ or if its total age satisfies $t_c - t_o \ge T_{\mathrm{age}}^{\max}$. Dropped overrun samples still update the upper-tail latency estimator $T_{\mathrm{inf}}^{95}$ so that subsequent prefetch decisions adapt conservatively.

### 3.4 Switchable Full-Horizon Storage with Nominal-Cadence Prefetching

When full-horizon storage is enabled ($N_{\mathrm{plan}} = H - N_o + 1$, e.g., $31$ steps $= 516.7\,\mathrm{ms}$ at $60\,\mathrm{Hz}$), naively thresholding on $N_{\mathrm{rem}}$ directly would delay replanning until the tail of the horizon is nearly exhausted. Instead, we anchor prefetching to the **nominal** execution window $N_a^{\mathrm{nom}}$:

$$
N_p^{\mathrm{eff}} = \max\!\left(N_p,\; \left\lceil f_c \left(T_{\mathrm{inf}}^{95} + T_m\right) \right\rceil\right), \tag{7}
$$

$$
N_{\mathrm{tail}} = N_{\mathrm{plan}} - N_a^{\mathrm{nom}}, \qquad N_p^{\mathrm{sched}} = N_p^{\mathrm{eff}} + N_{\mathrm{tail}}. \tag{8}
$$

A new GPU inference job is dispatched whenever

$$
N_{\mathrm{rem}}(t_c) \le N_p^{\mathrm{sched}}, \tag{9}
$$

provided no inference worker is currently busy and no fresher plan is already pending activation. Consequently, the policy replans on the exact same cadence as standard $N_a^{\mathrm{nom}}$-step execution during nominal operation, while the extra $N_{\mathrm{tail}}$ steps serve solely as a safety cushion during transient GPU latency spikes.

### 3.5 Timestamp-Aligned Replacement and Transition Guard

When a new plan $\mathbf{A}^{\mathrm{new}}$ becomes available and no blend transition is currently in progress, both the active plan $\mathbf{A}^{\mathrm{old}}$ and $\mathbf{A}^{\mathrm{new}}$ are evaluated at the same command timestamp $t_c$. Their instantaneous $L_2$ joint-velocity disagreement is

$$
d_t = \left\| \mathbf{a}_{\mathrm{new}}(t_c) - \mathbf{a}_{\mathrm{old}}(t_c) \right\|_2. \tag{10}
$$

The replacement is accepted only if

$$
d_t \le d_{\max}, \tag{11}
$$

preventing abrupt trajectory switching under large inter-chunk prediction disagreement.

### 3.6 Cubic Smoothstep Trajectory Transition

Upon accepting a replacement at initiation time $t_s$, the executed raw command is blended over a finite duration $T_b = N_b \Delta t$ ($N_b = 3$ steps, nominally $50\,\mathrm{ms}$ at $60\,\mathrm{Hz}$):

$$
\mathbf{a}_t = (1 - \alpha_t)\,\mathbf{a}_{\mathrm{old}}(t_c) + \alpha_t\,\mathbf{a}_{\mathrm{new}}(t_c), \tag{12}
$$

$$
\alpha_t = 3 s_t^2 - 2 s_t^3, \qquad s_t = \operatorname{clip}\!\left(\frac{t_c - t_s}{T_b},\; 0,\; 1\right). \tag{13}
$$

The cubic smoothstep satisfies $\alpha(0) = 0$, $\alpha(1) = 1$, and $\alpha'(0) = \alpha'(1) = 0$, yielding a smooth weight transition with strictly finite duration.

### 3.7 Decoupled Safety Command Filtering

The node publishes only the raw predicted joint velocity $\dot{\mathbf{q}}_t^{\mathrm{raw}} = \mathbf{a}_t$ on `/learned_qdot_raw`. An independent downstream command-filtering node (`act_runner filter`) computes

$$
\dot{\mathbf{q}}_t^{\mathrm{cmd}} = \mathcal{F}\!\left(\dot{\mathbf{q}}_t^{\mathrm{raw}}\right), \tag{14}
$$

enforcing software arming, watchdogs, velocity limits, and acceleration limits prior to dispatching `speedJ` commands to the UR5e driver.

---

## 4. Key Implementation Details

| Component | Design Choice | Rationale |
| :--- | :--- | :--- |
| **Image transport in buffer** | Store contiguous `uint8` $(3, H, W)$ tensors in CPU `ObservationHistory`; scale by $1/255$ on GPU | Eliminates per-frame `float32` CPU copy overhead and cuts host-to-device bandwidth by $4\times$. |
| **Normalization boundary** | `FlowPolicy` embeds its fitted `MeanStdNormalizer` (`MIN_MAX` for state/action) inside `model.pt`; `DiffusionPolicy` uses LeRobot's external `preprocessor`/`postprocessor` | Guarantees identical training/runtime scaling with zero double-normalization risk. |
| **AMP + `float32` fallback** | `use_amp: true`, `amp_dtype: auto` (`bfloat16` on Ampere+); startup `warmup_iters: 3` checks finiteness | Accelerates ResNet18 + 1D U-Net by $1.5\times$–$3\times$ with automatic `float32` fallback if unsupported ops or `NaN`/`Inf` arise. |
| **CPU thread budget** | `torch_num_threads: 2`, `executor_threads: 4` | Prevents PyTorch thread pools from starving OpenCV DIS optical flow and `/ur_ft` callbacks. |
| **Operator telemetry** | `/learning_controller/status` JSON includes `ft_calibrated`, `obs_ready`, `amp_enabled`, `plan_action_steps`, `sampling_latency_sec`, `effective_prefetch_threshold` | Enables unambiguous pre-arming safety checks and latency profiling across all four policy families. |
| **Lifecycle safety** | Timer cancelled before closing GPU worker pool; `reset()` drains and absorbs stale in-flight futures | Prevents shutdown deadlocks and post-reset exceptions during emergency stops or calibration resets. |

---

## 5. Publication-Ready Paragraph

> **Asynchronous Visuomotor Policy Deployment.** To ensure responsive control in dynamic robotic manipulation under non-negligible inference latency, we deploy our temporal U-Net action-chunk policies (DDIM and Conditional Flow Matching) within a decoupled, multi-threaded asynchronous framework. A timestamped observation buffer maintains the most recent sensory window independently of command execution, storing compact `uint8` visual frames (RGB and optional real-time DIS optical flow) that are transferred and scaled on the GPU. Policy inference executes in a dedicated worker thread using Automatic Mixed Precision (AMP) for the vision encoder and temporal U-Net backbone while preserving `float32` precision for normalization, iterative integration, and denormalization. Each generated chunk can store the full denoised future horizon ($H - N_o + 1 = 31$ steps at $60\,\mathrm{Hz}$) as a safety cushion against transient latency spikes, while latency-aware prefetching remains anchored to the nominal execution horizon using a rolling 95th-percentile latency estimate. Completed plans are aligned to the current control timestamp by discarding elapsed prefix actions, vetted by an $L_2$ disagreement guard, and blended into the active trajectory via a finite-duration cubic smoothstep transition before passing through an independent command filter that enforces physical robot motion limits.