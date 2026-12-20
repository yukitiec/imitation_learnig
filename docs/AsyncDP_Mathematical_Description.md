# 4. Publication-ready mathematical description of AsyncDP
![Async. DP Inference (after 2nd)](async_dp_inference_2.png)

## Asynchronous Diffusion Policy with Latency-Aware Replanning and Smooth Trajectory Transitions

### 4.1 Overview

To improve the responsiveness of diffusion-based visuomotor control in dynamic robotic manipulation, we employ an asynchronous action-generation framework that decouples observation acquisition, policy inference, and robot command publication.

Unlike conventional chunk-based execution, where newly generated action sequences are applied only after the preceding chunk has been exhausted, the proposed framework supports latency-aware replanning and temporally aligned replacement of ongoing action sequences.

To mitigate command discontinuities caused by replacing previously generated trajectories, a short smoothstep transition is introduced between the currently executing and newly predicted action sequences.

The framework consists of three components:

1. Timestamped observation-history management.
2. Asynchronous diffusion-based action generation.
3. Latency-aware action scheduling with smooth trajectory transitions.

### 4.2 Timestamped observation history

Let the robot observation at discrete timestep $t$ be:

$$
\mathbf{o}_t = \left[\mathbf{q}_t,\mathbf{F}_t,\mathbf{I}_t\right]
$$

where:

- $\mathbf{q}_t\in\mathbb{R}^6$ denotes robot joint positions.
- $\mathbf{F}_t\in\mathbb{R}^6$ denotes force/torque measurements, when available.
- $\mathbf{I}_t$ denotes visual observations, including RGB images and optional optical-flow representations.

For the baseline policy, the force/torque component is omitted.

Given an observation horizon $N_o$, the policy maintains:

$$
\boxed{\mathcal{O}_t=\left\{\mathbf{o}_{t-N_o+1},\ldots,\mathbf{o}_t\right\}} \tag{1}
$$

The observation history is updated independently of the action-execution process.

This separation allows the policy to construct temporally consistent observation windows even when action generation and execution proceed at different rates.

### 4.3 Asynchronous diffusion-based action generation

The diffusion policy generates an action sequence conditioned on the observation history:

$$
\boxed{\hat{\mathbf{A}}_t=\pi_\theta(\mathcal{O}_t)} \tag{2}
$$

where:

$$
\hat{\mathbf{A}}_t=\left[\hat{\mathbf{a}}_{t|t},\hat{\mathbf{a}}_{t+1|t},\ldots,\hat{\mathbf{a}}_{t+N_a-1|t}\right]
$$

and $N_a$ denotes the action-execution horizon.

The notation $\hat{\mathbf{a}}_{t+k|t}$ represents the action intended for timestep $t+k$, predicted using observations available at timestep $t$.

The diffusion model generates the sequence through iterative denoising:

$$
\mathbf{A}^{(k-1)}=\mathcal{D}_\theta\left(\mathbf{A}^{(k)},k,\mathcal{O}_t\right) \tag{3}
$$

where $\mathcal{D}_\theta$ denotes the diffusion reverse-step operator, including the learned denoising network and scheduler.

Because diffusion inference involves multiple sequential denoising steps, its execution time may exceed one robot control interval.

We therefore execute policy inference in a dedicated worker, while the robot command publisher continues operating independently.

### 4.4 Latency-aware action alignment

Let:

- $t_o$ denote the timestamp associated with the observation used for inference.
- $t_c$ denote the current command-execution time.
- $\Delta t$ denote the nominal control interval.

The number of elapsed action intervals is:

$$
\boxed{k_{\mathrm{stale}}=\left\lfloor\frac{t_c-t_o}{\Delta t}\right\rfloor} \tag{4}
$$

The first executable action from the newly generated sequence is:

$$
\boxed{\hat{\mathbf{a}}_{t_o+k_{\mathrm{stale}}|t_o}} \tag{5}
$$

Actions preceding this index are discarded because their intended execution times have already elapsed.

The remaining action horizon is:

$$
\boxed{N_{\mathrm{remaining}}=\max\left(0,N_a-k_{\mathrm{stale}}\right)} \tag{6}
$$

This prevents newly generated trajectories from being executed with an additional delay corresponding to their inference latency.

**Implementation qualification:** Your current runtime uses monotonic observation-receipt time as $t_o$. The mathematical formulation assumes that this timestamp represents the intended action-sequence origin. Actual camera exposure timing must be calibrated before claiming exact sensor-to-action alignment.

### 4.5 Latency-aware prefetch scheduling

To initiate action generation before the currently executing sequence becomes exhausted, we introduce a latency-aware prefetch condition.

Let:

- $N_p$ denote the configured prefetch threshold.
- $T_{\mathrm{inf}}^{95}$ denote the estimated 95th-percentile inference latency.
- $T_m$ denote an additional scheduling margin.
- $f_c$ denote the nominal control frequency.

The effective prefetch threshold is:

$$
\boxed{N_p^{\mathrm{eff}}=\max\left(N_p,\left\lceil f_c\left(T_{\mathrm{inf}}^{95}+T_m\right)\right\rceil\right)} \tag{7}
$$

A new inference request is initiated when:

$$
\boxed{N_{\mathrm{remaining}}\leq N_p^{\mathrm{eff}}} \tag{8}
$$

provided that no inference request is already running and no pending action sequence is awaiting activation.

The latency estimate is updated using recent inference measurements.

This scheduling mechanism accounts for changes in GPU sampling time and reduces dependence on a fixed prefetch threshold.

### 4.6 Timestamp-aligned action replacement

Let $\mathbf{A}^{\mathrm{old}}$ denote the currently executing action sequence and $\mathbf{A}^{\mathrm{new}}$ denote a newly generated sequence.

When the new sequence becomes available, both trajectories are indexed according to the same intended execution time.

The corresponding actions are $\mathbf{a}_{\mathrm{old}}(t)$ and $\mathbf{a}_{\mathrm{new}}(t)$.

Before initiating a transition, the disagreement between the two predictions is evaluated:

$$
\boxed{d_t=\left\|\mathbf{a}_{\mathrm{new}}(t)-\mathbf{a}_{\mathrm{old}}(t)\right\|_2} \tag{9}
$$

A transition is permitted when:

$$
\boxed{d_t\leq d_{\max}} \tag{10}
$$

where $d_{\max}$ denotes the maximum admissible action disagreement.

This condition prevents a newly generated sequence from abruptly replacing the current trajectory when the predicted actions differ substantially.

It should be noted that $d_{\max}$ is a trajectory-transition threshold rather than a physical acceleration constraint.

### 4.7 Smoothstep trajectory transition

To preserve continuity during action replacement, the executed action is computed as:

$$
\boxed{\mathbf{a}_t=(1-\alpha_t)\mathbf{a}_{\mathrm{old}}(t)+\alpha_t\mathbf{a}_{\mathrm{new}}(t)} \tag{11}
$$

The transition coefficient is defined using the cubic smoothstep function:

$$
\boxed{\alpha_t=3s_t^2-2s_t^3} \tag{12}
$$

where:

$$
\boxed{s_t=\operatorname{clip}\left(\frac{t-t_s}{T_b},0,1\right)} \tag{13}
$$

Here:

- $t_s$ denotes the transition initiation time.
- $T_b$ denotes the blending duration.
- $\alpha_t\in[0,1]$ determines the contribution of the new trajectory.

The smoothstep function satisfies:

$$
\alpha(0)=0,\qquad \alpha(1)=1
$$

and:

$$
\alpha'(0)=0,\qquad \alpha'(1)=0
$$

These properties provide a gradual change in the relative contribution of the old and new predictions.

Unlike simple exponential averaging, the transition has a finite, explicitly defined duration.

The zero endpoint derivatives apply to the blending coefficient, not necessarily to the resulting robot velocity or acceleration. Physical motion constraints must still be enforced separately.

### 4.8 Robot command publication

The final action command is obtained from the blended trajectory:

$$
\boxed{\dot{\mathbf{q}}^{\,\mathrm{raw}}_t=\mathbf{a}_t} \tag{14}
$$

The raw predicted joint velocity is subsequently processed by an independent command-filtering module:

$$
\boxed{\dot{\mathbf{q}}^{\,\mathrm{cmd}}_t=\mathcal{F}\left(\dot{\mathbf{q}}^{\,\mathrm{raw}}_t\right)} \tag{15}
$$

where $\mathcal{F}$ represents the existing velocity-filtering and acceleration-limiting pipeline.

This separation allows the asynchronous policy scheduler to focus on prediction freshness and temporal continuity, while the command-filtering module enforces the configured motion limits.

# 5. Summary of the proposed design

## Manuscript-ready paragraph

**Asynchronous Diffusion Policy with Latency-Aware Action Scheduling.** To improve responsiveness in dynamic robotic manipulation, we employ an asynchronous diffusion-based action-generation framework that separates observation acquisition, policy inference, and action execution. A timestamped observation buffer maintains the most recent sensory measurements independently of the action scheduler, enabling the diffusion policy to generate action sequences conditioned on temporally consistent observation histories. To compensate for variable inference latency, newly generated sequences are aligned with the current execution timestep, and actions whose intended execution times have elapsed are discarded. Inference prefetching is initiated according to the remaining action horizon and an estimate of the upper-tail sampling latency. Rather than waiting for the current action sequence to finish, the scheduler permits timestamp-aligned replacement using a short smoothstep transition between overlapping predictions. A transition guard rejects replacements exhibiting excessive action disagreement, while an independent command-filtering module remains responsible for enforcing physical motion constraints. The resulting architecture is designed to balance prediction freshness and trajectory continuity without blocking robot command publication during diffusion inference.
