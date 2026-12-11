## Verification of relationship between training frequency and inferene frequency

Your concern is valid. In , chunk_size, horizon, and n_action_steps are numbers of discrete action samples, not durations. Their physical duration is determined by the temporal spacing used during training. 

The central rule is: 

unless actions are explicitly resampled or the model was trained using temporally strided targets. 

Three frequencies must be separated 

Your system has three distinct rates: 

Rate 
	

Meaning 
	

Current value 

Dataset/model rate 
	

Temporal spacing between learned action samples 
	

60 Hz 

Learned-action publication rate 
	

Rate at which successive predicted actions are consumed 
	

Currently 20 Hz 

Low-level filter/control rate 
	

Rate at which the last learned action is filtered and sent to the robot 
	

100 Hz 

The 100 Hz command filter can interpolate/filter commands, but it does not change the intended temporal spacing of the learned action sequence. 

Current ACT timing 

Your train_act.yaml uses: 

1     fps: 60 

2     chunk_size: 60 

3     execution_horizon: 6 

Therefore: 

Full predicted horizon 

That interpretation is correct. 

Executed horizon at the trained rate 

The policy should nominally execute six predicted actions over 100 ms, then obtain or blend a new prediction. 

If those same six actions are published at 20 Hz 

That stretches the learned action trajectory by a factor of: 

So the deployed sequence becomes: 

1     Training: 

2     a1 at 0 ms 

3     a2 at 16.7 ms 

4     a3 at 33.3 ms 

5     a4 at 50.0 ms 

6     a5 at 66.7 ms 

7     a6 at 83.3 ms 

8      

9     Current 20 Hz deployment: 

10     a1 at 0 ms 

11     a2 at 50 ms 

12     a3 at 100 ms 

13     a4 at 150 ms 

14     a5 at 200 ms 

15     a6 at 250 ms 

This is a real temporal mismatch. It is not automatically corrected by the 100 Hz command filter. 

Is 60 Hz ACT deployment reasonable? 

Yes. For ACT, if inference and image processing can sustain 60 Hz, using: 

1     inference_rate_hz: 60.0 

is more temporally consistent with the training data. 

At 60 Hz: 

1     action period:       16.7 ms 

2     six-action horizon: 100 ms 

3     replanning rate:     10 Hz, if a new chunk is generated every six actions 

policies can maintain an action queue and return one action at a time; the expensive model call occurs when the relevant action queue is empty. [github.com] 

However, the node implementation must preserve that queue. If the ACT adapter resets the policy or reconstructs the full prediction independently on every timer callback, then inference_rate_hz: 60 requires the full ACT network to run within roughly 16.7 ms. Measure the actual adapter behavior before changing the rate. 

Suggested ACT configuration 

If the ACT model can generate a chunk sufficiently quickly: 

1     act_inference_node: 

2       ros__parameters: 

3         inference_rate_hz: 60.0 

4         maximum_inference_age_sec: 0.05 

For the filter: 

1     act_command_filter_node: 

2       ros__parameters: 

3         control_rate_hz: 100.0 

4         command_timeout_sec: 0.10 

5         action_lowpass_hz: 20.0 

A 0.50 s command timeout is very tolerant for batting. At 60 Hz, it permits approximately 30 missed learned-action updates. Start conservatively during debugging, but for final deployment consider approximately: 

1     0.05 to 0.10 seconds 

after measuring normal jitter and inference latency. 

Current Diffusion Policy timing 

Your Diffusion Policy has: 

1     horizon: 64 

2     n_action_steps: 6 

If training targets are sampled at 60 Hz: 

Prediction horizon 

Executed horizon at the trained rate 

Again, if six actions are consumed at 20 Hz: 

The six actions are therefore time-stretched threefold. 

Why 60 Hz is difficult for the current DP 

At 60 Hz, the interval between consecutive actions is: 

With six executable actions, a new chunk must be ready every: 

Your measured 16-step DDIM latency is approximately: 

Therefore, even asynchronous prefetch cannot fully solve the problem with: 

1     n_action_steps: 6 

The maximum prefetch starts when five actions remain, since the current chunk itself has only six actions: 

That is less than the measured 110 ms. 

So this combination is infeasible without occasional handoff misses: 

1     60 Hz publication 

2     6 executable actions 

3     110 ms sampling 

Two valid DP designs 

Design A: retain the 60 Hz learned action rate 

This is preferable for fast batting because it preserves the temporal resolution of the demonstrations. 

You then need either: 

A1. Reduce DDIM latency 

For example: 

1     num_inference_steps: 8 

If latency drops from approximately 110 ms to roughly 55–70 ms, then: 

1     inference_rate_hz: 60.0 

2     prefetch_remaining: 5 

provides: 

of asynchronous sampling margin. 

The acceptance criterion should be based on P99 latency: 

not merely the mean. 

A2. Increase n_action_steps 

For 110 ms sampling, the minimum number of look-ahead actions at 60 Hz is: 

Add margin: 

1     R = 8 or 9 

Since prefetch_remaining < n_action_steps, use something like: 

1     n_action_steps: 12 

and deploy with: 

1     inference_rate_hz: 60.0 

2     prefetch_remaining: 8 

3     maximum_sampling_latency_sec: 0.133 

This provides: 

of sampling margin. 

The 12-action execution chunk spans: 

This is temporally consistent with training and still allows replanning at 5 Hz. 

A reasonable first 60 Hz DP experiment is: 

1     policy: 

2       horizon: 64 

3       n_obs_steps: 2 

4       n_action_steps: 12 

5       num_inference_steps: 16 

Deployment: 

1     inference_rate_hz: 60.0 

2     prefetch_remaining: 8 

3     maximum_sampling_latency_sec: 0.133 

This likely requires retraining or, at minimum, regenerating a checkpoint configuration that was evaluated with the same action-selection semantics. Retraining is safer. 

Design B: intentionally train a 20 Hz policy 

If deployment at 20 Hz is operationally preferable, the correct solution is not simply to consume a 60 Hz trajectory at 20 Hz. Instead, create model targets at 20 Hz. 

For data collected at 60 Hz, select every third sample: 

1     60 Hz source: 

2     frame 0, 1, 2, 3, 4, 5, ... 

3      

4     20 Hz model: 

5     frame 0, 3, 6, 9, 12, 15, ... 

Then: 

Now: 

1     inference_rate_hz: 20.0 

2     n_action_steps: 6 

correctly represents: 

because the actions were trained 50 ms apart. 

Horizon settings for an intentionally 20 Hz model 

ACT 

For a one-second prediction horizon: 

1     chunk_size: 20 

2     execution_horizon: 6 

This gives: 

1     prediction horizon: 20 / 20 = 1.0 s 

2     execution horizon:   6 / 20 = 0.3 s 

Diffusion Policy 

The horizon must remain divisible by 8 because of the three U-Net downsampling levels. 

Options: 

1     horizon 16 at 20 Hz = 0.8 s 

2     horizon 24 at 20 Hz = 1.2 s 

3     horizon 32 at 20 Hz = 1.6 s 

The closest valid horizon around one second is: 

1     horizon: 24 

giving: 

A coherent 20 Hz DP configuration is: 

1     policy: 

2       horizon: 24 

3       n_obs_steps: 2 

4       n_action_steps: 6 

5       num_inference_steps: 16 

6       down_dims: [512, 1024, 2048] 

Deployment: 

1     inference_rate_hz: 20.0 

2     prefetch_remaining: 3 

3     maximum_sampling_latency_sec: 0.15 

That combination is internally consistent. 

Camera rate does not have to equal policy rate 

A 60 Hz camera can support either: 

1     60 Hz policy 

or: 

1     20 Hz policy using every third synchronized frame 

The policy rate should be selected based on task dynamics and computational feasibility, not simply copied from the camera rate. 

For batting: 

    camera capture at 60 Hz is useful for detecting rapid ball and bat changes; 

    action prediction at 60 Hz preserves demonstration timing; 

    control at 100–500 Hz lets the safety/controller layer interpolate and constrain commands; 

    DP denoising latency may require asynchronous sampling or fewer DDIM steps. 

You can also retain 60 Hz camera capture but run model inference at 20 Hz. In that case, train the model with 20 Hz temporal spacing, while selecting the freshest image at each 20 Hz model tick. 

How to determine the rates 

Use this procedure. 

Step 1: determine the required task bandwidth 

For batting, estimate the shortest event that materially changes the action. 

Examples: 

1     ball contact:       roughly several milliseconds 

2     final swing phase:  roughly 50–150 ms 

3     gross preparation:  several hundred milliseconds 

The learned policy will not directly close a millisecond-level contact loop from vision. The low-level robot controller handles the high-rate dynamics. But the learned policy should update several times across the final swing phase. 

A reasonable candidate range is: 

1     30–60 Hz learned-action publication 

For initial safe experiments: 

1     20 Hz 

may be acceptable, but it should be trained and evaluated as a 20 Hz policy. 

Step 2: define model sample period 

Choose: 

Examples: 

1     60 Hz → 16.7 ms 

2     30 Hz → 33.3 ms 

3     20 Hz → 50 ms 

Every action index in the predicted chunk represents this interval. 

Step 3: choose the physical prediction horizon 

Choose the desired future planning interval, for example: 

1     approximately 1.0 s 

Then compute: 

Examples: 

Model rate 
	

One-second ACT chunk 

60 Hz 
	

60 

30 Hz 
	

30 

20 Hz 
	

20 

For DP, round to a valid multiple of 8: 

Model rate 
	

Approximately one-second DP horizon 

60 Hz 
	

64, 1.067 s 

30 Hz 
	

32, 1.067 s 

20 Hz 
	

24, 1.2 s 

Step 4: choose execution duration 

Select a desired open-loop execution duration: 

Then: 

Typical candidates: 

1     100 ms for responsive replanning 

2     200 ms for slower expensive policies 

3     300 ms only when task dynamics permit it 

Examples: 

Model rate 
	

100 ms 
	

200 ms 
	

300 ms 

60 Hz 
	

6 
	

12 
	

18 

30 Hz 
	

3 
	

6 
	

9 

20 Hz 
	

2 
	

4 
	

6 

Your current ACT value: 

1     60 Hz, execution_horizon=6 

means 100 ms. 

Your current deployment interpretation: 

1     20 Hz, execution_horizon=6 

means 300 ms. 

Those are materially different control policies. 

Step 5: verify compute feasibility 

For synchronous inference: 

At 60 Hz: 

For asynchronous chunk generation: 

where (R) is prefetch_remaining. 

For your DP: 

1     mean ≈ 110 ms 

At 20 Hz with (R=3): 

This is feasible if: 

At 60 Hz with six action steps, it is not feasible because the maximum practical prefetch margin is below 100 ms. 

Step 6: measure control quality at matched timing 

For each candidate, evaluate: 

1     held-out action MAE/RMSE 

2     joint reconstruction error 

3     action jerk 

4     maximum acceleration 

5     deadline-miss fraction 

6     P50/P95/P99 inference latency 

7     handoff-miss fraction 

8     physical success rate 

9     contact-phase success rate 

Do not compare a 60 Hz model consumed at 20 Hz against a properly timed 60 Hz model and attribute the result only to model quality. 

Recommended experimental matrix 

ACT 

ACT is computationally lighter, so test: 

Experiment 
	

Training target rate 
	

Deployment rate 
	

Execution steps 

ACT-A 
	

60 Hz 
	

60 Hz 
	

6 

ACT-B 
	

30 Hz 
	

30 Hz 
	

6 

ACT-C 
	

20 Hz 
	

20 Hz 
	

6 

The physical execution periods are: 

1     ACT-A: 100 ms 

2     ACT-B: 200 ms 

3     ACT-C: 300 ms 

For a fair execution-duration comparison, instead use: 

Experiment 
	

Rate 
	

Steps 
	

Execution duration 

ACT-A 
	

60 Hz 
	

6 
	

100 ms 

ACT-B 
	

30 Hz 
	

3 
	

100 ms 

ACT-C 
	

20 Hz 
	

2 
	

100 ms 

That isolates rate from execution horizon. 

Diffusion Policy 

Test: 

Experiment 
	

Target rate 
	

DDIM steps 
	

Action steps 
	

Async margin 

DP-A 
	

20 Hz 
	

16 
	

6 
	

150 ms with (R=3) 

DP-B 
	

60 Hz 
	

8 
	

6 
	

83 ms with (R=5) 

DP-C 
	

60 Hz 
	

16 
	

12 
	

133 ms with (R=8) 

DP-A requires training at 20 Hz or strided action targets. 

DP-B prioritizes responsiveness but requires measured 8-step P99 latency below 83 ms. 

DP-C preserves 16-step denoising quality but executes a longer 200 ms action window. 

Recommended configurations 

ACT first choice 

Because ACT inference is usually much faster than DP, retain the native demonstration timing: 

1     dataset: 

2       fps: 60 

3      

4     policy: 

5       chunk_size: 60 

6       execution_horizon: 6 

Deployment: 

1     act_inference_node: 

2       ros__parameters: 

3         inference_rate_hz: 60.0 

4         maximum_inference_age_sec: 0.05 

Filter: 

1     act_command_filter_node: 

2       ros__parameters: 

3         control_rate_hz: 100.0 

4         command_timeout_sec: 0.10 

5         action_lowpass_hz: 20.0 

Use this only after physically disabled profiling confirms stable 60 Hz publication. 

DP first choice with the current checkpoint 

Your existing checkpoint was trained using 60 Hz action spacing, so the temporally correct publication rate is 60 Hz. However, the current 16-step, six-action configuration cannot hide 110 ms sampling latency. 

Therefore, for the current checkpoint, test two transitional modes physically disabled: 

Temporally correct but likely deadline-limited 

1     inference_rate_hz: 60.0 

2     prefetch_remaining: 5 

Expect handoff misses with 110 ms latency. 

Computationally feasible but time-stretched 

1     inference_rate_hz: 20.0 

2     prefetch_remaining: 3 

This may run continuously, but its actions are temporally stretched by threefold. Treat it as a diagnostic, not the final matched deployment. 

DP final choice 

Choose one: 

Responsive 60 Hz DP 

Retrain/configure: 

1     horizon: 64 

2     n_action_steps: 12 

3     num_inference_steps: 16 

Deploy: 

1     inference_rate_hz: 60.0 

2     prefetch_remaining: 8 

3     maximum_sampling_latency_sec: 0.133 

Computationally comfortable 20 Hz DP 

Temporally downsample demonstrations and train: 

1     horizon: 24 

2     n_action_steps: 6 

3     num_inference_steps: 16 

Deploy: 

1     inference_rate_hz: 20.0 

2     prefetch_remaining: 3 

3     maximum_sampling_latency_sec: 0.15 

Bottom line 

Your current interpretations should be revised as follows: 

1     ACT: 

2     chunk_size=60 at 60 Hz → 1.0 s prediction horizon 

3     execution_horizon=6 at 60 Hz → 0.1 s execution horizon 

1     DP: 

2     horizon=64 at 60 Hz → 1.067 s prediction horizon 

3     n_action_steps=6 at 60 Hz → 0.1 s execution horizon 

Setting deployment to 20 Hz does not harmlessly change only the inference frequency. It stretches the temporal meaning of every predicted action unless the dataset targets were constructed at 20 Hz. 

The procedure is: 

    choose the model action rate from task dynamics; 

    construct training targets at that rate; 

    convert desired physical horizons to sample counts; 

    deploy successive actions at the same rate; 

    select n_action_steps and asynchronous prefetch so P99 sampling latency fits inside the available chunk margin; 

    leave the 100 Hz filter as a separate interpolation and safety layer. 

### train_act.yaml
```yaml
dataset:
  repo_id: local/ur5e_batting_ximea
  root: /workspace/datasets/lerobot/ur5e_batting_ximea
  fps: 60
policy:
  type: act
  observation_horizon: 1
  chunk_size: 60 # 1.0 s.
  execution_horizon: 6
training:
  batch_size: 16
  steps: 10000
  log_every_steps: 1000
  checkpoint_every_steps: 5000 # checkpoints are so heavy.
  seed: 0
  device: cuda
  # BF16 useful for deep learning, where avoiding numerical overflow is important.
  precision: bf16 
  wandb: true # Wandb log registration 
output:
  directory: /workspace/outputs/act/batting_v1
  job_name: ur5e_batting_act

```

### deploy_act.yaml
```yaml
act_inference_node:
  ros__parameters:
    checkpoints:
      - "/workspace/outputs/act/batting_v1/seed_2/checkpoints/010000/pretrained_model"

    device: "cuda"
    inference_rate_hz: 20.0
    image_size: [512, 512]
    maximum_inference_age_sec: 0.15
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05

    physically_disabled: true

    use_ee_pose: false
    use_ee_twist: false
    use_ft: false

act_command_filter_node:
  ros__parameters:
    control_rate_hz: 100.0
    command_timeout_sec: 0.50 # tolearant watchdog for maximum discrepancy for each action.
    action_lowpass_hz: 20.0

    maximum_joint_velocity:
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14
      - 3.14

    maximum_joint_acceleration:
      - 4.71
      - 4.71
      - 4.71
      - 4.71
      - 4.71
      - 4.71

    # Keep false until the complete command path has been verified.
    start_armed: false
```

### train_diffusion.yaml
```yaml
dataset:
  repo_id: local/ur5e_batting_ximea_train
  root: /workspace/datasets/lerobot/ur5e_batting_ximea_train

policy:
  # Three U-Net downsampling levels require a multiple of 2^3 = 8.
  # 64 is the closest valid horizon above the previous ACT horizon of 60.
  horizon: 64 # should be multiples of (2^3)
  n_obs_steps: 2
  n_action_steps: 6
  num_inference_steps: 16 # should be varied 4,8,16 (the greater, the slower, but the higher qulality)
  noise_scheduler_type: DDIM
  down_dims: [512, 1024, 2048]

training:
  device: cuda
  batch_size: 16
  steps: 10000
  log_every_steps: 1000
  checkpoint_every_steps: 5000
  wandb: true

output:
  directory: /workspace/outputs/diffusion/baseline
  job_name: ur5e_batting_diffusion

```

### deploy_diffusion_async_baseline.yaml
```yaml
diffusion_inference_node:
  ros__parameters:
    policy_mode: baseline
    checkpoints: [/workspace/outputs/diffusion/baseline/seed_0/checkpoints/last/pretrained_model]
    device: cuda
    inference_rate_hz: 20.0
    prefetch_remaining: 3 # remaining action chunk <= 3, start new DDIM smapling 
    maximum_sampling_latency_sec: 0.15
    image_size: [512, 512]
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    physically_disabled: false # true : do not move robot

```