# Experimental protocol

This page describes the original single-seed pilot and the common simulator settings. The [multi-seed study](STUDY.md) extends the walker budgets and introduces a second PPO implementation for Franka. Its training seeds, controls and inference rules take precedence for the current results.

## Scope and source map

A task reproduction can match an environment family, inputs and update schedule while producing a different learning curve. This project checks those matches separately. The two locomotion projects port a published recipe. The manipulation project reproduces a named simulation task with its current training configuration. All three add evaluations of the frozen control policy.

| Source | What it establishes | Implementation here |
|---|---|---|
| [Makoviychuk et al., Isaac Gym, v2, Section 6.1 and Table 17, p. 30](https://arxiv.org/pdf/2108.10470#page=30) | Ant and Humanoid benchmarks, network widths, rollout and update settings, approximate interaction budgets | Two task specifications, Isaac Lab Direct environments and RSL-RL PPO |
| [NVIDIA et al., Isaac Lab, v1, Section 3.7.3 and Fig. 13](https://arxiv.org/html/2511.04831v1#S4.SS1.SSS1) | State-based tasks including the Franka cabinet throughput experiment | `Isaac-Open-Drawer-Franka-Direct` with the Isaac Lab 3.0.0 PPO configuration |
| [Schulman et al., PPO, Section 3](https://arxiv.org/abs/1707.06347) and [Schwarke et al., RSL-RL](https://arxiv.org/abs/2509.10771) | Clipped policy updates and the robotics training library | Feedforward actor and critic, deterministic evaluation of the actor mean |
| [Tan et al., RSS 2018, p. 5](https://roboticsproceedings.org/rss14/p10.pdf#page=5) | Motivation for testing control latency as a source of deployment error | A fixed delay on the command path, introduced for this study |

The Isaac Gym Franka stacking task and the Isaac Lab drawer task involve different contacts and goals. The drawer experiment takes no hyperparameters or success target from the stacking column. Figure 13 compares simulation throughput. The success rates here come from local rollouts.

## Training

Each PPO update collects `N × H` transitions. At 4,096 environments the two walker mini-batches have the same size even though their rollout lengths differ. The reference profile rounds transition budgets **up** to complete updates. The local profile fixes the shorter Humanoid run in advance of evaluation.

| Quantity | Ant | Humanoid | Franka |
|---|---:|---:|---:|
| Observations / actions | 60 / 8 | 87 / 21 | 31 / 8 |
| Physics / control (Hz) | 120 / 60 | 120 / 60 | 60 / 60 |
| Hidden layers, ELU | 256, 128, 64 | 400, 200, 100 | 256, 128, 64 |
| Observation normalization | Off | On | Off |
| Horizon | 16 | 32 | 96 |
| Mini-batches / epoch | 2 | 4 | 4 |
| Samples / mini-batch | 32,768 | 32,768 | 98,304 |
| Epochs / update | 4 | 5 | 5 |
| Adaptive KL target | 0.008 | 0.008 | 0.020 |
| Value loss coefficient | 1 | 2 | 1 |
| Entropy coefficient | 0 | 0 | 0.001 |
| Local updates | 489 | 500 | 400 |
| Reference updates | 489 | 2,495 | 400 |
| Local transitions | 32,047,104 | 65,536,000 | 157,286,400 |

The initial learning rate is 0.0005. The discount is 0.99, GAE parameter 0.95, policy clip 0.2, and gradient norm cap 1. Each actor starts with a Gaussian action standard deviation of 1. The actor and critic use the policy observation group. The final checkpoint is fixed by the budget, with no evaluation-based selection. The three [specifications](projects) contain overrides. Other defaults come from the installed Isaac Lab 3.0.0 `AntDirectPPORunnerCfg`, `HumanoidDirectPPORunnerCfg` and `FrankaCabinetPPORunnerCfg`.

Isaac Gym used a different software stack, including rl_games. Isaac Lab's locomotion implementation scales running rewards by the control interval and applies a terminal cost on a fall. This changes the return scale. The original hardware, historical reward curves, cross-seed training variance and real-robot performance are outside this comparison. Timing in `training.json` covers learning, rollout collection and checkpoint logging after environment creation. Other jobs shared the machine. Use timings only to plan local runs.

## Two evaluations with different purposes

The pilot uses training and environment startup seed 42. Each walker targets a point 1,000 m along world X relative to its environment origin. Initial joint offsets are sampled within ±0.2 rad and ±0.1 rad/s, with position clamping. The cabinet task samples friction at startup with 16 material buckets per sampler. It resets the robot's joint positions with offsets up to ±0.1 in the joint's native units, with zero velocity offset. Those startup materials can persist across resets. We use the same clustering convention for the two walkers even though their tasks do not specify that cabinet material randomization.

**Learning check.** In a new process, a freshly initialized policy and the final policy each act deterministically for the first episode of 256 environments. Both resets use seed 2027. The initial policy is a reference network initialized in the evaluation process. We did not save the exact training initialization. This check uses the native reset path. We compare group means and make no paired inference from it.

**Paired interventions.** A separate process holds the trained checkpoint fixed. For each reset seed (2027, 2028, 2029) we run all three conditions, rotating their order. With 256 environment IDs, each condition yields 768 first episodes. A further nominal run at the end of the first block measures run-to-run drift and contributes no additional samples to the estimates. The first reset seed overlaps with the learning check. These two evaluations must stay separate.

1. **Nominal.** At the very first step of every walker trial, zero only the foot wrench inputs to prevent carryover from the preceding rollout. The Franka trial refreshes the handle offset after the global reset. Apply these same initializations to both interventions.
2. **Two-step command delay.** The policy still observes the current state. Apply `a[max(0, t − 2)]` before environment action processing. The first command fills the queue, so the controller receives it three times. At 60 Hz this imposes 33.33 ms on subsequent commands. This deterministic stress test has no clock jitter or feedback delay.
3. **Task-specific intervention.** For Ant and Humanoid, zero the incoming joint force and moment channels at the foot links at every step. These are internal joint wrenches. The environment scales them by 0.1 for Ant and 0.01 for Humanoid before masking. Python slices are `28:52` and `54:66`, respectively. This precedes the learned Humanoid normalizer. For Franka, set the decoded target of each finger to 0.04 m on every step. Keep the network's original commands in the action history and action cost. Contacts and physics remain active.

A paired block requires matching initial policy input, joint positions and velocities, root pose and root velocity for every articulation. The maximum absolute elementwise discrepancy must be at most 0.00001 in the corresponding native units. Hashing the full initial states also captures differences below tolerance. Matching visible state cannot guarantee identical solver caches. The repeat control checks the practical effect of that limitation.

## Endpoints and uncertainty

The horizon is 960 controls or 16 seconds. After each reward calculation, the audit reads physical state before Isaac Lab resets terminated environments. The learning check likewise intercepts the first reset. Later auto-reset episodes do not contribute.

- **Walkers.** The primary measure is terminal minus initial torso position along world X in metres. Include falls. A fall occurs when torso height drops below 0.31 m for Ant or 0.80 m for Humanoid. Survival requires reaching timeout without a fall, including on the last step. This height check does not measure torso orientation. Report mean absolute terminal displacement along Y to reveal lateral drift. A robot can stay upright and go nowhere.
- **Drawer.** Primary success requires the top drawer joint to exceed 0.30 m at least once. Report peak and final openings separately. Persistence requires the final 30 consecutive samples to exceed the same threshold. The closest approach uses the configured end-effector and handle frame origins. Neither proximity nor commanded closure establishes grasp force.

For each matched seed and environment ID, subtract the nominal outcome from the intervention outcome. Report metres for walkers and percentage points for drawer success. Average the three paired differences within each ID, then resample 256 IDs with replacement 10,000 times (NumPy RNG seed 617). Use the 2.5th and 97.5th percentiles with linear interpolation. This keeps resets sharing startup materials together. Equal block sizes give every episode equal weight. The intervals assume independent ID clusters, condition on the selected reset seeds and policy, and are pointwise across interventions. A zero-width empirical interval for all-zero observations supplies no population upper bound.

[Mobility diagnostics](mobility.py) partition the total change by the two observed survival outcomes. Each contribution is the sum of paired changes in the stratum divided by **all** pairs. This identity describes where distance was lost. Conditioning on survival after intervention cannot establish a causal mechanism.

## Trace and image provenance

`trajectory.py` stores the first 256 candidates at most, using local world positions and XYZW quaternions immediately before every second command. Poses after the first reset are excluded. The representative trial is nearest the median return of that pool. The matched illustration uses the first nominal success lost under delay, otherwise the first nominal success, otherwise ID zero. This selection deliberately exposes a failure, so frequency claims always use all episodes.

Figures use these 30 Hz link samples or logged training statistics. The last pictured pose may precede the terminal state by up to two control intervals. Static illustrations use the local USD visuals with adjusted camera, materials and lighting. The native viewer runs a new live simulation with one environment. Changing batch size can change the initial random state. The saved evaluation records determine every reported metric.

Training curves show RSL-RL's `Train/mean_reward` over up to the most recent 100 finished episodes. Randomized starting episode counters make some initial episodes partial. Compare policies with the complete-episode tables. The figure files, program versions, consistency checks and raw local logs serve distinct purposes. The repository carries code and documentation. The local run directories hold weights and individual episodes.
