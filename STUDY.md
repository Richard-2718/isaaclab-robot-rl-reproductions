# Multi-seed protocol

[Reproduction commands](REPRODUCING.md) · [Simulation and paper settings](PROTOCOL.md) · [Evaluation code](suite_report.py)

We asked two questions. Does training longer make a walker less sensitive to missing feedback? Can a policy complete an unfinished pull and keep a drawer open? The first experiment changes the amount of training within a run. The second changes how the robot learns and includes controls that require no training.

## Experimental units

Training seeds 42, 43 and 44 identify separate optimization runs. Each frozen policy acts deterministically in 256 environments for each of three reset seeds. We score the first episode per environment, including failures. The nominal estimates therefore have 768 episodes per policy and three trained policies. We average within each training seed first, then report the mean, sample standard deviation and range of the three estimates. These are descriptive statistics. Three training runs give limited information about the tails of the distribution.

The same environment IDs recur across conditions and resets. Cabinet materials are drawn at startup and can persist across resets. The test scene uses a common startup seed (9060) for all drawer conditions. Repetition across training seeds for an untrained control measures simulation variability under a fixed rule. It does not create new trained policies.

[Intervention code](interventions.py) checks the first observation and robot state, including the cabinet state for Franka. We require a maximum absolute reset difference of at most 0.00001 within a test block. Reset hashes permit a separate check across Humanoid budgets. PhysX trajectories can diverge after matching resets. The [report](suite_report.py) records the nominal repeat discrepancy and distinguishes identical reset hashes from matching episode identifiers.

## Ant and Humanoid

The main locomotion settings follow [Makoviychuk et al., Table 17](https://arxiv.org/pdf/2108.10470#page=30) in the Direct environments. The [porting notes](PROTOCOL.md) explain differences in simulator, runner and reward scale. The experimental target is the published interaction count. We round it up to a whole number of updates.

| Checkpoint | Environments | Steps per rollout | Updates | Transitions per training seed |
|---|---:|---:|---:|---:|
| Ant | 4,096 | 16 | 489 | 32,047,104 |
| Humanoid, intermediate | 4,096 | 32 | 501 | 65,667,072 |
| Humanoid, final | 4,096 | 32 | 2,495 | 327,024,640 |

The intermediate checkpoint comes from the same run as the final one. RSL-RL saves index 500 after completing update 501. The earlier pilot stopped after 500 updates and is excluded from these comparisons. The final checkpoint is always the last one scheduled.

**Recorded interruption.** Humanoid seed 42 stopped at index 2250 after 295,043,072 transitions. The next session restored policy and value networks, normalizer state, Adam state and adaptive learning rate, then ran indices 2251 through 2494. It restarted PhysX, random streams and the reward logger. This run matches the interaction budget but has a discontinuity. The initial segment's active time is the sum of the logged collection and learning times. The second segment uses elapsed training time. Concurrent work and differing timing boundaries limit throughput comparisons.

Each test block uses a reset seed from 2027, 2028 and 2029. We rotate nominal, delayed and masked conditions and repeat the first nominal block once. The primary endpoint is signed forward displacement in metres at the first terminal state. A robot survives if it reaches the 16 s time limit without falling. The delay queue repeats the first command until it can deliver commands two ticks late. The mask sets the raw foot force and moment inputs to zero before any observation normalization. The first wrench observation is cleared in all paired trials. A zero reading can be unusual after normalization, so sensitivity here concerns this particular intervention.

## Franka Panda

The benchmark is the state-based cabinet task in [Isaac Lab, Figure 13](https://arxiv.org/html/2511.04831v1#S4.SS1.SSS1). The paper reports throughput. Our opening and persistence experiments are extensions. The top drawer must travel strictly beyond 0.30 m. A crossing counts once per episode. **Persistence** requires every one of the last 30 post-step samples to exceed that threshold. The last sample is read before automatic reset. A second joint below the target is excluded.

### Policy and initialization

The [actor](pull_policy.py) samples a joint velocity and finger command at each of 13 decision boundaries in a 960-tick episode. Its inputs are phase, seven joint offsets, drawer position and the three handle-to-tool displacement coordinates. At 60 Hz a feedback loop integrates velocities into joint targets and compensates for the environment's exponential moving average (coefficient 0.01). Arm outputs are scaled by the native soft joint limits. Gripper commands use the native sign convention.

A synthetic demonstration supplies a reach, grip and partial pull. We project the first 780 transitions of the [designed inverse-kinematics path](drawer_search.py) onto piecewise constant velocities. The last segment of this prefix interpolates toward the tick-814 knot of that known path. The procedure uses no fitted cross-entropy offsets. The last 180 ticks start with zero arm velocity and the last finger command. The policy can adjust all phases, including the demonstrated prefix. Execution needs only the checkpoint, current observations, the phase clock and the feedback decoder.

Both learned variants sample the same number of latent coordinates. Independent exploration uses a standard deviation of 0.18 rad/s on arm joints 2, 4 and 6 during the final six half-second intervals. The coordinated variant uses the last demonstrated velocity as a direction. Joint 6 sets a signed speed along it. Joints 2 and 4 receive corrections with standard deviation 0.006 rad/s. All other arm coordinates and the prefix use 0.00035 rad/s. Finger standard deviation is 0.12. Velocity commands are capped at 0.32 rad/s before integration. This comparison changes both the direction mapping and the transverse exploration scale.

### Optimization and controls

The [training loop](franka_ppo.py) applies the [PPO clipped surrogate](https://arxiv.org/abs/1707.06347) to each sampled decision once per pass, using the unsaturated latent Gaussian density. The low-level controller can execute many ticks for one decision. For drawer position $x$ in metres the undiscounted return from the start is

$$G = x_{960} - x_0 + 0.5 x_{930}.$$

This objective rewards a late opening at two instants. The independent persistence test covers all of the last 30 samples. We standardize Monte Carlo returns within each phase and use a constant phase baseline. The Gaussian has fixed scale. Adam uses learning rate 0.018, gradient norm cap 1, ratio clip 0.2, four equal mini-batches and up to five epochs. A mean Gaussian KL of at least 0.024 stops further epochs after a complete pass.

| Training recipe | Updates | Simulation steps per update | Total simulator transitions | Policy decisions |
|---|---:|---:|---:|---:|
| Coordinated or independent PPO | 24 | 256 × 960 | 5,898,240 | 79,872 |
| Direct RSL-RL PPO | 15 | 4,096 × 96 | 5,898,240 | 5,898,240 |

Equal simulator transitions leave different numbers of decisions, objectives, amounts of prior knowledge, compute costs and policy classes. We cannot assign their entire difference to one mechanism. The 400-update Direct pilot is historical context only.

| Evaluation key | Question |
|---|---|
| trained | Does the frozen coordinated actor complete the task? |
| independent | How does the alternative exploration and action mapping perform? |
| initial | How far does the unmodified prefix get when followed by zero speed? |
| cut | What happens if the trained prefix runs but the learned final six commands are removed? |
| continue | Does simply continuing the last demonstrated joint velocity work? |
| fast | Does multiplying that velocity by 1.25 work equally well? |
| direct | How does the native PPO recipe perform on the same interaction budget? |
| open | Does the arm still open the drawer when the finger targets are forced open? |
| delay | Does the learned policy tolerate a two-tick command delay? |

The independent actor and a development sweep of motion directions and speeds informed the coordinated design. The sweep included 16 groups of 16 simulated trials and motivated the 1.25 multiplier. These tests and the resulting policy checks used startup seed 8051 and reset seed 8052. They are excluded from the formal evaluations and per-model training budgets. Formal resets are 9031, 9032 and 9033. A tuned extrapolation that performs as well as PPO is evidence that a simple movement prior suffices in this scene.

## Reading the figures

The motion sequences use recorded body poses at 30 Hz. Colours, lighting, camera position and fine scale markings are rendering choices. No joint locations are interpolated. Each walker strip uses one camera and one translation for the whole sequence. The short ticks are 10 cm apart along world X. The Franka overview fixes the camera. The close-up follows the top handle. Rendered frames illustrate individual episodes. Tables use unrounded simulator measurements across all tested IDs.

The walker learning curves apply a trailing 15-update mean to each seed's RSL-RL rolling return, with the available prefix at the start of a session. The seed 42 average restarts at the interruption. The Franka training chart shows stochastic batches before their respective updates. The final report uses the saved actors after their last update. These simulations do not establish performance on hardware or transfer to cabinets with other geometry.
