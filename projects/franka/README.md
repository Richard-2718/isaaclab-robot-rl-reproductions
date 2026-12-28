# Franka · What completes a drawer pull?

**Can a learned policy complete a partial demonstration?** We initialized a phase-conditioned actor from 13 seconds of designed arm motion. During the last three seconds the initial actor holds the commanded arm pose. PPO can change the entire motion. A single checkpoint supplies the policy at test time.

[Study design](../../STUDY.md#optimization-and-controls) · [Results for each seed](../../RESULTS.md) · [Actor](../../pull_policy.py) · [PPO and evaluation](../../franka_ppo.py) · [Original pilot](#original-pilot)

![A single Panda arm at four times, from approach to extraction](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-pull.png)

*The upper drawer must move more than 30 cm. We count a hold only when all 30 measurements in the last half second exceed this threshold.*

## Nine matched tests

PPO training seeds 42, 43 and 44 each have 768 test episodes across reset seeds 9031–9033. The three learned variants each received 5,898,240 simulator transitions per seed. The untrained controls repeat the same rule in the three evaluation processes.

| Controller | Crossed / 2,304 | Held / 2,304 | Mean final (cm) |
|---|---:|---:|---:|
| Coordinated PPO | 2,304 | 2,304 | 40.00 |
| Independent PPO | 2,211 | 1,051 | 32.72 |
| Direct PPO | 0 | 0 | 0.00 |
| Partial initialization | 0 | 0 | 20.65 |
| Trained actor, last six commands removed | 0 | 0 | 20.47 |
| Last velocity continued | 2,304 | 2,304 | 36.79 |
| Last velocity × 1.25 | 2,304 | 2,304 | 39.99 |
| Coordinated PPO, fingers forced open | 0 | 0 | 0.00 |
| Coordinated PPO, two-tick delay | 2,304 | 2,304 | 40.00 |

The **independent** actor is a useful warning about peak displacement. For seed 43 it crossed 30 cm in 747 of 768 trials but held that opening throughout the last half second in none. Its action coordinates and exploration scale differ from those of the coordinated policy. The **Direct** agent uses a different reward, control frequency and initial policy. Equal simulator budgets do not isolate the effect of exploration across all three variants.

## What the gripper does

![Three close-ups registered to the upper handle as the gripper closes and pulls](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-handle.png)

![Drawer displacement over 16 seconds for three controllers under the same reset](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-opening.png)

The trace shows one matched example (training seed 42, reset 9031, environment 0). The trained actor first crossed 30 cm in the **14.33 s** sample and reached 40 cm. The initial actor ended near 20.65 cm. The chart uses 30 Hz samples. We score all 60 Hz joint readings, including the terminal step.

| Coordinated PPO at 15.9 s | Velocity extrapolation × 1.25 at 15.9 s |
|:---:|:---:|
| ![Trained actor with the upper drawer open](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-trained.png) | ![Velocity extrapolation with the upper drawer open](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-fast.png) |

The learned final commands matter when the trained prefix is held fixed. A simple alternative also works. We can extend the last velocity of the demonstration, with the same feedback decoder and no PPO updates. A separate development test informed the 1.25 multiplier. All tests use the same cabinet geometry. They establish neither a general advantage over extrapolation nor transfer to a new cabinet.

## Original pilot

The earlier study below used a different training budget and included a separate trajectory search. Its results are excluded from the nine tests above.

| PPO at closest approach | Lower-handle diagnostic | Fitted trajectory, top drawer |
|:---:|:---:|:---:|
| ![PPO reaches the handle](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/franka-ppo.png) | ![Lower drawer pulled open](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/wrong-handle.png) | ![Upper drawer pulled open](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/franka.png) |

The top joint must exceed **0.30 m**. The drawer below it has an almost identical handle. The middle panel comes from an early trajectory aimed 129.25 mm too low. Over its 30 Hz trace the lower handle moved 330.0 mm and the top handle remained still. The independent replay of the lower trajectory reached 329.9 mm. This failed pilot became a negative control for target identity. Only the top handle has explicit cabinet material randomization, so this comparison cannot isolate the effect of height.

## Baseline PPO

The [Direct environment](experiment.toml) uses seven arm position commands and a binary gripper. Each arm target is rescaled to soft joint limits and smoothed with an exponential moving average of weight 0.01. A negative eighth action requests closure. The arm starts away from the handle with randomized joint offsets. The policy observes joint states, drawer state, the relative handle position and previous commands.

On 256 complete evaluation episodes, mean return rose from **45.50 to 64.21** after 400 updates. Both networks opened the correct drawer in **0 of 256** trials. The trained network's mean peak travel was only 0.023 mm, a displacement too small to interpret as deliberate opening. In the representative trial (environment 52), the nearest tool position sampled at 30 Hz was 19.6 mm from the target. The two fingertip frames bracketed its height in 116 of 480 recorded poses while the tool was within 30 mm. A geometric grasp proxy can fire without a sustained pull.

<img width="520" src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/franka-training.png" alt="PPO training return against cumulative transitions">

### Paired tests on the frozen PPO policy

| Outcome | Nominal | Two-step delay | Forced open |
|---|---:|---:|---:|
| Top drawer opened / 768 | 0 | 0 | 0 |
| Mean peak travel (mm) | 0.045 | 0.048 | 0.065 |
| Mean of episode minimum distances (cm) | 2.57 | 2.66 | 2.51 |
| Mean sum of finger joint positions (mm) | 45.95 | 45.78 | 67.98 |
| Mean return | 64.14 | 63.65 | 59.89 |

The nominal controller requested closure on 99.93% of control steps. The corresponding mean joint opening was still 45.95 mm. A close command is not a measurement of grip force. Repeating the first nominal batch changed the peak by 0.0010 mm on average in absolute value, with no changes to success.

The same zero success rate can hide differences in reaching or release behavior. With no observed successes the intervention contrast is at the floor. The empirical bootstrap cannot bound the probability of a rare success. Holding the fingers open at this operating point does not show that closure is dispensable.

## A frame check

We traced the Direct reward terms back to the recorded handle frame. Let $h_x,h_y$ denote the first two axes of that frame after the configured offset. The orientation reward adds signed squared cosines of $e_z$ with $-h_x$ and $e_x$ with $-h_y$, where $e$ denotes hand axes. The maximum requires both cosines to equal one.

- The default cabinet rotation and handle offset give $h_x=+Y$ and $h_y=+Z$ in world coordinates.
- At that maximum, the approach axis $e_z=-Y$ and the finger separation axis $e_y=e_z\times e_x=+X$. Both are horizontal.
- Another reward term requires the left fingertip above the handle and the right fingertip below. At exact alignment the ideal symmetric pair has zero vertical separation. A frontal grasp can instead use $e_z=+X$ and $e_y=+Z$.

[Frame calculations](../../drawer_geometry.py) use XYZW quaternions and the recorded USD links. This establishes tension between two reward terms for this pose. Other factors include exploration, velocity costs and contact timing. The analysis does not establish which factor caused the PPO result.

## Supplementary control experiment

Can the same mechanism perform the task given an explicit reaching and pulling sequence? We kept the simulator, contact model, control rate, action decoder and success criterion fixed. This intervention **changes the policy class and optimization objective**. It tests physical feasibility independently of the PPO result.

<img width="535" src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/franka-grasp.png" alt="Detail of the gripper in the fitted trajectory">

We used a phase-dependent joint feedback policy. An approximate planar inverse-kinematics trajectory rotates the wrist, approaches the upper handle, closes and retracts. The prior interpolates joint positions through nine knots. To compensate for the filter, a control step requests $q_t^* + 100(q_{t+1}^* - q_t^*) + 2(q_t^* - q_t)$ before normalization and clipping. The fingers close at step 450 by default. The policy knows the task geometry and time within the episode.

A [cross-entropy search](https://thomasmoerland.nl/wp-content/uploads/2021/04/continuous_mdp.pdf#page=54) fits nine joint offsets and one closing-time offset. Each of eight generations evaluates 256 parameter vectors, including the current center. Fitness equals peak top travel plus 0.25 times final travel minus 0.5 times minimum tool-to-handle distance, all in metres. The best 25 vectors determine the next diagonal Gaussian. We blend 80% of the elite mean and 75% of the elite standard deviation into their respective running parameters, with a floor of 8% of the initial standard deviation. The final center is fixed before testing. The 2,048 search episodes use startup seed 42, parameter seed 183 and joint-reset seeds 880–887.

### Does fitting improve on the prior?

We compare the prior, fitted controller and fitted controller with forced-open fingers in a fresh process with startup seed 9060. Every group uses the same three new reset seeds (9031–9033) and 256 paired IDs. The three example clips share the ID nearest median fitted return on seed 9031. The persistence column requires the last 0.5 s entirely above the threshold.

<img width="720" src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/drawer-paths.png" alt="Matched top handle travel over time for the prior, fitted and forced-open controllers">

The trace follows the handle rigid body at 30 Hz. The table uses all 60 Hz joint measurements, including the terminal control step.

| Controller | Opened / 768 | Persistent / 768 | Mean peak (cm) | Mean final (cm) |
|---|---:|---:|---:|---:|
| Unfitted trajectory | 768 | 768 | 32.62 | 32.12 |
| Fitted trajectory | 768 | 768 | 40.00 | 40.00 |
| Fitted, gripper held open | 0 | 0 | 0.00 | 0.00 |

**The prior already solved all 768 trials.** Fitting increased peak travel by 7.38 cm on average. The empirical 95% interval also rounds to 7.38 cm at both ends. The fixed cabinet geometry and the upper travel limit leave little variation. This narrow interval describes the sampled simulation resets and gives no estimate of positioning accuracy on hardware. The observed change in success rate was zero.

Holding the gripper open removed every success. That result shows sensitivity to the actuator command. The close-up at 10.5 s shows one fingertip below the handle. The joint and pose records cannot distinguish a stable pinch from pulling by hooking one finger around the handle. We made no contact-force measurement. All three controllers were tested on one cabinet geometry at one location.

## Reproduce

Configure the [local runtime](../../REPRODUCING.md) first. Skip the first command if the main suite has already created `runs/study/franka`.

```powershell
& $sim reproduce.py --profile local --tasks franka --runs runs/study
$dir = 'runs/study/franka'
& $sim drawer_search.py --out "$dir/search"
& $sim drawer_search.py --test "$dir/search/policy.json" --out "$dir/control"
& $sim drawer_search.py --wrong-handle --out "$dir/negative"
& $env:PYTHONEXE verify_drawer.py --runs runs/study --wrong-handle "$dir/negative/wrong_handle.json"
& $env:PYTHONEXE drawer_geometry.py "$dir/eval/replay.json" "$dir/control/fitted_case.json" "$dir/negative/wrong_handle.json"
& $sim play.py search --runs runs/study
```

The extra verifier independently recomputes elite updates and counts, checks the fitted policy digest and matches the recorded illustrations to the test rows. The negative control must open the lower drawer past 0.30 m and miss the target.
