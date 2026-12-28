# Robot learning in Isaac Lab

**How far can a robot walk when its foot sensors go silent?** We trained two walkers, then replayed each policy with missing observations and delayed commands. A separate Franka Panda experiment asks how much of a learned drawer pull a simple motion rule can reproduce.

[Run locally](#run-locally) · [Experiment design](STUDY.md) · [All seed results](RESULTS.md) · [Static figures](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/tag/v2.0.0)

**Humanoid after 501 updates**

![Intermediate checkpoint, five recorded poses separated by 0.3 seconds](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/biped-501.png)

**Humanoid after 2,495 updates**

![Same reset and image scale after 327,024,640 transitions](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/biped-2495.png)

*The torso advanced 4.70 m in the upper strip and 7.11 m in the lower strip. Both show 7.4–8.6 s from the same reset (seed 43, reset 2027, environment 0). Each view spans 9.6 m, centred separately. Short floor ticks are 10 cm apart.*

| Experiment | What changed | What we observed |
|:---|:---|:---|
| [Humanoid](projects/humanoid) | 501 → 2,495 PPO updates | All three policies walked farther with intact observations. All three lost distance when tested with missing foot inputs. |
| [Ant](projects/ant) | Two control ticks of latency | Mean forward progress fell from 63.21 to 6.02 m. Most episodes still lasted 16 s. |
| [Franka Panda](projects/franka) | Learn the end of a partial pull | Coordinated PPO held the drawer open in **2,304/2,304** episodes. Simple extrapolation also worked. |

We trained each recipe with seeds 42, 43 and 44. Every condition uses 256 environments and three reset seeds per trained model. We average over the 768 episodes for each policy, then give each of the three training runs equal weight.

## Humanoid · More training changed the cost of missing feedback

Each run reached **327,024,640 transitions**. We saved an intermediate policy after 65,667,072 transitions and used the same resets for both evaluations.

![Forward distance for all three seeds at both checkpoints, with and without foot sensors](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/humanoid-budget.png)

**With foot inputs intact**, mean forward travel grew from 69.37 to 83.08 m. **With forces and moments masked**, it fell from 62.28 to 28.93 m. Horizontal offsets keep nearby markers distinct. Each point includes falls. Nominal survival to 16 s fell slightly, from 95.57% to 92.93%. The mask sets the raw readings to zero, so the result describes sensitivity to this particular intervention.

| Normal timing · 0.467 s | 33.33 ms command delay · 0.467 s |
|:---:|:---:|
| ![Humanoid with normal command timing](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/biped-intact.png) | ![The same Humanoid has fallen forward](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/biped-delay.png) |

No delayed Humanoid episode reached 16 s at either budget. The two views show the last recorded instant before the delayed episode ended. The camera follows the torso in each view.

## Ant · Staying upright can hide a loss of progress

![Ant with intact observations, four exposures over 1.1 seconds](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-stride.png)

![Ant with foot force and moment channels set to zero](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-mask.png)

The upper strip uses intact observations. The lower strip uses masked foot inputs. The two trajectories drift in opposite directions in this paired example. Both strips span 4.0 to 5.1 s at the same scale (training seed 42, reset 2027, ID 1).

| Frozen policy | Forward travel (m) | Absolute lateral travel (m) | Survived to 16 s |
|---|---:|---:|---:|
| Nominal | 63.21 | 5.70 | 91.58% |
| Delay | 6.02 | 17.80 | 84.24% |
| Masked foot inputs | 38.86 | 9.26 | 91.84% |

The delayed policies varied widely. Seed 43 still made 19.46 m of forward progress on average. Seed 44 moved 4.65 m backwards. The [Ant study](projects/ant) shows a matched failure and the per-seed estimates.

## Franka · Can the robot finish the pull?

![The Panda reaches, grips the upper drawer and extracts it](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-pull.png)

*The same arm at 2.0, 7.9, 13.0 and 15.9 seconds. The simulation has two similar drawer handles. Only travel of the upper joint counts.*

![Handle-relative close-ups before closure, after closure and during the pull](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-handle.png)

The actor starts from a 13 s demonstration designed with inverse kinematics. Initially it commands zero arm velocity for the final three seconds. PPO learns how to move during that interval and can adjust the earlier commands. During evaluation the actor uses the clock and measured state. The trajectory-search controller from the [original pilot](projects/franka#supplementary-control-experiment) is absent.

| Direct PPO | Partial initialization | Coordinated PPO |
|:---:|:---:|:---:|
| ![Direct policy at 15.9 seconds](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-direct.png) | ![Initial policy after a partial pull](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-initial.png) | ![Trained policy with the top drawer open](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-trained.png) |

A hold requires more than **30 cm** of travel for every sample in the final half second. The chart follows the same environment in three conditions. The 13 s marker indicates where the initialization data ended. The trained actor controlled the entire episode.

![Three time histories of top drawer opening, with the 30 cm threshold](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-opening.png)

**How much work does the prior do?** Removing the learned final commands left 0/2,304 holds. Continuing the last demonstrated velocity without any updates produced 2,304/2,304 holds. Increasing that speed by 25% produced 2,304/2,304. Mean final openings were **40.00 cm** for PPO, **36.79 cm** for plain extrapolation and **39.99 cm** for the faster rule. These results establish reliable simulated opening under the tested resets. They do not establish an advantage over all scripted methods.

[See all nine drawer conditions](projects/franka) · [PPO objective and action coordinates](STUDY.md#optimization-and-controls)

## Training records

| Ant · 32.05 million transitions | Humanoid · 327.02 million transitions |
|:---:|:---:|
| [![Ant training returns](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-training.png)](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-training.png) | [![Humanoid training returns and restart](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/humanoid-training.png)](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/humanoid-training.png) |

Each curve follows one run. The Humanoid dip near 295 million transitions coincides with a restart of seed 42. The simulator and rolling episode history restarted while the network and optimizer state were restored. The other two seeds ran continuously.

![Franka training hold rates and late-batch misses by seed](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/franka-training.png)

The drawer plot shows stochastic training rollouts before each update. The table at the top uses deterministic actions from the final checkpoints. Each learned drawer method received 5,898,240 physical transitions per seed. The methods differ in prior information, number of decisions and rewards.

## Run locally

The experiments use native Isaac Sim, Isaac Lab Direct environments, PhysX and PyTorch. Set the simulator path and install the licensed assets with the [workstation guide](REPRODUCING.md). After setup, run the study in PowerShell. A complete run takes hours on one laptop GPU.

```powershell
& $sim suite.py --runs runs/v2 --dry-run
& $sim suite.py --runs runs/v2
& $env:PYTHONEXE verify_suite.py --runs runs/v2 --snapshot
& $env:PYTHONEXE suite_report.py --runs runs/v2
& $sim play.py --runs runs/v2 --seed 42
```

For a quick installation check, run `& $sim reproduce.py --profile smoke --tasks ant --runs runs/smoke` in a fresh output folder. The viewer runs a fresh single-environment simulation. Checkpoints, raw episode logs and USD files stay local.

## Research context

- [Isaac Gym, Table 17](https://arxiv.org/pdf/2108.10470#page=30) supplies both locomotion recipes and approximate budgets. The port uses RSL-RL and Isaac Lab. Training returns differ in scale from the original stack.
- [Isaac Lab, Figure 13](https://arxiv.org/html/2511.04831v1#S4.SS1.SSS1) identifies the drawer benchmark. The opening tests, truncated demonstration and coordinated [PPO](https://arxiv.org/abs/1707.06347) implementation are extensions of that benchmark.
- [Protocol](PROTOCOL.md) · [Intervention code](interventions.py) · [Rebuild the report](suite_report.py) · [Render recorded poses](render_motion.py) · [Original figures](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/tag/v1.0.0)

All results are simulations. Robot and cabinet visuals use the NVIDIA Isaac asset library. Blender Cycles renders the recorded rigid-body transforms with illustrative materials and lighting. OriginPro plots the recorded quantities. Dependencies retain their respective credits and terms.
