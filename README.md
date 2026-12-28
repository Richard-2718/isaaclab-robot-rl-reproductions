# Robot learning in Isaac Lab

Three local reinforcement learning experiments test a simple question. **When a policy earns more reward, what can the robot actually do?** Ant and Humanoid move toward a distant target. A Franka Panda must pull the top drawer beyond 30 cm.

| [Ant · quadruped](projects/ant) | [Humanoid · biped](projects/humanoid) | [Franka · manipulation](projects/franka) |
|:---:|:---:|:---:|
| ![Ant in motion](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/ant.png) | ![Humanoid walking](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/humanoid.png) | ![Panda pulling the top drawer with the supplementary controller](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/franka.png) |
| Can the robot avoid falling yet drift sideways? | How much distance is lost when the biped falls? | Did the arm open the intended drawer? |

These stills reconstruct rigid-body poses from local PhysX simulations. The two walkers use their final PPO policies. The drawer image shows the supplementary trajectory controller. Each project page includes failure cases.

## Results at a glance

| Local run | PPO transitions | Nominal | Delayed commands | Task-specific intervention |
|---|---:|---:|---:|---:|
| Ant, forward distance | 32,047,104 | 68.94 m | 3.26 m | 59.57 m |
| Humanoid, forward distance | 65,536,000 | 71.16 m | 0.25 m | 60.06 m |
| Franka, opening success | 157,286,400 | 0/768 | 0/768 | 0/768 |

Each cell summarizes 768 first episodes from 256 environment IDs and three matched reset seeds. Commands arrive 33.33 ms late in the delay test. The final column masks foot force and moment inputs for the walkers or holds the Panda's finger targets open. All estimates are conditional on one trained policy per task.

**Ant.** In 664 pairs that reached the 16 s limit in both conditions, mean forward distance fell from 75.31 to 3.59 m under delay. Measuring survival alone would hide that loss.

**Humanoid.** All 768 delayed trials ended in a fall after a mean of 0.49 s. The nominal policy fell in 20 trials.

**Franka.** Mean evaluation return rose from 45.50 to 64.21, yet PPO never opened the top drawer. In a separate test an explicit trajectory already solved 768/768 trials. Fitting it by policy search increased mean peak travel from 32.62 to 40.00 cm. Holding the gripper open eliminated all successes.

## Run locally

The [setup guide](REPRODUCING.md) configures PowerShell to launch an existing installation of Isaac Lab through Isaac Sim's `python.bat`. Start with the short smoke test. Use a fresh output directory for every new run.

```powershell
& $sim reproduce.py --profile smoke --tasks ant --runs runs/smoke
& $sim reproduce.py --profile local --runs runs/study
& $sim play.py --runs runs/study
```

The [Franka supplement](projects/franka#reproduce) adds trajectory search and controls. `play.py` discovers completed local policies and runs them directly in Isaac Sim's native viewer.

## What is reproduced

- [Isaac Gym, Table 17](https://arxiv.org/pdf/2108.10470#page=30) supplies the locomotion network widths, rollout lengths, mini-batch sizes, KL targets, epochs and reference budgets. Ant reaches the 32 million transition target. Humanoid uses 20.0% of the 327 million target locally. The `reference` profile runs all 2,495 updates.
- [Isaac Lab, Figure 13](https://arxiv.org/html/2511.04831v1#S4.SS1.SSS1) identifies the state-based drawer task. This port uses its Isaac Lab 3.0.0 Direct environment and PPO configuration. The paper reports throughput for this benchmark. We measure manipulation success separately.
- The [protocol](PROTOCOL.md) specifies what changed in the port to RSL-RL, how we sample first episodes before automatic reset and how we compute paired intervals. All results are simulated. Cross-training-seed uncertainty and hardware transfer remain open.

## Inspect the evidence

| Question | Entry point |
|---|---|
| Which settings came from each benchmark? | [Ant](projects/ant/experiment.toml), [Humanoid](projects/humanoid/experiment.toml), [Franka](projects/franka/experiment.toml) |
| How are failures counted? | [Episode evaluation](evaluation.py), [matched trials](interventions.py), [distance decomposition](mobility.py) |
| Can I rebuild the tables? | [Statistical report](statistics_report.py), [figure tables](figure_tables.py), [record verification](verify.py) |
| Why might the gripper approach without grasping? | [Frame analysis](drawer_geometry.py), [policy search](drawer_search.py), [independent checks](verify_drawer.py) |

The [figure collection](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/tag/v1.0.0) contains static illustrations and OriginPro plots. Model weights, individual episode logs and USD assets stay on the workstation. Robot and cabinet visuals come from the NVIDIA Isaac asset library. Isaac Lab, Isaac Sim, RSL-RL, Blender and other dependencies retain their respective credits and terms.
