# Ant · Sideways drift without a fall

**A two-step command delay cut mean forward travel from 63.21 to 6.02 m.** The robot still reached the time limit in 84.24% of delayed episodes. Survival alone misses most of the change.

![Ant under nominal control, four poses on a single world axis](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-stride.png)

![Ant with foot inputs masked, with the same times and camera scale](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-mask.png)

The upper strip shows intact observations. The lower strip masks foot forces and moments. The same robot starts from the same reset in both trials (training seed 42, reset 2027, ID 1). Frames 120, 131, 142 and 153 span 4.0 to 5.1 s. The ruler marks world X every 10 cm. The sign of lateral motion changes in this example.

## Three training seeds

| Training seed | Nominal (m) | Delayed (m) | Foot inputs masked (m) |
|---:|---:|---:|---:|
| 42 | 68.94 | 3.26 | 59.57 |
| 43 | 57.60 | 19.46 | 6.19 |
| 44 | 63.09 | −4.65 | 50.81 |
| Mean ± sample SD | 63.21 ± 5.67 | 6.02 ± 12.29 | 38.86 ± 28.63 |

Each cell above the last row averages 768 complete first episodes. Seed 43 lost 51.41 m with masked inputs even though 714 of 768 episodes reached the time limit. With seed 44, delayed control produced negative mean progress. Each model had the same 32,047,104-transition budget.

| Intact at 2.033 s | Delayed at 2.033 s |
|:---:|:---:|
| ![Ant in a running pose](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-intact.png) | ![Ant falling onto its back](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-delay.png) |

These views centre each robot separately. We chose the first nominal survivor lost under delay, so the table provides the relevant frequencies.

[Training curves](https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v2.0.0/ant-training.png) · [Study design](../../STUDY.md) · [Run all three seeds](../../REPRODUCING.md#reproduce-the-multi-seed-study)

## Original single-seed pilot

The following figures and intervals refer to the earlier seed 42 experiment. Its results are shown separately from the new three-run comparison.

<table><tr><td width="44%"><img src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/ant.png" alt="Eight-joint Ant reconstructed from the median-return rollout"></td><td><img src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/ant-paths.png" alt="Matched horizontal trajectories for Ant, with an enlarged view of the start"></td></tr></table>

The left panel uses the evaluation episode closest to the median return, environment 24. The right panel shows a different example selected for failure under delay, seed 2027 and environment 1. Both axes in each trajectory view have the same scale. The inset makes the short delayed trajectory visible.

## Question

How much of the loss in forward distance coincides with a fall? An eight-action quadruped can survive by staying nearly still. A delayed controller might also travel far in the wrong direction. We measured signed forward displacement, absolute lateral drift and survival on the **same** resets to distinguish these outcomes.

## Learning check

At 4,096 environments, the [Ant recipe](experiment.toml) collects 65,536 transitions per update. The final checkpoint follows 489 PPO updates. On 256 complete episodes with reset seed 2027, the initialized network survived 235 episodes but advanced only 0.075 m on average. The trained network survived 237 and advanced **69.71 m**. The two extra survivals alone convey little about the learned behavior.

<img width="520" src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/ant-training.png" alt="Ant training return against cumulative transitions">

The curve tracks recent training returns. The table below uses deterministic control with a fixed policy.

## Paired interventions

| Outcome | Nominal | Delay of 33.33 ms | Foot input masked |
|---|---:|---:|---:|
| Mean forward distance (m) | 68.94 | 3.26 | 59.57 |
| Mean absolute lateral displacement (m) | 9.59 | 29.06 | 20.92 |
| Falls / 768 | 64 | 96 | 60 |
| Mean duration (s) | 14.77 | 14.38 | 14.85 |
| Paired change in distance (m) | — | −65.68 | −9.37 |
| Pointwise 95% interval (m) | — | [−67.15, −64.13] | [−9.90, −8.80] |

Under delay, 40 nominal survivors fell and eight nominal falls became survivals. In the **664 pairs that reached 16 s in both conditions**, mean forward travel fell from 75.31 to 3.59 m while absolute lateral displacement rose from 10.46 to 32.68 m. Those pairs contributed −62.01 m to the overall −65.68 m change. Early termination alone cannot account for the loss.

Masking foot inputs produced a different failure pattern. Forward travel decreased in 725 of 768 pairs despite four fewer falls overall. Input masking changes the sensor distribution seen by the policy. These observations do not isolate a particular gait controller or measure its response to retraining without the sensors.

## Reproduce

From the repository root in the [configured environment](../../README.md#run-locally), use a new output directory.

```powershell
& $sim reproduce.py --tasks ant --profile local --runs runs/ant-study
& $sim play.py ant --runs runs/ant-study
& $env:PYTHONEXE mobility.py --tasks ant --runs runs/ant-study
```

The [protocol](../../PROTOCOL.md) gives the source table, control timing, matched reset checks and interval calculation. Each estimate is conditional on one training seed.
