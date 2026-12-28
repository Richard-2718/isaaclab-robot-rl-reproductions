# Humanoid · A balance failure in half a second

<table><tr><td width="42%"><img src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/humanoid.png" alt="Humanoid at a wide stride with both arms raised"></td><td><img src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/humanoid-paths.png" alt="Matched top-down torso paths, including the short delayed episode"></td></tr></table>

The stride at 7.4 s comes from the evaluation episode closest to the median return (ID 217). The path plot uses a matched example (seed 2027, ID 0). The delayed robot in that example fell after 34 control steps. The raised arms illustrate why a forward-distance objective tells us little about the naturalness of the gait.

## Question

Ant often reaches timeout under a command delay while losing forward progress. Does a biped with a smaller support region show the same pattern? This project measures signed displacement, time until termination and survival for a 21-action, 87-observation controller. The two robots differ in their dynamics, rewards and learned policies. A cross-task difference cannot be attributed to morphology alone.

## Training and learning check

The [configuration](experiment.toml) follows the Humanoid column of the Isaac Gym recipe for rollout length, mini-batches, epochs, network widths and KL target. Local training used 500 updates and **65,536,000 transitions**. This is 20.0% of the paper's 327 million transition budget. The reference profile rounds that target up to 2,495 updates. We did not run that longer profile.

| First episodes, seed 2027 | Initial | Final PPO |
|---|---:|---:|
| Mean forward distance (m) | 0.12 | 70.51 |
| Survived 16 s / 256 | 0 | 247 |
| Mean return | 0.58 | 102.55 |

<img width="520" src="https://github.com/Richard-2718/isaaclab-robot-rl-reproductions/releases/download/v1.0.0/humanoid-training.png" alt="Humanoid rolling training return against cumulative transitions">

Training used one fresh run from initialization. An earlier interrupted run ended after 149 updates. Its checkpoints and training trace are excluded.

## Paired control tests

| Outcome | Nominal | Delay of 33.33 ms | Foot input masked |
|---|---:|---:|---:|
| Mean forward distance (m) | 71.16 | 0.25 | 60.06 |
| Mean absolute lateral displacement (m) | 9.32 | 0.17 | 1.78 |
| Falls / 768 | 20 | 768 | 94 |
| Mean duration (s) | 15.63 | 0.49 | 14.55 |
| Paired change in distance (m) | — | −70.91 | −11.10 |
| Pointwise 95% interval (m) | — | [−71.64, −70.10] | [−12.60, −9.71] |

**Delay.** Every delayed episode ended in a fall. The 748 nominal survivors that fell under delay contributed −70.83 m of the −70.91 m mean loss. No matched pair survived both conditions, so the full-horizon comparison possible for [Ant](../ant) is undefined here. A lateral displacement of 0.17 m reflects the short exposure time.

**Foot inputs.** In the 668 pairs that survived both trials, mean absolute lateral drift decreased from 9.66 to 1.89 m while mean forward progress decreased from 73.05 to 66.62 m. Across all pairs the intervention added 74 falls. Interpreting the smaller lateral deviation as better control would miss this trade-off.

**Repeatability.** We reran the first nominal block after the two interventions. Mean absolute within-pair discrepancy was 2.41 m. Seven of 256 pairs changed survival status. The two nominal means were 71.27 and 70.68 m. Matching observable initial states does not make this simulation bitwise repeatable. The [reported intervals](../../PROTOCOL.md#endpoints-and-uncertainty) resample environment IDs within the observed trials and exclude uncertainty across training runs.

## Reproduce

Use the [local configuration](../../REPRODUCING.md) and choose a new output directory.

```powershell
& $sim reproduce.py --profile local --tasks humanoid --runs runs/biped
& $sim play.py humanoid --runs runs/biped
& $env:PYTHONEXE mobility.py --tasks humanoid --runs runs/biped
```
