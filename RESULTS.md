# Frozen-policy evaluations in Isaac Lab

[Study design](STUDY.md) · [Locomotion](#locomotion) · [Franka](#franka) · [Reproduce the tables](REPRODUCING.md#reproduce-the-multi-seed-study)

**Three training seeds, 41,472 primary evaluation episodes.** Each walker checkpoint contributes three conditions and Franka contributes nine. We evaluated three reset seeds per condition, with 256 first episodes per reset. An additional 2,304 repeated walker episodes check simulator variability.

Each condition uses 256 environment IDs per reset and training seed. Seed columns report means over first episodes, including failures. Percentages include counts. Mean, sample SD and range describe equally weighted training seeds. Episodes sharing a trained policy or startup scene are repeated measurements. Differences use the order shown, with pp denoting percentage points.

## Locomotion

Reset seeds 2027, 2028, 2029. Forward distance is signed torso displacement along X. Survival requires reaching 16 s without a fall. Delay shifts commands by two ticks (33.33 ms). Ablation masks foot wrench inputs. Repeated nominal trials measure simulation drift and are excluded from the primary estimates.

### Ant after 489 updates

| Condition | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| nominal | Forward (m) | 68.94 | 57.60 | 63.09 | 63.21 | 5.67 | 57.60 to 68.94 |
| nominal | Survived (%) | 91.67 (704/768) | 92.32 (709/768) | 90.76 (697/768) | 91.58 | 0.78 | 90.76 to 92.32 |
| nominal | Absolute lateral (m) | 9.59 | 4.43 | 3.07 | 5.70 | 3.44 | 3.07 to 9.59 |
| nominal | Return | 68.72 | 61.25 | 63.73 | 64.57 | 3.80 | 61.25 to 68.72 |
| delay | Forward (m) | 3.26 | 19.46 | -4.65 | 6.02 | 12.29 | -4.65 to 19.46 |
| delay | Survived (%) | 87.50 (672/768) | 76.43 (587/768) | 88.80 (682/768) | 84.24 | 6.80 | 76.43 to 88.80 |
| delay | Absolute lateral (m) | 29.06 | 11.78 | 12.56 | 17.80 | 9.76 | 11.78 to 29.06 |
| delay | Return | -1.93 | 10.89 | -14.21 | -1.75 | 12.55 | -14.21 to 10.89 |
| ablation | Forward (m) | 59.57 | 6.19 | 50.81 | 38.86 | 28.63 | 6.19 to 59.57 |
| ablation | Survived (%) | 92.19 (708/768) | 92.97 (714/768) | 90.36 (694/768) | 91.84 | 1.34 | 90.36 to 92.97 |
| ablation | Absolute lateral (m) | 20.92 | 0.37 | 6.49 | 9.26 | 10.55 | 0.37 to 20.92 |
| ablation | Return | 61.20 | 16.25 | 54.61 | 44.02 | 24.27 | 16.25 to 61.20 |

Nominal repeat on reset 2027 by training seed (mean absolute distance difference, survival disagreements) — 42 (0.00 m, 0/256), 43 (0.00 m, 0/256), 44 (0.00 m, 0/256).

<details>
<summary>Ant intervention effects</summary>

| Difference | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| delay - nominal | Forward (m) | -65.68 | -38.14 | -67.74 | -57.19 | 16.52 | -67.74 to -38.14 |
| delay - nominal | Survived (pp) | -4.17 | -15.89 | -1.95 | -7.34 | 7.49 | -15.89 to -1.95 |
| ablation - nominal | Forward (m) | -9.37 | -51.41 | -12.27 | -24.35 | 23.48 | -51.41 to -9.37 |
| ablation - nominal | Survived (pp) | 0.52 | 0.65 | -0.39 | 0.26 | 0.57 | -0.39 to 0.65 |

</details>

### Humanoid after 501 updates

| Condition | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| nominal | Forward (m) | 70.76 | 61.80 | 75.54 | 69.37 | 6.97 | 61.80 to 75.54 |
| nominal | Survived (%) | 96.61 (742/768) | 93.23 (716/768) | 96.88 (744/768) | 95.57 | 2.03 | 93.23 to 96.88 |
| nominal | Absolute lateral (m) | 9.53 | 17.28 | 4.75 | 10.52 | 6.32 | 4.75 to 17.28 |
| nominal | Return | 102.93 | 94.48 | 108.32 | 101.91 | 6.98 | 94.48 to 108.32 |
| delay | Forward (m) | 0.24 | 0.95 | 0.50 | 0.56 | 0.36 | 0.24 to 0.95 |
| delay | Survived (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| delay | Absolute lateral (m) | 0.17 | 0.47 | 0.19 | 0.28 | 0.16 | 0.17 to 0.47 |
| delay | Return | -0.16 | 1.34 | 0.22 | 0.47 | 0.78 | -0.16 to 1.34 |
| ablation | Forward (m) | 59.82 | 60.83 | 66.18 | 62.28 | 3.42 | 59.82 to 66.18 |
| ablation | Survived (%) | 87.50 (672/768) | 96.48 (741/768) | 94.53 (726/768) | 92.84 | 4.73 | 87.50 to 96.48 |
| ablation | Absolute lateral (m) | 2.11 | 3.17 | 4.79 | 3.36 | 1.35 | 2.11 to 4.79 |
| ablation | Return | 90.51 | 94.39 | 99.31 | 94.74 | 4.41 | 90.51 to 99.31 |

Nominal repeat on reset 2027 by training seed (mean absolute distance difference, survival disagreements) — 42 (3.62 m, 13/256), 43 (2.63 m, 28/256), 44 (2.02 m, 6/256).

<details>
<summary>Humanoid intervention effects at 501 updates</summary>

| Difference | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| delay - nominal | Forward (m) | -70.52 | -60.86 | -75.04 | -68.81 | 7.25 | -75.04 to -60.86 |
| delay - nominal | Survived (pp) | -96.61 | -93.23 | -96.88 | -95.57 | 2.03 | -96.88 to -93.23 |
| ablation - nominal | Forward (m) | -10.93 | -0.98 | -9.36 | -7.09 | 5.35 | -10.93 to -0.98 |
| ablation - nominal | Survived (pp) | -9.11 | 3.26 | -2.34 | -2.73 | 6.19 | -9.11 to 3.26 |

</details>

### Humanoid after 2,495 updates

| Condition | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| nominal | Forward (m) | 83.17 | 80.27 | 85.79 | 83.08 | 2.76 | 80.27 to 85.79 |
| nominal | Survived (%) | 91.67 (704/768) | 92.84 (713/768) | 94.27 (724/768) | 92.93 | 1.30 | 91.67 to 94.27 |
| nominal | Absolute lateral (m) | 6.38 | 2.25 | 9.11 | 5.92 | 3.45 | 2.25 to 9.11 |
| nominal | Return | 114.13 | 112.54 | 117.88 | 114.85 | 2.75 | 112.54 to 117.88 |
| delay | Forward (m) | 0.20 | 0.53 | 0.15 | 0.29 | 0.21 | 0.15 to 0.53 |
| delay | Survived (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| delay | Absolute lateral (m) | 0.10 | 0.10 | 0.05 | 0.08 | 0.03 | 0.05 to 0.10 |
| delay | Return | -0.39 | 0.20 | -0.45 | -0.21 | 0.36 | -0.45 to 0.20 |
| ablation | Forward (m) | 7.64 | 37.42 | 41.73 | 28.93 | 18.56 | 7.64 to 41.73 |
| ablation | Survived (%) | 0.00 (0/768) | 32.81 (252/768) | 7.03 (54/768) | 13.28 | 17.28 | 0.00 to 32.81 |
| ablation | Absolute lateral (m) | 1.57 | 4.60 | 5.18 | 3.78 | 1.94 | 1.57 to 5.18 |
| ablation | Return | 13.14 | 56.76 | 59.32 | 43.07 | 25.96 | 13.14 to 59.32 |

Nominal repeat on reset 2027 by training seed (mean absolute distance difference, survival disagreements) — 42 (6.47 m, 19/256), 43 (5.80 m, 20/256), 44 (6.24 m, 18/256).

<details>
<summary>Humanoid intervention effects at 2,495 updates</summary>

| Difference | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| delay - nominal | Forward (m) | -82.97 | -79.74 | -85.65 | -82.79 | 2.96 | -85.65 to -79.74 |
| delay - nominal | Survived (pp) | -91.67 | -92.84 | -94.27 | -92.93 | 1.30 | -94.27 to -91.67 |
| ablation - nominal | Forward (m) | -75.53 | -42.85 | -44.06 | -54.15 | 18.53 | -75.53 to -42.85 |
| ablation - nominal | Survived (pp) | -91.67 | -60.03 | -87.24 | -79.64 | 17.13 | -91.67 to -60.03 |

</details>

### Humanoid at full budget minus early checkpoint

Reset state hashes match in all 27 condition blocks across checkpoints. Each difference pairs the same training seed, reset seed and environment ID.

| Difference | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| nominal | Forward (m) | 12.41 | 18.47 | 10.25 | 13.71 | 4.26 | 10.25 to 18.47 |
| nominal | Survived (pp) | -4.95 | -0.39 | -2.60 | -2.65 | 2.28 | -4.95 to -0.39 |
| nominal | Absolute lateral (m) | -3.15 | -15.03 | 4.36 | -4.61 | 9.78 | -15.03 to 4.36 |
| nominal | Return | 11.19 | 18.06 | 9.57 | 12.94 | 4.51 | 9.57 to 18.06 |
| delay | Forward (m) | -0.04 | -0.42 | -0.35 | -0.27 | 0.20 | -0.42 to -0.04 |
| delay | Survived (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| delay | Absolute lateral (m) | -0.07 | -0.37 | -0.14 | -0.19 | 0.16 | -0.37 to -0.07 |
| delay | Return | -0.23 | -1.14 | -0.67 | -0.68 | 0.46 | -1.14 to -0.23 |
| ablation | Forward (m) | -52.18 | -23.41 | -24.45 | -33.35 | 16.32 | -52.18 to -23.41 |
| ablation | Survived (pp) | -87.50 | -63.67 | -87.50 | -79.56 | 13.76 | -87.50 to -63.67 |
| ablation | Absolute lateral (m) | -0.54 | 1.42 | 0.38 | 0.42 | 0.98 | -0.54 to 1.42 |
| ablation | Return | -77.37 | -37.64 | -39.98 | -51.66 | 22.29 | -77.37 to -37.64 |

Nominal travel grew in all three runs. Survival declined in all three, and the missing-input test shows a larger loss of survival. At the final checkpoint, repeating nominal trials from matched resets changed individual distances by roughly 6 m on average in absolute value. Identical initial states did not ensure identical trajectories.

## Franka

Reset seeds 9031, 9032, 9033. Held means the top drawer stayed beyond 30 cm for the final 30 samples (0.5 s). Crossed counts any reading beyond 30 cm. The last two measures examine the end of the demonstrated interval at tick 780.

Trained uses coordinated exploration. Independent changes the exploration coordinates and scales. Continue extends the last demonstrated joint velocity through the rest of the episode. Fast scales that velocity by 1.25, a multiplier selected in a development probe. Initial uses the demonstration and then holds the commanded pose. Cut disables learned motion after 13 s. Direct uses the native PPO recipe with the same simulation budget. Open fixes the finger targets open. Delay adds two command ticks. Contrasts pair reset seed and environment ID within each training seed. For controls without policy updates, seed columns describe repeated evaluations of the same rule.

### Holds through the last half second

| Condition | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| trained | Held (%) | 100.00 (768/768) | 100.00 (768/768) | 100.00 (768/768) | 100.00 | 0.00 | 100.00 to 100.00 |
| independent | Held (%) | 38.02 (292/768) | 0.00 (0/768) | 98.83 (759/768) | 45.62 | 49.85 | 0.00 to 98.83 |
| continue | Held (%) | 100.00 (768/768) | 100.00 (768/768) | 100.00 (768/768) | 100.00 | 0.00 | 100.00 to 100.00 |
| fast | Held (%) | 100.00 (768/768) | 100.00 (768/768) | 100.00 (768/768) | 100.00 | 0.00 | 100.00 to 100.00 |
| initial | Held (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| cut | Held (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| direct | Held (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| open | Held (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| delay | Held (%) | 100.00 (768/768) | 100.00 (768/768) | 100.00 (768/768) | 100.00 | 0.00 | 100.00 to 100.00 |

### Crossings and opening distances

| Condition | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| trained | Crossed (%) | 100.00 (768/768) | 100.00 (768/768) | 100.00 (768/768) | 100.00 | 0.00 | 100.00 to 100.00 |
| trained | Final (cm) | 40.00 | 40.00 | 40.00 | 40.00 | 0.00 | 40.00 to 40.00 |
| trained | Peak (cm) | 40.00 | 40.00 | 40.00 | 40.00 | 0.00 | 40.00 to 40.00 |
| independent | Crossed (%) | 91.15 (700/768) | 97.27 (747/768) | 99.48 (764/768) | 95.96 | 4.32 | 91.15 to 99.48 |
| independent | Final (cm) | 31.60 | 32.38 | 34.17 | 32.72 | 1.32 | 31.60 to 34.17 |
| independent | Peak (cm) | 32.82 | 32.58 | 34.22 | 33.21 | 0.89 | 32.58 to 34.22 |
| continue | Crossed (%) | 100.00 (768/768) | 100.00 (768/768) | 100.00 (768/768) | 100.00 | 0.00 | 100.00 to 100.00 |
| continue | Final (cm) | 36.79 | 36.79 | 36.79 | 36.79 | 0.00 | 36.79 to 36.79 |
| continue | Peak (cm) | 36.79 | 36.79 | 36.79 | 36.79 | 0.00 | 36.79 to 36.79 |
| fast | Crossed (%) | 100.00 (768/768) | 100.00 (768/768) | 100.00 (768/768) | 100.00 | 0.00 | 100.00 to 100.00 |
| fast | Final (cm) | 39.99 | 39.99 | 39.99 | 39.99 | 0.00 | 39.99 to 39.99 |
| fast | Peak (cm) | 39.99 | 39.99 | 39.99 | 39.99 | 0.00 | 39.99 to 39.99 |
| initial | Crossed (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| initial | Final (cm) | 20.65 | 20.65 | 20.65 | 20.65 | 0.00 | 20.65 to 20.65 |
| initial | Peak (cm) | 21.25 | 21.25 | 21.25 | 21.25 | 0.00 | 21.25 to 21.25 |
| cut | Crossed (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| cut | Final (cm) | 20.43 | 20.53 | 20.46 | 20.47 | 0.05 | 20.43 to 20.53 |
| cut | Peak (cm) | 20.98 | 21.10 | 21.00 | 21.03 | 0.06 | 20.98 to 21.10 |
| direct | Crossed (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| direct | Final (cm) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| direct | Peak (cm) | 0.01 | 0.01 | 0.00 | 0.01 | 0.01 | 0.00 to 0.01 |
| open | Crossed (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| open | Final (cm) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| open | Peak (cm) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| delay | Crossed (%) | 100.00 (768/768) | 100.00 (768/768) | 100.00 (768/768) | 100.00 | 0.00 | 100.00 to 100.00 |
| delay | Final (cm) | 40.00 | 40.00 | 40.00 | 40.00 | 0.00 | 40.00 to 40.00 |
| delay | Peak (cm) | 40.00 | 40.00 | 40.00 | 40.00 | 0.00 | 40.00 to 40.00 |

<details>
<summary>Opening and prior crossings at the 13 s boundary</summary>

| Condition | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| trained | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| trained | At 13 s (cm) | 20.58 | 20.61 | 20.58 | 20.59 | 0.02 | 20.58 to 20.61 |
| independent | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| independent | At 13 s (cm) | 20.60 | 20.66 | 20.65 | 20.64 | 0.03 | 20.60 to 20.66 |
| continue | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| continue | At 13 s (cm) | 20.61 | 20.61 | 20.61 | 20.61 | 0.00 | 20.61 to 20.61 |
| fast | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| fast | At 13 s (cm) | 20.61 | 20.61 | 20.61 | 20.61 | 0.00 | 20.61 to 20.61 |
| initial | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| initial | At 13 s (cm) | 20.61 | 20.61 | 20.61 | 20.61 | 0.00 | 20.61 to 20.61 |
| cut | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| cut | At 13 s (cm) | 20.58 | 20.61 | 20.58 | 20.59 | 0.02 | 20.58 to 20.61 |
| direct | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| direct | At 13 s (cm) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| open | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| open | At 13 s (cm) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| delay | Crossed by 13 s (%) | 0.00 (0/768) | 0.00 (0/768) | 0.00 (0/768) | 0.00 | 0.00 | 0.00 to 0.00 |
| delay | At 13 s (cm) | 20.57 | 20.59 | 20.57 | 20.57 | 0.01 | 20.57 to 20.59 |

</details>

At 13 s, the absolute difference in drawer opening between trained and cut by training seed (mean, maximum in mm) was 42 (0, 0), 43 (0, 0), 44 (0, 0).

<details>
<summary>Paired contrasts against the coordinated policy</summary>

| Difference | Measure | 42 | 43 | 44 | Mean | SD | Range |
|:---|:---|---:|---:|---:|---:|---:|---:|
| trained - independent | Held (pp) | 61.98 | 100.00 | 1.17 | 54.38 | 49.85 | 1.17 to 100.00 |
| trained - independent | Crossed (pp) | 8.85 | 2.73 | 0.52 | 4.04 | 4.32 | 0.52 to 8.85 |
| trained - independent | Final (cm) | 8.40 | 7.62 | 5.83 | 7.28 | 1.32 | 5.83 to 8.40 |
| trained - independent | Peak (cm) | 7.18 | 7.42 | 5.78 | 6.79 | 0.89 | 5.78 to 7.42 |
| trained - continue | Held (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| trained - continue | Crossed (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| trained - continue | Final (cm) | 3.21 | 3.21 | 3.21 | 3.21 | 0.00 | 3.21 to 3.21 |
| trained - continue | Peak (cm) | 3.21 | 3.21 | 3.21 | 3.21 | 0.00 | 3.21 to 3.21 |
| trained - fast | Held (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| trained - fast | Crossed (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| trained - fast | Final (cm) | 0.01 | 0.01 | 0.01 | 0.01 | 0.00 | 0.01 to 0.01 |
| trained - fast | Peak (cm) | 0.01 | 0.01 | 0.01 | 0.01 | 0.00 | 0.01 to 0.01 |
| trained - initial | Held (pp) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 to 100.00 |
| trained - initial | Crossed (pp) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 to 100.00 |
| trained - initial | Final (cm) | 19.35 | 19.35 | 19.35 | 19.35 | 0.00 | 19.35 to 19.35 |
| trained - initial | Peak (cm) | 18.75 | 18.75 | 18.75 | 18.75 | 0.00 | 18.75 to 18.75 |
| trained - cut | Held (pp) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 to 100.00 |
| trained - cut | Crossed (pp) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 to 100.00 |
| trained - cut | Final (cm) | 19.57 | 19.47 | 19.54 | 19.53 | 0.05 | 19.47 to 19.57 |
| trained - cut | Peak (cm) | 19.02 | 18.90 | 19.00 | 18.97 | 0.06 | 18.90 to 19.02 |
| trained - direct | Held (pp) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 to 100.00 |
| trained - direct | Crossed (pp) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 to 100.00 |
| trained - direct | Final (cm) | 40.00 | 40.00 | 40.00 | 40.00 | 0.00 | 40.00 to 40.00 |
| trained - direct | Peak (cm) | 39.99 | 39.99 | 40.00 | 39.99 | 0.01 | 39.99 to 40.00 |
| trained - open | Held (pp) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 to 100.00 |
| trained - open | Crossed (pp) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 to 100.00 |
| trained - open | Final (cm) | 40.00 | 40.00 | 40.00 | 40.00 | 0.00 | 40.00 to 40.00 |
| trained - open | Peak (cm) | 40.00 | 40.00 | 40.00 | 40.00 | 0.00 | 40.00 to 40.00 |
| trained - delay | Held (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| trained - delay | Crossed (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| trained - delay | Final (cm) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |
| trained - delay | Peak (cm) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 to 0.00 |

</details>

The three independent-exploration actors crossed the threshold in **2,211 of 2,304** episodes, but only **1,051** satisfied the hold criterion. The coordinated actors held the drawer open every time. Both velocity controls did too. The faster rule finished within 0.01 cm of coordinated PPO on average at the displayed precision. These comparisons apply to the tested simulator, controller and cabinet.

[Return to the gallery](README.md) · [Scoring implementation](suite_report.py) · [Verification](verify_suite.py)
