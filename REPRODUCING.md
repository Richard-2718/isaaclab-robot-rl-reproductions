# Running the experiments on a workstation

## Runtime

The experiments ran on Windows with Python 3.12.14, a local Isaac Lab 3.0.0 wheel and the standalone Isaac Sim 6.0.1-rc.7 build (release.42383.32955d8d.gl). Other recorded versions were RSL-RL 5.5.1, PyTorch 2.11.0+cu130, Warp 1.17.0, NumPy 2.5.4, Gymnasium 1.4.0 and TensorDict 0.15.4. One GeForce RTX 5070 Laptop GPU ran the environments. Use a CUDA-enabled environment with the Isaac Lab task and RSL-RL integrations.

The [Isaac Lab 3.0 installation guide](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html) documents the supported stack, including Isaac Sim 6.2. The earlier Sim build above was already installed on the test machine. We explicitly select `isaacsim_physx` to use Kit and PhysX with the standalone binary. Performance and numerical agreement on a different Sim version remain untested. A CUDA or Kit launch failure stops the run.

During cabinet setup on the 6.0 build, requesting link paths from a mixed Panda and cabinet view crashed native alias discovery. [The compatibility context](sim_compat.py) temporarily separates those two groups, checks their roots and reassembles the result in the original order. The patch expires at the end of environment construction. The physics and actuator implementations stay in the installed packages. Version-specific code also reads private Direct environment fields for measurement. Recheck the tests and observation layout when upgrading.

## Setup in PowerShell

Use a clean checkout. Configure the local paths for this shell session. The Lab interpreter must already import PyTorch, Isaac Lab, Isaac Lab Tasks, RSL-RL and TensorBoard. Use the existing installation or follow NVIDIA's installation guide before running this project.

```powershell
$env:ISAACSIM_PATH = Read-Host 'Standalone Isaac Sim directory'
$env:PYTHONEXE = Read-Host 'Full path of the Isaac Lab python.exe'
$sim = Join-Path $env:ISAACSIM_PATH 'python.bat'
$env:OMP_NUM_THREADS = '4'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
& $env:PYTHONEXE -m unittest -q
& $env:PYTHONEXE fetch_assets.py --dest assets
$env:ISAACSIM_ASSET_ROOT = (Resolve-Path assets).Path.Replace('\','/')
```

The first asset setup fetches 28 files from the NVIDIA Isaac 6.2 content library. Each file is checked against a pinned SHA-256. The fetcher leaves an existing mismatched file untouched. For a previously populated cache, supply its directory to `--dest` and set `ISAACSIM_ASSET_ROOT` to the same directory. It must contain `Isaac/`. USD files and dependencies remain on the workstation. Use the assets under the [NVIDIA Isaac Sim terms](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/).

## Reproduce the multi-seed study

Run these commands from the repository root after setup. Keep the same PowerShell session. Each job launches a fresh simulator process. The first command checks the planned jobs for collisions and missing prerequisites.

```powershell
& $sim suite.py --runs runs/v2 --dry-run
& $sim suite.py --runs runs/v2
& $env:PYTHONEXE verify_suite.py --runs runs/v2 --snapshot
& $env:PYTHONEXE suite_report.py --runs runs/v2 --out runs/v2/report.md
& $sim play.py --runs runs/v2 --seed 42 --check
& $sim play.py --runs runs/v2 --seed 42
```

The full plan runs 36 jobs. To split it up, select `--seeds 42` or a subset of `--stages walk-train pull-train direct-train walk-test pull-test`. Complete both drawer training stages before the paired drawer tests. Use a new output root for another study. The verifier accepts all three seeds together. Omit `--snapshot` to recheck an existing manifest. The report goes to stdout when `--out` is absent.

The viewer reads the checkpoint hashes recorded at training and evaluation. To launch one controller directly, pass `ant`, `humanoid`, `early`, `pull`, `independent` or `direct` after `play.py`. The original pilot has its own menu under `--runs runs`. A fresh clone requires local training before playback.

### Restarting a training job

The default plan trains continuously. Our seed 42 Humanoid session paused after 2,251 updates. To continue an interrupted RSL-RL run, pass its latest trusted checkpoint and cumulative active training time through that update. For example, the local continuation used

```powershell
& $sim run.py humanoid --seed 42 --resume runs/v2/seed_42/humanoid/train/model_2250.pt --prior-seconds 3119.024225950241
```

This example requires that specific unfinished directory, including its original config. Use the matching task, environment count and seed. The training budget comes from the config. The saved update is complete, so learning starts at the next index. The simulator, random streams and rolling statistics restart. The checkpoint supplies the actor, critic, normalizer and optimizer. Use only trusted local files because RSL-RL loads a Python checkpoint. See the [study protocol](STUDY.md) for how we account for the restart.

## Run and inspect the original pilot

Run a single small task first. The smoke profile exercises the full I/O path with 32 training environments, two PPO updates, eight evaluation environments and one audit reset seed. These measurements have no performance interpretation.

```powershell
& $sim reproduce.py --profile smoke --tasks ant --runs runs/smoke
& $sim reproduce.py --profile local --runs runs/study --dry-run
& $sim reproduce.py --profile local --runs runs/study
& $sim play.py --runs runs/study
```

Every task starts three isolated Kit processes in sequence. The launcher refuses to overwrite an existing stage or evidence snapshot. Expect substantial startup time on the first launch and large console logs on some Sim builds. Avoid concurrent Kit jobs on a memory-constrained GPU. The local viewer re-executes policies directly inside Isaac Sim. Select an entry or use `play.py humanoid --runs runs/study`. A live view lasts up to three episode horizons. It can be closed early.

The first local Kit viewer test took about seven minutes including RTX pipeline compilation, 60 live controls and shutdown. A temporarily unresponsive window can coincide with active shader compilation. Look for `RtPso` compilation progress in the Kit log and leave sufficient system memory available. The training and evaluation commands run headlessly.

For the longer Humanoid budget use `--profile reference --tasks humanoid --runs runs/reference`. The larger profile changes only Humanoid's update count. To use another seed, or recover a later stage after an interrupted run, invoke the individual commands. For example, the Ant project uses

```powershell
& $sim run.py ant --iterations 489 --seed 42 --out runs/manual/ant/train
$model = 'runs/manual/ant/train/model_488.pt'
& $sim run.py ant --evaluate $model --out runs/manual/ant/eval
& $sim run.py ant --audit $model --out runs/manual/ant/audit
& $env:PYTHONEXE verify.py --tasks ant --runs runs/manual --snapshot
```

The snapshot records SHA-256 values and numerical checks in `evidence.json` together with `summary.csv`. The launcher creates it automatically. Recheck an existing snapshot without `--snapshot` and with the same task list and order. Run the following for the three-task study.

If changing the training seed manually, pass the same `--seed` to training, evaluation and audit. Keep the evaluation and audit reset seeds distinct from it.

```powershell
& $env:PYTHONEXE verify.py --runs runs/study
& $env:PYTHONEXE statistics_report.py --runs runs/study --num-envs 256 --seeds 2027 2028 2029
& $env:PYTHONEXE mobility.py --runs runs/study
& $env:PYTHONEXE figure_tables.py --runs runs/study --out runs/plot-tables
```

The first command checks terminal outcomes, the transition budget, reset tolerances, policy digests, episode summaries and sampled poses. The second calculates paired intervals, with `--json` for full precision. The third decomposes the distance changes. The last exports CSV tables for local use in OriginPro. It requires the original TensorBoard event files. Reproducing the supplementary controller requires the [additional Franka commands](projects/franka/README.md).

The original Ant and Franka runs predate training-time digest logging. Their final files were fingerprinted after training and checked against both evaluation stages. The verifier requires explicit `--allow-unhashed-training` for those historical records. Fresh runs record SHA-256 at all three stages and use strict verification by default.

## Local outputs

| Relative to each task | Contents |
|---|---|
| `train/` | Resolved recipe, timing, TensorBoard trace and checkpoint files |
| `eval/` | Initial and trained episode records, summaries and median-return motion |
| `audit/` | Aggregate input rows, individual reset blocks, repeat controls and matched examples |
| `search/` and `control/` | Optional Franka search history, fitted parameters and separate evaluation |

Keep model files, log directories and vendor assets outside version control. Only load checkpoints from trusted runs. The project does not fetch pretrained weights.

## Recreate stills

The stills are optional. The simulator, learning and evaluation stages do not depend on Blender. For an image, use a separate CPython 3.11 environment with `bpy==4.5.3`, `usd-core==25.11`, `numpy==1.26.4` and Pillow. Separate environments keep Blender's and Kit's native libraries isolated.

```powershell
$render = Read-Host 'Full path of the separate rendering python.exe'
& $render render_poses.py runs/study/ant/eval/replay.json --assets assets --time 8 --width 1350 --height 900 --samples 16 --output runs/ant.png
```

A sample at time `t` uses the nearest recorded frame. Add `--close` for a detail of the Franka gripper. The static rendering stage reads local geometry, applies the recorded rigid transformations and uses CPU Cycles. It never infers a new robot pose. NVIDIA Isaac assets and third-party packages retain their original ownership and licenses.
