"""Run the multi-seed experiments. Each command owns a fresh output directory."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from experiments import TASKS

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
STAGES = ("walk-train", "pull-train", "direct-train", "walk-test", "pull-test")
ROUNDS = 24
PULL_BATCH = 256
DIRECT_UPDATES, REMAINDER = divmod(ROUNDS * PULL_BATCH * 960, 4096 * TASKS["franka"].horizon)
EARLY_INDEX = 500


def commands(runs, seed, stage):
    root = runs / f"seed_{seed}"
    cabinet = root / "franka"
    drawer = [sys.executable, str(ROOT / "franka_ppo.py")]
    native = [sys.executable, str(ROOT / "run.py")]
    if stage == "pull-train":
        yield drawer + ["--seed", str(seed), "--num-envs", str(PULL_BATCH), "--rounds", str(ROUNDS),
                        "--independent", "--out", str(cabinet / "independent")]
        yield drawer + ["--seed", str(seed), "--num-envs", str(PULL_BATCH), "--rounds", str(ROUNDS),
                        "--out", str(cabinet / "train")]
    elif stage == "direct-train":
        if REMAINDER:
            raise ValueError("The two drawer training budgets must agree exactly")
        yield native + ["franka", "--seed", str(seed), "--iterations", str(DIRECT_UPDATES),
                        "--out", str(cabinet / "direct")]
    elif stage == "pull-test":
        baseline = cabinet / "direct" / f"model_{DIRECT_UPDATES - 1}.pt"
        yield drawer + ["--audit", str(cabinet / "train/policy.pt"), "--direct", str(baseline),
                        "--out", str(cabinet / "audit")]
    elif stage in ("walk-train", "walk-test"):
        for task in ("humanoid", "ant"):
            spec = TASKS[task]
            iters = spec.iterations(4096)
            folder = root / task
            run = native + [task, "--seed", str(seed)]
            if stage == "walk-train":
                yield run + ["--iterations", str(iters), "--out", str(folder / "train")]
                continue
            checks = [(iters - 1, folder)]
            if task == "humanoid":
                checks.append((EARLY_INDEX, folder / "early"))
            for index, output in checks:
                path = folder / "train" / f"model_{index}.pt"
                yield run + ["--evaluate", str(path), "--out", str(output / "eval")]
                yield run + ["--audit", str(path), "--out", str(output / "audit")]
    else:
        raise ValueError("Unknown stage")


def plan(runs, seeds, stages):
    jobs = [cmd for stage in stages for seed in seeds for cmd in commands(runs, seed, stage)]
    existing = set()
    for cmd in jobs:
        output = Path(cmd[cmd.index("--out") + 1])
        for parent in output.parents:
            if parent.is_symlink() or parent.is_junction() or (parent.exists() and not parent.is_dir()):
                raise ValueError(f"Expected an ordinary directory: {parent}")
        if output in existing or os.path.lexists(output):
            raise ValueError(f"Duplicate or occupied output directory: {output}")
        for flag in ("--evaluate", "--audit", "--direct"):
            if flag in cmd:
                source = Path(cmd[cmd.index(flag) + 1])
                needed = [source, source.with_name("training.json")]
                if source.name == "policy.pt":
                    needed.append(source.with_name("initial.pt"))
                    other = source.parent.parent / "independent"
                    needed.extend([other / "training.json", other / "policy.pt"])
                for path in needed:
                    if path.parent not in existing and not path.is_file():
                        raise ValueError(f"Missing prerequisite: {path}")
        existing.add(output)
    return jobs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs/v2"))
    cli.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    cli.add_argument("--stages", choices=STAGES, nargs="+", default=STAGES)
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    try:
        jobs = plan(args.runs.absolute(), args.seeds, args.stages)
    except ValueError as exc:
        cli.error(str(exc))
    show = subprocess.list2cmdline if os.name == "nt" else shlex.join
    for cmd in jobs:
        print(show(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
