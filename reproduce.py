"""Train, evaluate and audit Isaac Lab policies, then verify and report the results."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from experiments import TASKS


ROOT = Path(__file__).resolve().parent


def commands(tasks, profile, runs):
    """Run each Kit session in a fresh interpreter with the parent's Isaac Sim environment."""
    smoke = profile == "smoke"
    train_count, test_count = ("32", "8") if smoke else ("4096", "256")
    seeds = ["2027"] if smoke else ["2027", "2028", "2029"]
    for task in tasks:
        spec = TASKS[task]
        iterations = spec.local_iterations
        if smoke:
            iterations = 2
        elif profile == "reference":
            iterations = spec.iterations(int(train_count))
        folder = runs / task
        checkpoint = str(folder / "train" / f"model_{iterations - 1}.pt")
        run = [sys.executable, str(ROOT / "run.py"), task, "--seed", "42"]
        yield run + ["--num-envs", train_count, "--iterations", str(iterations), "--out", str(folder / "train")]
        yield run + ["--num-envs", test_count, "--evaluate", checkpoint, "--eval-seed", seeds[0],
                     "--out", str(folder / "eval")]
        yield run + ["--num-envs", test_count, "--audit", checkpoint, "--audit-seeds", *seeds,
                     "--out", str(folder / "audit")]

    selection = ["--runs", str(runs), "--tasks", *tasks]
    yield [sys.executable, str(ROOT / "verify.py"), *selection, "--snapshot"]
    yield [sys.executable, str(ROOT / "statistics_report.py"), *selection, "--seeds", *seeds,
           "--num-envs", test_count]


def preflight(runs, tasks):
    """Catch collisions anywhere in the suite before starting the first training job."""
    if len(set(tasks)) != len(tasks):
        raise ValueError("Choose each task only once")
    outputs = [runs / "evidence.json", runs / "summary.csv"]
    for task in tasks:
        folder = runs / task
        if folder.is_symlink() or folder.is_junction():
            raise ValueError(f"Expected a regular task directory at {folder}")
        outputs.extend(folder / stage for stage in ("train", "eval", "audit"))
    for output in outputs:
        if os.path.lexists(output):
            raise ValueError(f"Output already exists at {output}. Choose a fresh --runs directory.")
        if output.parent.exists() and not output.parent.is_dir():
            raise ValueError(f"Expected a directory at {output.parent}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Launch via Isaac Sim python.bat with the Isaac Lab interpreter. Each task writes train, "
               "eval and audit directories. The final steps create summary.csv and evidence.json "
               "and print a paired intervention report.",
    )
    parser.add_argument("--profile", choices=("local", "reference", "smoke"), default="local",
                        help="local uses the recorded iterations, reference rounds up to the budget, "
                             "smoke uses 2 iterations with 32 training and 8 test environments. "
                             "Both larger profiles use 4096 training and 256 test environments.")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS),
                        help="Tasks to run in sequence (default: all three)")
    parser.add_argument("--runs", type=Path, default=Path("runs"),
                        help="Output root relative to the caller (default: runs). Existing outputs are protected.")
    parser.add_argument("--dry-run", action="store_true", help="Check outputs and print commands without running them")
    args = parser.parse_args(argv)
    runs = args.runs.resolve()
    try:
        preflight(runs, args.tasks)
    except ValueError as exc:
        parser.error(str(exc))

    format_command = subprocess.list2cmdline if os.name == "nt" else shlex.join
    for command in commands(args.tasks, args.profile, runs):
        print(format_command(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
