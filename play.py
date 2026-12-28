"""Choose a local policy and run it live in the Isaac Sim desktop application."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
MENU = {
    "ant": "Ant    | Quadruped locomotion with PPO",
    "humanoid": "Humanoid    | Bipedal locomotion with PPO",
    "franka": "Franka    | Original drawer task with PPO",
    "search": "Franka    | Drawer task with a fitted grasp trajectory",
}


def command(task, runs):
    """Only use the final local model selected by the training record."""
    if task == "search":
        folder = runs / "franka"
        model = folder / "search/policy.json"
        check = folder / "control/comparison.json"
        sha = json.loads(check.read_text(encoding="utf-8"))["policy_sha256"] if check.exists() else None
        script = ["drawer_search.py"]
    else:
        folder = runs / task
        cfg = json.loads((folder / "train/training.json").read_text(encoding="utf-8"))
        name = f"model_{cfg['iterations'] - 1}.pt"
        if cfg["task"] != task or cfg["checkpoint"] != name:
            raise ValueError("Training metadata does not match this task")
        model = folder / "train" / name
        audit = folder / "audit/audit.json"
        sha = cfg.get("checkpoint_sha256")
        if audit.exists():
            sha = json.loads(audit.read_text(encoding="utf-8"))["checkpoint_sha256"]
        script = ["run.py", task]
    with model.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha is not None and actual != sha:
        raise ValueError("The model differs from the one used for evaluation")
    return [sys.executable, *script, "--watch", str(model.resolve())]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=list(MENU), nargs="?")
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--check", action="store_true", help="Verify available paths without opening a viewer")
    args = cli.parse_args()
    tasks = list(MENU) if not args.task else [args.task]
    choices = []
    for key in tasks:
        try:
            choices.append((key, command(key, args.runs)))
        except FileNotFoundError:
            if args.task:
                cli.error("Train the selected controller first or check --runs")
    if not choices:
        cli.error("No completed policies in the requested directory")
    print("Isaac Lab  |  Live simulation\n")
    for i, (key, _) in enumerate(choices, 1):
        print(f"  {i}   {MENU[key]}")
    if args.check:
        return
    while True:
        selection = "1" if args.task else input("\nChoose a number or press Enter to quit: ").strip()
        if not selection:
            return
        if selection.isdecimal() and 1 <= int(selection) <= len(choices):
            print("Starting Isaac Sim. The first launch may take a few minutes.", flush=True)
            subprocess.run(choices[int(selection) - 1][1], cwd=ROOT, check=True)
            if args.task:
                return


if __name__ == "__main__":
    main()
