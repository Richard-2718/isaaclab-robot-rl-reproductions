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
    "pull": "Franka    | Coordinated PPO after a partial demonstration",
    "early": "Humanoid    | Intermediate checkpoint at update 501",
    "independent": "Franka    | Independent joint exploration",
    "direct": "Franka    | Direct PPO with the same interaction budget",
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
    elif task in ("pull", "independent", "direct", "early"):
        folder = runs / ("humanoid" if task == "early" else "franka")
        if task == "early":
            model = folder / "train/model_500.pt"
            cfg = json.loads((folder / "early/audit/audit.json").read_text(encoding="utf-8"))
            sha = cfg["checkpoint_sha256"]
            script = ["run.py", "humanoid"]
        else:
            train = folder / ("train" if task == "pull" else task)
            cfg = json.loads((train / "training.json").read_text(encoding="utf-8"))
            if task == "direct":
                model = train / f"model_{cfg['iterations'] - 1}.pt"
                script = ["run.py", "franka"]
            else:
                if "rounds" not in cfg:
                    raise FileNotFoundError("This run only contains direct PPO")
                model = train / "policy.pt"
                script = ["franka_ppo.py"]
            sha = cfg["checkpoint_sha256"]
            audit = folder / "audit/audit.json"
            if audit.exists():
                key = "checkpoint_sha256" if task == "pull" else f"{task}_sha256"
                if sha != json.loads(audit.read_text(encoding="utf-8"))[key]:
                    raise ValueError("Training and audit records disagree")
    else:
        folder = runs / task
        cfg = json.loads((folder / "train/training.json").read_text(encoding="utf-8"))
        if "rounds" in cfg:
            raise FileNotFoundError("Select pull for the phase-conditioned policy")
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
    cli.add_argument("--seed", type=int, choices=(42, 43, 44), help="Select a seed within the multi-seed study")
    cli.add_argument("--check", action="store_true", help="Verify available paths without opening a viewer")
    args = cli.parse_args()
    if args.seed is not None:
        args.runs = args.runs / f"seed_{args.seed}"
        print(f"Training seed {args.seed}")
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
