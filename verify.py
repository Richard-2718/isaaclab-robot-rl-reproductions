"""Independently check local experiment records and freeze a read-only evidence manifest."""

import argparse
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np

from experiments import TASKS
from statistics_report import CONDITIONS, summarize


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b, label):
    require(isclose(a, b, rel_tol=1e-8, abs_tol=1e-7), f"{label}: {a} differs from {b}")


def outcome(row, task):
    """Reconstruct the simulator's success predicate, including float32 rounding."""
    require(1 <= row["steps"] <= 960 and isfinite(row["return"]), "Invalid episode")
    require(row["truncated"] == (row["steps"] == 960), "Inconsistent timeout")
    require(row["terminated"] or row["truncated"], "Missing termination")
    if task == "franka":
        require(not row["terminated"], "Unexpected cabinet termination")
        success = bool(np.float32(row["peak_opening_m"]) > np.float32(.30))
    else:
        success = row["truncated"] and not row["terminated"]
    require(row["success"] is success, "Incorrect success flag")
    return success


def check_motion(clip, row):
    require(clip["episode"] == row, "Replay and terminal measurements disagree")
    poses = np.asarray(clip["poses"])
    require(poses.shape == ((row["steps"] + 1) // 2, len(clip["links"]), 7), "Invalid replay dimensions")
    require(np.isfinite(poses).all(), "Non-finite link pose")
    require(np.max(abs(np.linalg.norm(poses[:, :, 3:], axis=2) - 1)) < 2e-4, "Invalid unit quaternion")
    same(clip["sample_period"], 1 / 30, "Replay period")


def verify_task(root, task, add, allow_unhashed_training=False):
    spec = TASKS[task]
    folder = root / task
    train = read(folder / "train/training.json")
    result = read(folder / "eval/comparison.json")
    audit = read(folder / "audit/audit.json")
    model = folder / "train" / train["checkpoint"]
    sha = digest(model)
    require(train["checkpoint"] == f"model_{train['iterations']-1}.pt", "Unexpected final checkpoint")
    require(audit["checkpoint_sha256"] == sha, "Intervention checkpoint mismatch")
    for record in (train, result, audit):
        require(record["task"] == task and record["gym_id"] == spec.gym_id, "Task mismatch")
        require(record["checkpoint"] == model.name, "Model name mismatch")
        if record is train and allow_unhashed_training and "checkpoint_sha256" not in record:
            print(f"{task}: training did not log a digest. Both evaluation digests match the local checkpoint.")
        else:
            require(record.get("checkpoint_sha256") == sha, f"{task}: missing or mismatched model digest")
        require(record["seed"] == train["seed"] and record["physics"] == "isaacsim_physx", "Run mismatch")
        require(record["packages"] == train["packages"] and record["sim"] == train["sim"], "Runtime drift")
        require(record["hidden"] == list(spec.hidden) and record["epochs"] == spec.epochs
                and record["minibatches"] == spec.batches and record["horizon"] == spec.horizon,
                "PPO recipe mismatch")
        same(record["target_kl"], spec.kl, "KL")
        same(record["physics_dt"] * record["decimation"], 1/60, "Control interval")
    n = train["iterations"] * train["num_envs"] * spec.horizon
    same(n, train["transitions"], "Transition count")
    same(n / train["train_seconds"], train["transitions_per_second"], "Training throughput")
    add(task, model, "simulated")
    add(task + "_training", folder / "train/training.json", "simulated")
    metric = "peak_opening_m" if task == "franka" else "displacement_m"
    values = {"task": task, "transitions": n}
    for label in ("initial", "trained"):
        path = folder / "eval" / (label + ".json")
        batch = read(path)
        stats = result[label]
        require(len(batch) == stats["episodes"] == result["num_envs"], "Incomplete evaluation")
        require([row["env_id"] for row in batch] == list(range(len(batch))), "Invalid environment IDs")
        require(stats["seed"] == result["initial"]["seed"] != train["seed"], "Evaluation seed mismatch")
        checks = {
            "return_mean": fmean(r["return"] for r in batch), "return_std": pstdev(r["return"] for r in batch),
            "steps_mean": fmean(r["steps"] for r in batch), metric + "_mean": fmean(r[metric] for r in batch),
            "success_rate": fmean(outcome(r, task) for r in batch),
        }
        for key, actual in checks.items():
            same(actual, stats[key], label + " " + key)
            values[label + "_" + key.replace(metric, "distance_m")] = actual
        add(task + "_" + label, path, "simulated", [task] if label == "trained" else [])
    add(task + "_comparison", folder / "eval/comparison.json", "derived",
        [task + "_initial", task + "_trained"])
    replay = folder / "eval/replay.json"
    if replay.exists():
        clip = read(replay)
        check_motion(clip, batch[clip["episode"]["env_id"]])
        add(task + "_replay", replay, "simulated", [task])
    counts = audit["num_envs"]
    seeds = audit["reset_seeds"]
    checks = audit["reset_checks"]
    require(all(0 <= c["reset_max_abs_error"] <= 1e-5 for c in checks), "Initial states differ")
    expected = {(s, k) for s in seeds for k in CONDITIONS} | {(seeds[0], "repeat")}
    require(len(seeds) == len(set(seeds)) and train["seed"] not in seeds, "Audit seed collision")
    require(len(checks) == len(expected) and {(c["seed"], c["condition"]) for c in checks} == expected,
            "Missing reset checks")
    episodes = folder / "audit/episodes.json"
    rows = read(episodes)
    stats = summarize(episodes, task, seeds, counts)
    add(task + "_audit", folder / "audit/audit.json", "simulated", [task])
    add(task + "_episodes", episodes, "simulated", [task])
    index = {}
    for row in rows:
        outcome(row, task)
        index[row["seed"], row["env_id"], row["condition"]] = row
    for cond in CONDITIONS:
        case = folder / "audit" / f"case_{cond}.json"
        if case.exists():
            example = audit["example"]["env_id"]
            check_motion(read(case), index[seeds[0], example, cond])
            add(task + "_case_" + cond, case, "simulated", [task])
        field = "success" if task == "franka" else metric
        scale = 100 if task == "franka" else 1
        physical = [scale * index[s, i, cond][field] for s in seeds for i in range(counts)]
        mean = fmean(physical)
        same(mean, stats["means"][cond][stats["endpoint"]], cond)
        values[cond + "_endpoint"] = mean
        if cond != "nominal":
            same(mean - values["nominal_endpoint"], stats["primary_contrasts"][cond]["change"], cond)
    repeat = read(folder / "audit/repeat.json")
    require(len(repeat) == counts, "Missing repeat controls")
    for i, row in enumerate(repeat):
        require((row["task"], row["condition"], row["seed"], row["env_id"]) == (task, "nominal", seeds[0], i),
                "Unpaired repeat")
        outcome(row, task)
    matched = [index[seeds[0], i, "nominal"] for i in range(counts)]
    diffs = [abs(r[metric] - m[metric]) for r, m in zip(repeat, matched, strict=True)]
    same(fmean(diffs), audit["repeat_check"]["mean_abs_difference_m"], "Repeat residual")
    mismatches = sum(r["success"] != m["success"] for r, m in zip(repeat, matched, strict=True))
    require(mismatches == audit["repeat_check"]["success_disagreements"], "Repeat disagreements")
    for seed in seeds:
        block = folder / f"audit/reset_{seed}.json"
        data = read(block)
        for key in CONDITIONS:
            require(data[key] == [index[seed, i, key] for i in range(counts)], "Reset block differs from audit")
        if seed == seeds[0]:
            require(data["repeat"] == repeat, "Repeated observations changed")
        add(task + f"_reset_{seed}", block, "simulated", [task])
    add(task + "_repeat", folder / "audit/repeat.json", "simulated", [task])
    return values


def verify(root, tasks, snapshot=False, allow_unhashed_training=False):
    records = []
    def add(key, path, kind, parents=None):
        records.append(dict(id=key, path=path.relative_to(root).as_posix(), kind=kind,
                            parents=parents or [], sha256=digest(path)))
    outputs = [verify_task(root, t, add, allow_unhashed_training) for t in tasks]
    csv_path = root / "summary.csv"
    manifest = root / "evidence.json"
    if snapshot:
        require(not manifest.exists() and not csv_path.exists(), "Archive the previous snapshot first")
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=outputs[0].keys())
            writer.writeheader()
            writer.writerows(outputs)
    if manifest.exists() or snapshot:
        add("summary", csv_path, "derived", [t + k for t in tasks for k in ("_comparison", "_episodes", "_training")])
        checks = [dict(file="summary", row=i, column=k, value=v, atol=1e-7)
                  for i, row in enumerate(outputs, 1) for k, v in row.items() if k != "task"]
        data = {"files": records, "checks": checks}
        if snapshot:
            with manifest.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, indent=2, allow_nan=False)
        require(data == read(manifest), "Evidence changed since the snapshot. Check versions and file hashes.")
        with csv_path.open(encoding="utf-8", newline="") as stream:
            for expected, actual in zip(outputs, csv.DictReader(stream), strict=True):
                require(actual["task"] == expected["task"], "CSV task mismatch")
                for k, v in expected.items():
                    if k != "task":
                        same(float(actual[k]), v, k)
    print(f"Verified {len(records)} records for {', '.join(tasks)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--snapshot", action="store_true", help="Create a new summary and hash manifest once")
    parser.add_argument("--allow-unhashed-training", action="store_true",
                        help="Explicitly allow older training logs without a digest. Evaluation hashes remain required.")
    options = parser.parse_args()
    verify(options.runs, options.tasks, options.snapshot, options.allow_unhashed_training)
