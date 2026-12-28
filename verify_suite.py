"""Verify the three-seed study on CPU and optionally freeze its source records."""

import argparse
import json
from math import isfinite
from pathlib import Path
import re
from statistics import fmean, pstdev

import numpy as np
import torch

import franka_ppo as fp
import pull_policy as pp
from statistics_report import CONDITIONS, pair_rows
from suite import DIRECT_UPDATES, EARLY_INDEX, PULL_BATCH, ROUNDS, SEEDS, TASKS
from verify import check_motion, digest, outcome, read, require, same, verify_task


WALK_RESETS = (2027, 2028, 2029)
CONTROLLERS = (*fp.CONTROLS, "direct", "independent")
TEST_SIZE = 256


def expect(record, **fields):
    for name, value in fields.items():
        require(record.get(name) == value, f"Expected {name} = {value}, got {record.get(name)}")


def reset_checks(checks, drawer=False):
    """The reference changes each block. Equal reset signatures across seeds are valid."""
    seeds = fp.RESETS if drawer else WALK_RESETS
    keys = CONTROLLERS if drawer else CONDITIONS
    fields = (("reset", "controller", "max_error", "sha256") if drawer else
              ("seed", "condition", "reset_max_abs_error", "reset_sha256"))
    rows = [(r[fields[0]], r[fields[1]], r[fields[2]], r[fields[3]]) for r in checks]
    expected = {(s, k) for s in seeds for k in keys}
    if not drawer:
        expected.add((seeds[0], "repeat"))
    require(len(rows) == len(expected) and {(s, k) for s, k, _, _ in rows} == expected, "Missing reset checks")
    reference = {}
    for seed, key, error, sha in rows:
        require(re.fullmatch("[0-9a-f]{64}", sha) and 0 <= error <= 1e-5, f"Bad reset {seed}/{key}")
        require((sha == reference.setdefault(seed, sha)) == (error == 0), "Inconsistent reset digest and error")


def native_training(path, task, seed, iterations):
    train = read(path / "training.json")
    spec = TASKS[task]
    expect(train, task=task, gym_id=spec.gym_id, seed=seed, physics="isaacsim_physx",
           num_envs=4096, iterations=iterations, transitions=iterations * 4096 * spec.horizon,
           checkpoint=f"model_{iterations - 1}.pt", horizon=spec.horizon, target_kl=spec.kl,
           hidden=list(spec.hidden), epochs=spec.epochs, minibatches=spec.batches, episode_seconds=16)
    same(train["physics_dt"] * train["decimation"], 1 / 60, "Control interval")
    require(0 < train["train_seconds"] < float("inf"), "Invalid training duration")
    same(train["transitions"] / train["train_seconds"], train["transitions_per_second"], "Throughput")
    if "restart" in train:
        resume = train["restart"]
        n = resume["completed_updates"]
        require(0 < n < iterations, "Invalid restart point")
        name = f"model_{n - 1}.pt"
        expect(resume, checkpoint=name, checkpoint_sha256=digest(path / name),
               remaining_updates=iterations - n, reset_simulation_and_rng=True)
        same(resume["prior_seconds_from_log"] + resume["session_seconds"], train["train_seconds"],
             "Active time across sessions")
    return train


def walker_headers(folder, train, model):
    result = read(folder / "eval/comparison.json")
    audit = read(folder / "audit/audit.json")
    sha = digest(model)
    for header in (result, audit):
        expect(header, checkpoint=model.name, checkpoint_sha256=sha, num_envs=TEST_SIZE,
               **{k: train[k] for k in ("task", "gym_id", "seed", "physics", "packages", "sim",
                                        "physics_dt", "decimation", "episode_seconds", "horizon",
                                        "epochs", "hidden", "minibatches", "target_kl")})
    for key in ("initial", "trained"):
        expect(result[key], seed=WALK_RESETS[0], episodes=TEST_SIZE)
    expect(audit, reset_seeds=list(WALK_RESETS), delay_steps=2)
    reset_checks(audit["reset_checks"])
    return result, audit


def early_humanoid(folder, train, add):
    """Check the intermediate checkpoint against the same training run, without a second training log."""
    model = folder / "train" / f"model_{EARLY_INDEX}.pt"
    base = folder / "early"
    result, audit = walker_headers(base, train, model)
    key = "humanoid_early"
    add(key, model, "simulated")
    for label in ("initial", "trained"):
        path = base / f"eval/{label}.json"
        batch = read(path)
        require([r["env_id"] for r in batch] == list(range(TEST_SIZE)), "Incomplete early evaluation")
        stats = result[label]
        same(fmean(outcome(r, "humanoid") for r in batch), stats["success_rate"], "Early survival")
        same(pstdev(r["return"] for r in batch), stats["return_std"], "Early return spread")
        for field in ("steps", "return", "displacement_m"):
            same(fmean(r[field] for r in batch), stats[field + "_mean"], field)
        add(key + "_" + label, path, "simulated", [key] if label == "trained" else [])
    add(key + "_comparison", base / "eval/comparison.json", "derived", [key + "_initial", key + "_trained"])
    path = base / "audit"
    rows = read(path / "episodes.json")
    pair_rows(rows, "humanoid", WALK_RESETS, TEST_SIZE)
    for row in rows:
        outcome(row, "humanoid")
    repeat = read(path / "repeat.json")
    for seed in WALK_RESETS:
        block = read(path / f"reset_{seed}.json")
        for condition in CONDITIONS:
            group = [r for r in rows if r["seed"] == seed and r["condition"] == condition]
            require(block[condition] == sorted(group, key=lambda r: r["env_id"]), "Early reset block mismatch")
        if seed == WALK_RESETS[0]:
            require(block["repeat"] == repeat and len(repeat) == TEST_SIZE, "Early repeat mismatch")
            for i, r in enumerate(repeat):
                expect(r, task="humanoid", seed=seed, env_id=i, condition="nominal")
                outcome(r, "humanoid")
            pairs = list(zip(block["nominal"], repeat, strict=True))
            expect(audit["repeat_check"], success_disagreements=sum(a["success"] != b["success"] for a, b in pairs))
            same(fmean(abs(a["displacement_m"] - b["displacement_m"]) for a, b in pairs),
                 audit["repeat_check"]["mean_abs_difference_m"], "Early repeat drift")
            for cond in CONDITIONS:
                check_motion(read(path / f"case_{cond}.json"), block[cond][audit["example"]["env_id"]])
    replay = read(base / "eval/replay.json")
    check_motion(replay, batch[replay["episode"]["env_id"]])
    add(key + "_replay", base / "eval/replay.json", "simulated", [key])
    for stem in ("audit", "episodes", "repeat", *(f"reset_{s}" for s in WALK_RESETS),
                 *(f"case_{c}" for c in CONDITIONS)):
        add(key + "_" + stem, path / f"{stem}.json", "simulated", [key])


def progress_checks(history, seed):
    require(len(history) == ROUNDS, "Incomplete PPO history")
    for i, row in enumerate(history):
        expect(row, update=i + 1, reset=10000 + 1000 * seed + i)
        require(all(isfinite(row[k]) for k in ("kl", "objective_gain", "native_return", "peak_m",
                                                "handoff_m", "final_m")), "Non-finite PPO record")
        require(type(row["held"]) is type(row["successes"]) is int and
                0 <= row["held"] <= row["successes"] <= PULL_BATCH and
                max(row["final_m"], row["handoff_m"], 0) <= row["peak_m"] + 1e-6, "Invalid rollout summary")
        steps = row["optimizer_steps"]
        require(type(steps) is int and steps in range(pp.MINIBATCHES, pp.MINIBATCHES * pp.EPOCHS + 1, pp.MINIBATCHES)
                and (steps == pp.MINIBATCHES * pp.EPOCHS or row["kl"] >= pp.TARGET_KL)
                and row["kl"] >= 0 and 0 <= row["clip_fraction"] <= 1, "Invalid PPO update")


def actor_checks(folder, seed, independent=False):
    expected = pp.Actor(independent=independent)
    fp.initialize(expected)
    for name, rounds in (("initial", 0), ("policy", ROUNDS)):
        actor, actual_seed, count = fp.load(folder / f"{name}.pt", "cpu")
        require(actor.independent == independent, "Wrong exploration coordinates")
        require((actual_seed, count) == (seed, rounds), "Mismatched actor metadata")
        require(torch.equal(actor.scale, expected.scale) and
                torch.allclose(actor.center, expected.center, rtol=1e-5, atol=2e-6), "Changed prefix or scales")
        if rounds == 0:
            require(not actor.weight.any(), "Initialization contains learned residuals")
        else:
            require(actor.weight[pp.START:].any(), "No learned suffix")


def drawer_block(block, seed, reset, boundary):
    require(set(block) == set(CONTROLLERS), "Missing or extra controller")
    for key, rows in block.items():
        require(len(rows) == TEST_SIZE, "Incomplete drawer test")
        for i, row in enumerate(rows):
            expect(row, task="franka", train_seed=seed, seed=reset, env_id=i, controller=key,
                   condition={"open": "ablation", "delay": "delay"}.get(key, "nominal"))
            outcome(row, "franka")
            peak, final = row["peak_opening_m"], row["final_opening_m"]
            require(all(isfinite(row[k]) for k in ("peak_opening_m", "final_opening_m", "handoff_m",
                    "prefix_peak_m", "mean_finger_gap_m", "min_handle_distance_m")), "Invalid drawer value")
            require(0 <= row["close_command_fraction"] <= 1 and row["min_handle_distance_m"] >= 0 and
                    max(0, row["handoff_m"]) <= row["prefix_peak_m"] + 1e-6 and
                    max(final, row["prefix_peak_m"]) <= peak + 1e-6, "Invalid drawer measurements")
            require(type(row["held_open"]) is bool and (not row["held_open"] or
                    (row["success"] and np.float32(final) > np.float32(.3))), "Invalid persistence")
    delta = [abs(a["handoff_m"] - b["handoff_m"]) for a, b in zip(block["trained"], block["cut"], strict=True)]
    expect(boundary, reset=reset)
    same(max(delta), boundary["max_drawer_delta_m"], "Maximum handoff drift")
    same(fmean(delta), boundary["mean_drawer_delta_m"], "Mean handoff drift")
    require(0 <= boundary["mean_drawer_delta_m"] <= boundary["max_drawer_delta_m"] <=
            boundary["max_state_delta"] < float("inf"),
            "Invalid handoff state discrepancy")


def drawer(folder, seed, add):
    train, audit, direct = (folder / k for k in ("train", "audit", "direct"))
    native = native_training(direct, "franka", seed, DIRECT_UPDATES)
    baseline = direct / native["checkpoint"]
    meta, test = read(train / "training.json"), read(audit / "audit.json")
    for header in (meta, test):
        expect(header, task="franka", gym_id=native["gym_id"], sim=native["sim"], packages=native["packages"],
               rounds=ROUNDS, initial_sha256=digest(train / "initial.pt"), checkpoint_sha256=digest(train / "policy.pt"))
    expect(meta, seed=seed, num_envs=PULL_BATCH, transitions=ROUNDS * PULL_BATCH * 960,
           decisions=ROUNDS * PULL_BATCH * pp.COUNT, specification=pp.specification(), clip=pp.CLIP,
           epochs=pp.EPOCHS, minibatches=pp.MINIBATCHES, target_kl=pp.TARGET_KL, lr=pp.LR,
           progress_sha256=digest(train / "progress.json"))
    expect(native, transitions=meta["transitions"], checkpoint_sha256=digest(baseline))
    require(0 < meta["train_seconds"] < float("inf"), "Invalid pull training duration")
    expect(test, seed=fp.TEST_SEED, train_seed=seed, num_envs=TEST_SIZE, resets=list(fp.RESETS),
           direct_sha256=native["checkpoint_sha256"])
    actor_checks(train, seed)
    progress_checks(read(train / "progress.json"), seed)
    other = folder / "independent"
    record = read(other / "training.json")
    for k in ("seed", "task", "sim", "gym_id", "packages", "rounds", "num_envs", "transitions",
              "decisions", "clip", "target_kl", "epochs", "minibatches", "lr"):
        require(meta[k] == record[k], f"Independent control differs in {k}")
    expect(record, initial_sha256=digest(other / "initial.pt"), specification=pp.specification(True),
           checkpoint_sha256=digest(other / "policy.pt"), progress_sha256=digest(other / "progress.json"))
    expect(test, independent_sha256=record["checkpoint_sha256"])
    actor_checks(other, seed, True)
    progress_checks(read(other / "progress.json"), seed)
    add("independent_initial", other / "initial.pt", "simulated")
    add("independent", other / "policy.pt", "simulated", ["independent_initial"])
    add("independent_progress", other / "progress.json", "simulated", ["independent_initial"])
    add("independent_training", other / "training.json", "simulated", ["independent", "independent_progress"])
    reset_checks(test["reset_checks"], drawer=True)
    add("direct", baseline, "simulated")
    add("direct_training", direct / "training.json", "simulated")
    add("initial", train / "initial.pt", "simulated")
    add("policy", train / "policy.pt", "simulated", ["initial"])
    add("pull_progress", train / "progress.json", "simulated", ["initial"])
    add("pull_training", train / "training.json", "simulated", ["policy", "pull_progress"])
    parents = ["initial", "policy", "direct", "independent"]
    add("pull_audit", audit / "audit.json", "simulated", parents)
    for reset, boundary in zip(fp.RESETS, test["boundary_checks"], strict=True):
        path = audit / f"reset_{reset}.json"
        block = read(path)
        drawer_block(block, seed, reset, boundary)
        add("pull_" + path.stem, path, "simulated", parents)
        if seed == 42 and reset == fp.RESETS[0]:
            for key in CONTROLLERS:
                clip = audit / f"{key}_case.json"
                check_motion(read(clip), block[key][0])
                add("pull_" + clip.stem, clip, "simulated", ["pull_" + path.stem])


def verify(root, snapshot=False):
    """Check all seeds and return the hash manifest. A new snapshot is never overwritten."""
    root = Path(root)
    path = root / "evidence.json"
    require(not snapshot or not path.exists(), "An evidence snapshot already exists")
    files, models = [], set()
    for seed in SEEDS:
        base = root / f"seed_{seed}"

        def add(key, source, kind, parents=()):
            prefix = f"s{seed}_"
            sha = digest(source)
            if source.suffix == ".pt" and key not in ("initial", "independent_initial"):
                require(sha not in models, f"Reused trained checkpoint at {source}")
                models.add(sha)
            files.append(dict(id=prefix + key, path=source.relative_to(root).as_posix(), kind=kind,
                              parents=[prefix + p for p in parents], sha256=sha))

        for task in ("ant", "humanoid"):
            folder = base / task
            train = native_training(folder / "train", task, seed, TASKS[task].iterations(4096))
            if "restart" in train:
                add(task + "_restart", folder / "train" / train["restart"]["checkpoint"], "simulated")
            walker_headers(folder, train, folder / "train" / train["checkpoint"])
            verify_task(base, task, add)
            if task == "humanoid":
                early_humanoid(folder, train, add)
        drawer(base / "franka", seed, add)
    data = {"files": files, "checks": []}
    if snapshot:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
    if path.exists():
        require(data == read(path), "Evidence changed since the snapshot")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs/v2"))
    cli.add_argument("--snapshot", action="store_true", help="Create evidence.json once after all checks pass")
    args = cli.parse_args()
    result = verify(args.runs, args.snapshot)
    print(f"Verified {len(result['files'])} records across {len(SEEDS)} training seeds.")
