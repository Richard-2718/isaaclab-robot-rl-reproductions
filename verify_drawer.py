"""Audit the supplementary drawer search offline, including elite updates and paired tests."""

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from verify import check_motion, digest, outcome, read, require, same


def link_travel(clip, name):
    """Travel from sampled rigid-link coordinates, independent of simulator joint readout."""
    index = clip["links"].index(["cabinet", name])
    x = np.asarray(clip["poses"])[:, index, 0]
    return float(x[0] - x.min())


def check_wrong_handle(clip):
    require(clip["task"] == "franka", "Expected a cabinet trial")
    row = clip["episode"]
    check_motion(clip, row)
    require(not outcome(row, "franka"), "The example reached the target")
    upper = link_travel(clip, "drawer_handle_top")
    lower = link_travel(clip, "drawer_handle_bottom")
    require(lower > 0.30, "The lower drawer was not opened beyond 30 cm")
    require(upper <= row["peak_opening_m"] + 1e-4, "Inconsistent upper drawer readout")
    return upper, lower


def fit_contrast(prior, fitted, n):
    """Resample complete environment IDs, preserving the three reset seeds."""
    from statistics_report import BOOTSTRAP_SEED, DRAWS

    values = []
    for a, b in zip(prior, fitted, strict=True):
        require((a["seed"], a["env_id"]) == (b["seed"], b["env_id"]), "Mismatched controllers")
        values.append([100 * (b["peak_opening_m"] - a["peak_opening_m"]),
                       100 * (int(b["success"]) - int(a["success"])),
                       100 * (int(b["held_open"]) - int(a["held_open"]))])
    clusters = np.asarray(values).reshape(3, n, 3).mean(axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty((DRAWS, 3))
    for start in range(0, DRAWS, 256):
        batch = samples[start:start + 256]
        batch[:] = clusters[rng.integers(n, size=(len(batch), n))].mean(axis=1)
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return {key: [float(mean), float(low), float(high)] for key, mean, low, high in zip(
        ("peak_cm", "success_pp", "held_pp"), clusters.mean(axis=0), lo, hi, strict=True)}


def check_fit(folder):
    from drawer_search import SIGMA, controller_spec
    policy = read(folder / "policy.json")
    require(policy.get("controller") == controller_spec(), "Controller specification mismatch")
    progress = read(folder / "progress.json")
    n = policy["population"]
    require(len(progress) == policy["generations"], "Missing generation")
    mean = np.zeros(len(SIGMA))
    std = np.array(SIGMA)
    for i, record in enumerate(progress):
        doc = read(folder / f"generation_{i}.json")
        params = np.array(doc["params"])
        rows = doc["rows"]
        require(len(rows) == n and params.shape == (n, len(SIGMA)), "Wrong population")
        require(np.all(np.isfinite(params)), "Invalid parameter")
        np.testing.assert_allclose(params[0], mean, atol=1e-6)
        scores = []
        for j, row in enumerate(rows):
            require((row["env_id"], row["seed"]) == (j, 880 + i), "Mismatched search episode")
            outcome(row, "franka")
            scores.append(row["peak_opening_m"] + 0.25 * row["final_opening_m"] -
                          0.5 * row["min_handle_distance_m"])
        require(all(map(isfinite, scores)), "Invalid fitness")
        require(sum(r["success"] for r in rows) == record["successes"], "Success count mismatch")
        same(fmean(r["peak_opening_m"] for r in rows), record["mean_peak"], "Search mean")
        k = max(4, n // 10)
        order = np.argsort(np.asarray(scores, dtype=np.float32))[::-1]
        require(np.float32(scores[order[k]]) != np.float32(scores[order[k-1]]), "Inspect tied elite cutoff")
        elite = params[order[:k]]
        mean = 0.2 * mean + 0.8 * elite.mean(axis=0)
        std = np.maximum(0.25 * std + 0.75 * elite.std(axis=0), np.array(SIGMA) * 0.08)
        np.testing.assert_allclose(record["center"], mean, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(record["spread"], std, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(policy["params"], mean, atol=1e-6, rtol=1e-6)


def check_test(folder, model, n=256):
    result = read(folder / "comparison.json")
    require(result["policy_sha256"] == digest(model), "Tested the wrong center")
    require(result["startup_seed"] != read(model)["startup_seed"], "Reused startup seed")
    groups = ("prior", "fitted", "open")
    seeds = (9031, 9032, 9033)
    checks = result["reset_checks"]
    expected = {(s, k) for k in groups for s in seeds}
    require(len(checks) == len(expected) and {(r["seed"], r["controller"]) for r in checks} == expected,
            "Missing reset comparisons")
    require(all(0 <= c["max_abs_error"] <= 1e-5 for c in checks), "Unmatched starts")
    pairs = {}
    examples = set()
    for key in groups:
        batch = []
        for s in seeds:
            rows = read(folder / f"{key}_{s}.json")
            require(len(rows) == n, "Missing episode")
            for j, row in enumerate(rows):
                require((row["controller"], row["seed"], row["env_id"]) == (key, s, j), "Unpaired row")
                require(row["condition"] == ("ablation" if key == "open" else "nominal"), "Wrong actuator mode")
                outcome(row, "franka")
                require(row["final_opening_m"] <= row["peak_opening_m"] + 1e-6, "Invalid peak")
                require(not row["held_open"] or (row["success"] and row["final_opening_m"] > .3), "Invalid hold")
            batch.extend(rows)
        pairs[key] = batch
        recorded = result["summary"][key]
        for metric, field in (("peak_m", "peak_opening_m"), ("final_m", "final_opening_m")):
            same(fmean(r[field] for r in batch), recorded[metric], field)
        require(len(batch) == recorded["episodes"] and sum(r["success"] for r in batch) == recorded["successes"]
                and sum(r["held_open"] for r in batch) == recorded["held"], "Wrong test counts")
        clip = read(folder / (key + "_case.json"))
        examples.add(clip["episode"]["env_id"])
        check_motion(clip, batch[clip["episode"]["env_id"]])
        require(link_travel(clip, "drawer_handle_top") <= clip["episode"]["peak_opening_m"] + 1e-4,
                "Sampled handle motion exceeds physical peak")
        print(key, recorded)
    require(len(examples) == 1, "Supplementary examples use different reset IDs")
    print("Fitted minus prior (estimate, lower, upper)", fit_contrast(pairs["prior"], pairs["fitted"], n))
    for key in ("prior", "open"):
        print(key, "to fitted (success pairs)",
              Counter((a["success"], b["success"]) for a, b in zip(pairs[key], pairs["fitted"], strict=True)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--num-envs", type=int, default=256)
    cli.add_argument("--wrong-handle", type=Path, help="Check the optional pilot motion")
    args = cli.parse_args()
    root = args.runs / "franka"
    check_fit(root / "search")
    check_test(root / "control", root / "search/policy.json", args.num_envs)
    if args.wrong_handle:
        print("Peak sampled handle travel (m), top and bottom", check_wrong_handle(read(args.wrong_handle)))
    print("Supplementary drawer records verified.")
