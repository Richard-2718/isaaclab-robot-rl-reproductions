"""Paired intervention summaries for the three Isaac Lab policies. CPU only."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


TASKS = ("ant", "humanoid", "franka")
CONDITIONS = ("nominal", "delay", "ablation")
DRAWS = 10_000
BOOTSTRAP_SEED = 617
WALK = ("Forward displacement (m)", "Falls (%)", "Absolute lateral displacement (m)", "Duration (s)", "Return")
DRAWER = ("Peak success (%)", "Peak opening (cm)", "Final opening (cm)", "Held open (%)",
          "Closest handle distance (cm)", "Return")


def _measures(row, task):
    """Convert one terminal record to SI-derived display units and percentages."""
    def number(key):
        value = row.get(key)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Expected a finite number for {key}")
        return value

    steps = row.get("steps")
    success = row.get("success")
    if type(steps) is not int or not 1 <= steps <= 960 or type(success) is not bool:
        raise ValueError("Invalid step count or success flag")
    reward = number("return")
    if task != "franka":
        if success and steps != 960:
            raise ValueError("A walker cannot survive the horizon in fewer than 960 steps")
        return number("displacement_m"), 100 * (not success), abs(number("lateral_m")), steps / 60, reward

    peak, final = number("peak_opening_m"), number("final_opening_m")
    closest, held = number("min_handle_distance_m"), row.get("held_open")
    if type(held) is not bool or closest < 0 or peak < 0 or final > peak + 1e-6:
        raise ValueError("Inconsistent drawer measurements")
    # Allow for a float32 comparison at the simulator's strict threshold.
    if (abs(peak - .30) > 1e-6 and success != (peak > .30)) or (held and (not success or final < .30 - 1e-6)):
        raise ValueError("Inconsistent drawer success flags")
    return 100 * success, 100 * peak, 100 * final, 100 * held, 100 * closest, reward


def pair_rows(rows, task, seeds=None, num_envs=None):
    """Form one array [environment, condition, metric] per reset seed."""
    if task not in TASKS or not isinstance(rows, list) or not rows:
        raise ValueError("Expected a known task and a nonempty list of episode records")
    by_seed = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("task") != task:
            raise ValueError(f"Expected only {task} records")
        seed, env = row.get("seed"), row.get("env_id")
        condition = row.get("condition")
        if any(type(i) is not int or i < 0 for i in (seed, env)) or condition not in CONDITIONS:
            raise ValueError("Invalid seed, environment ID or condition")
        slot = by_seed.setdefault(seed, {}).setdefault(env, {})
        if condition in slot:
            raise ValueError(f"Duplicate {condition} for seed {seed}, environment {env}")
        slot[condition] = _measures(row, task)

    if seeds is not None and set(by_seed) != set(seeds):
        raise ValueError("Reset seeds differ from the requested set")
    groups = {}
    ids = sorted(next(iter(by_seed.values())))
    if num_envs is not None and ids != list(range(num_envs)):
        raise ValueError(f"Expected environment IDs 0 through {num_envs - 1}")
    for seed, batch in sorted(by_seed.items()):
        if sorted(batch) != ids:
            raise ValueError(f"Different environment IDs for reset seed {seed}")
        values = []
        for env, slot in sorted(batch.items()):
            missing = set(CONDITIONS) - slot.keys()
            if missing:
                raise ValueError(f"Missing {sorted(missing)} for seed {seed}, environment {env}")
            values.append([slot[c] for c in CONDITIONS])
        groups[seed] = np.asarray(values, dtype=np.float64)
    return groups


def paired_effects(groups, draws=DRAWS):
    """Bootstrap complete environment clusters, jointly for both primary contrasts."""
    # Different resets of a given environment can share its startup material.
    # With a balanced design, resampling its mean contrast is exactly equivalent
    # to resampling the complete set of its paired episodes across all seeds.
    primary = np.stack(list(groups.values()))[:, :, :, 0]
    delta = primary[:, :, 1:] - primary[:, :, :1]
    by_env = delta.mean(axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty((draws, 2))
    for start in range(0, draws, 256):
        chunk = samples[start:start + 256]
        ids = rng.integers(len(by_env), size=(len(chunk), len(by_env)))
        chunk[:] = by_env[ids].mean(axis=1)
    bounds = np.quantile(samples, [.025, .975], axis=0, method="linear")
    contrasts = {}
    for i, name in enumerate(CONDITIONS[1:]):
        d = delta[:, :, i]
        contrasts[name] = {
            "change": float(d.mean()),
            "interval_95": bounds[:, i].tolist(),
            "lower_same_higher": [int(np.count_nonzero(mask)) for mask in (d < 0, d == 0, d > 0)],
        }
    return contrasts


def summarize(path, task, seeds=None, num_envs=None):
    """Recalculate a task from audit/episodes.json. The CLI exposes this output via --json."""
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    groups = pair_rows(rows, task, seeds, num_envs)
    labels = DRAWER if task == "franka" else WALK
    means = np.concatenate(list(groups.values())).mean(axis=0)
    n = len(next(iter(groups.values())))
    return {
        "task": task,
        "clusters": n,
        "episodes_per_condition": n * len(groups),
        "means": {c: dict(zip(labels, values.tolist(), strict=True))
                  for c, values in zip(CONDITIONS, means, strict=True)},
        "endpoint": labels[0],
        "change_unit": "percentage points" if task == "franka" else "m",
        "primary_contrasts": paired_effects(groups),
        "primary_by_reset_seed": {
            str(seed): dict(zip(CONDITIONS, group[:, :, 0].mean(axis=0).tolist(), strict=True))
            for seed, group in groups.items()
        },
        "bootstrap": {"unit": "env_id", "draws": DRAWS, "seed": BOOTSTRAP_SEED, "method": "percentile"},
    }


def task_report(result):
    task = result["task"]
    drawer = task == "franka"
    unit = result["change_unit"]
    ablation = "Gripper forced open" if drawer else "Foot wrench input zeroed"
    means = result["means"]
    lines = [
        f"## {task.title()}",
        "",
        f"Each condition has {result['episodes_per_condition']:,} episodes across "
        f"{result['clusters']:,} environment clusters. The primary endpoint is "
        + ("the fraction whose peak drawer opening exceeded 30 cm."
           if drawer else "signed displacement along world X, including falls."),
        "",
        "| Mean | Nominal | Two-step delay | " + ablation + " |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric in means["nominal"]:
        lines.append(f"| {metric} | " + " | ".join(f"{means[c][metric]:.2f}" for c in CONDITIONS) + " |")
    lines += [
        "",
        f"| Primary contrast ({unit}) | Mean change | 95% interval | Lower / same / higher |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, label in (("delay", "Two-step delay"), ("ablation", ablation)):
        effect = result["primary_contrasts"][name]
        lower, upper = effect["interval_95"]
        counts = " / ".join(map(str, effect["lower_same_higher"]))
        lines.append(f"| {label} | {effect['change']:+.2f} | [{lower:+.2f}, {upper:+.2f}] | {counts} |")
    lines += [
        "",
        f"| Reset seed | Nominal {result['endpoint'].lower()} | Delay change ({unit}) | Ablation change ({unit}) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for seed, values in result["primary_by_reset_seed"].items():
        base, delay, ablated = (values[c] for c in CONDITIONS)
        lines.append(f"| {seed} | {base:.2f} | {delay-base:+.2f} | {ablated-base:+.2f} |")
    if drawer:
        lines += ["", "The actuator intervention forces an open gripper. Held open requires more than "
                  "30 cm of opening throughout the final 0.5 s."]
    else:
        lines += ["", "The observation intervention zeros the raw foot force and torque channels before "
                  "any policy normalization. Falls include a fall on the final control step. "
                  "Lateral displacement is the absolute change in world Y from reset to termination."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--seeds", type=int, nargs="+", help="Require the exact set of reset seeds")
    parser.add_argument("--num-envs", type=int, help="Require this many environments per seed")
    parser.add_argument("--json", action="store_true", help="Print full-precision results as JSON")
    args = parser.parse_args()
    reports = {}
    for task in args.tasks:
        path = args.runs / task / "audit" / "episodes.json"
        try:
            reports[task] = summarize(path, task, args.seeds, args.num_envs)
        except (ValueError, OSError) as error:
            parser.error(f"{path}: {error}")
    if args.json:
        print(json.dumps(reports, indent=2, allow_nan=False))
        return
    sections = [
        "# Paired policy interventions",
        "Changes are intervention minus nominal. Positive changes indicate greater forward travel or "
        "more frequent drawer success. The delay spans two control steps (33.33 ms at 60 Hz). "
        "Counts compare the primary outcome at each matched reset seed and environment.",
        f"Each pointwise 95% interval uses the 2.5th and 97.5th percentiles of {DRAWS:,} cluster "
        f"bootstrap draws (random seed {BOOTSTRAP_SEED}). The simulator can reuse startup materials "
        "across resets. We therefore resample environment IDs with replacement, retaining every "
        "reset seed and condition together. Intervals assume independent clusters and condition on "
        "the fixed reset seeds and one trained checkpoint per task. They exclude retraining variance. "
        "A constant observed contrast can give a zero-width interval even if unseen outcomes are possible.",
    ]
    print("\n\n".join(sections + [task_report(r) for r in reports.values()]))


if __name__ == "__main__":
    main()
