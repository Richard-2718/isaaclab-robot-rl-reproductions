"""Describe paired locomotion changes by the two observed survival outcomes."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from statistics_report import CONDITIONS, WALK, pair_rows


WALKERS = ("ant", "humanoid")
FORWARD = WALK.index("Forward displacement (m)")
LATERAL = WALK.index("Absolute lateral displacement (m)")
FALL = WALK.index("Falls (%)")
LABELS = {"delay": "Two-step delay", "ablation": "Foot wrench input zeroed"}


def contrast(nominal, changed):
    """Partition a signed mean change without dropping falls from the denominator."""
    n = len(nominal)
    first, second = nominal[:, FALL] == 0, changed[:, FALL] == 0
    delta = changed[:, FORWARD] - nominal[:, FORWARD]
    both = first & second

    def survivor_means(batch):
        if not both.any():
            return {"forward_m": None, "abs_lateral_m": None}
        return {"forward_m": float(batch[both, FORWARD].mean()),
                "abs_lateral_m": float(batch[both, LATERAL].mean())}

    strata = {}
    for key, mask in (("survive_survive", both), ("survive_fall", first & ~second),
                      ("fall_survive", ~first & second), ("fall_fall", ~first & ~second)):
        subset = delta[mask]
        strata[key] = {
            "count": len(subset),
            "mean_change_m": float(subset.mean()) if len(subset) else None,
            "contribution_m": float(subset.sum() / n),
        }
    change = float(delta.mean())
    total = math.fsum(s["contribution_m"] for s in strata.values())
    if sum(s["count"] for s in strata.values()) != n or not math.isclose(total, change, abs_tol=1e-10):
        raise ValueError("Survival strata do not recover the full paired contrast")
    return {
        "mean_change_m": change,
        "strata": strata,
        "paired_survivors": {
            "count": strata["survive_survive"]["count"],
            "nominal": survivor_means(nominal),
            "intervention": survivor_means(changed),
        },
    }


def decompose(rows, task, seeds=None, num_envs=None):
    """Match on reset seed and environment ID before comparing either intervention."""
    if task not in WALKERS:
        raise ValueError("Expected ant or humanoid episodes")
    groups = pair_rows(rows, task, seeds, num_envs)
    for row in rows:
        fell, timeout = row.get("terminated"), row.get("truncated")
        if (type(fell) is not bool or timeout is not (row["steps"] == 960)
                or not (fell or timeout) or row["success"] != (timeout and not fell)):
            raise ValueError("Inconsistent locomotion termination flags")
    data = np.concatenate(list(groups.values()))
    base = data[:, CONDITIONS.index("nominal")]
    return {
        "task": task, "reset_seeds": list(groups), "clusters": len(base) // len(groups), "pairs": len(base),
        "contrasts": {key: contrast(base, data[:, CONDITIONS.index(key)]) for key in LABELS},
    }


def summarize(path, task):
    """Check expected reset batches against audit.json when available."""
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    metadata = path.with_name("audit.json")
    if metadata.is_file():
        audit = json.loads(metadata.read_text(encoding="utf-8-sig"))
        if audit["task"] != task:
            raise ValueError("Task mismatch in audit.json")
        return decompose(rows, task, audit["reset_seeds"], audit["num_envs"])
    return decompose(rows, task)


def markdown(result):
    lines = [
        f"## {result['task'].title()}",
        "",
        f"{result['pairs']} pairs per comparison across {result['clusters']} environments "
        f"and {len(result['reset_seeds'])} reset seeds.",
        "",
        "| Intervention | Nominal / intervention | Pairs | Mean change (m) | Contribution (m) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for key, record in result["contrasts"].items():
        for group, row in record["strata"].items():
            value = row["mean_change_m"]
            display = "n/a" if value is None else f"{value:+.3f}"
            lines.append(f"| {LABELS[key]} | {group.replace('_', ' / ')} | {row['count']} | "
                         f"{display} | {row['contribution_m']:+.3f} |")
        total = record["mean_change_m"]
        lines.append(f"| {LABELS[key]} | **All** | {result['pairs']} | {total:+.3f} | {total:+.3f} |")
    lines += [
        "",
        "### Pairs that survived both episodes",
        "",
        "| Intervention | Pairs | Nominal forward (m) | Changed forward (m) "
        "| Nominal absolute lateral (m) | Changed absolute lateral (m) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, record in result["contrasts"].items():
        matched = record["paired_survivors"]
        values = [matched[policy][field] for field in ("forward_m", "abs_lateral_m")
                  for policy in ("nominal", "intervention")]
        cells = " | ".join("n/a" if x is None else f"{x:.2f}" for x in values)
        lines.append(f"| {LABELS[key]} | {matched['count']} | {cells} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--tasks", choices=WALKERS, nargs="+", default=WALKERS)
    parser.add_argument("--json", action="store_true", help="Print unrounded diagnostics as JSON")
    args = parser.parse_args()
    results = {}
    for task in args.tasks:
        path = args.runs / task / "audit" / "episodes.json"
        try:
            results[task] = summarize(path, task)
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"{path}: {error}")
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    print("# Forward displacement by survival outcome\n")
    print("Change is intervention minus nominal signed displacement along world X. "
          "Each contribution sums the paired changes in that group and divides by the full pair count. "
          "Contributions sum to the overall mean change before rounding. "
          "Lateral values are means of absolute endpoint displacements along world Y.\n")
    print("Groups use observed outcomes under each condition and can differ between comparisons. "
          "This is a descriptive breakdown for the evaluated checkpoints. "
          "It does not identify why the gait changed.\n")
    print("\n\n".join(markdown(report) for report in results.values()))


if __name__ == "__main__":
    main()
