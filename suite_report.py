"""Summarize verified frozen-policy audits, with training seed as the replicate."""

import argparse
from pathlib import Path

import numpy as np

import verify_suite as checks
from franka_ppo import RESETS
from suite import EARLY_INDEX, SEEDS, TASKS
from verify import read, require


WALK = ("Forward (m)", "Survived (%)", "Absolute lateral (m)", "Return")
PULL = ("Held (%)", "Crossed (%)", "Final (cm)", "Peak (cm)", "Crossed by 13 s (%)", "At 13 s (cm)")
DRAWER = ("trained", "independent", "continue", "fast", "initial", "cut", "direct", "open", "delay")


def measures(row):
    if row["task"] == "franka":
        crossed = np.float32(row["prefix_peak_m"]) > np.float32(.30)
        return (100 * row["held_open"], 100 * row["success"], 100 * row["final_opening_m"],
                100 * row["peak_opening_m"], 100 * crossed, 100 * row["handoff_m"])
    return row["displacement_m"], 100 * row["success"], abs(row["lateral_m"]), row["return"]


def panel(root, task):
    """Align every condition on training seed, reset seed and environment ID."""
    drawer = task == "franka"
    resets = RESETS if drawer else checks.WALK_RESETS
    groups = DRAWER if drawer else checks.CONDITIONS
    records = {key: [] for key in groups}
    metadata = []
    for seed in SEEDS:
        folder = root / f"seed_{seed}" / task / "audit"
        metadata.append(read(folder / "audit.json"))
        blocks = {s: read(folder / f"reset_{s}.json") for s in resets}
        for key in groups:
            paired = []
            for reset in resets:
                rows = sorted(blocks[reset][key], key=lambda row: row["env_id"])
                require(len(rows) == checks.TEST_SIZE, "Incomplete reset block")
                for i, row in enumerate(rows):
                    require((row["seed"], row["env_id"]) == (reset, i), "Missing or duplicate episode")
                    paired.append(measures(row))
            records[key].append(paired)
    return {key: np.asarray(rows, dtype=float) for key, rows in records.items()}, metadata


def table(groups, metrics, contrast=False):
    """Each array has axes [training seed, matched episode, metric]."""
    first = "Difference" if contrast else "Condition"
    seeds = " | ".join(map(str, SEEDS))
    lines = [f"| {first} | Measure | {seeds} | Mean | SD | Range |",
             "|:---|:---|" + "---:|" * (len(SEEDS) + 3)]
    for key, values in groups.items():
        for metric, rows in zip(metrics, values.transpose(2, 0, 1), strict=True):
            means = rows.mean(axis=1)
            cells = [f"{x:z.2f}" for x in means]
            if metric.endswith("(%)"):
                if contrast:
                    metric = metric.replace("(%)", "(pp)")
                else:
                    cells = [f"{x} ({np.count_nonzero(group)}/{len(group)})"
                             for x, group in zip(cells, rows, strict=True)]
            stats = (f"{means.mean():z.2f} | {means.std(ddof=1):.2f} | "
                     f"{means.min():z.2f} to {means.max():z.2f}")
            lines.append(f"| {key} | {metric} | {' | '.join(cells)} | {stats} |")
    return "\n".join(lines)


def budget_comparison(early, final):
    """Check recorded reset state before comparing episodes across checkpoints."""
    def signatures(headers):
        return {(h["seed"], c["seed"], c["condition"]): c["reset_sha256"]
                for h in headers for c in h["reset_checks"] if c["condition"] != "repeat"}

    before, after = signatures(early[1]), signatures(final[1])
    require(before.keys() == after.keys(), "Different reset schedules across budgets")
    failed = sorted(k for k in before if before[k] != after[k])
    if failed:
        keys = ", ".join(f"{s}/{r}/{c}" for s, r, c in failed)
        note = (f"**Reset mismatch** in {len(failed)} of {len(before)} condition blocks "
                f"(training seed/reset seed/condition) — {keys}. "
                "The table subtracts condition means within each training seed. "
                "Episode-level matching across checkpoints is unconfirmed.")
    else:
        note = (f"Reset state hashes match in all {len(before)} condition blocks across checkpoints. "
                "Each difference pairs the same training seed, reset seed and environment ID.")
    changes = {}
    for key in checks.CONDITIONS:
        a, b = early[0][key], final[0][key]
        changes[key] = b.mean(axis=1, keepdims=True) - a.mean(axis=1, keepdims=True) if failed else b - a
    return note + "\n\n" + table(changes, WALK, True)


def walkers(title, data):
    groups, headers = data
    effects = {f"{key} - nominal": (rows - groups["nominal"])[:, :, :2]
               for key, rows in groups.items() if key != "nominal"}
    repeat = ", ".join(f"{h['seed']} ({h['repeat_check']['mean_abs_difference_m']:.2f} m, "
                       f"{h['repeat_check']['success_disagreements']}/{checks.TEST_SIZE})" for h in headers)
    return "\n\n".join((f"### {title}", table(groups, WALK), table(effects, WALK[:2], True),
                        f"Nominal repeat on reset {checks.WALK_RESETS[0]} by training seed "
                        f"(mean absolute distance difference, survival disagreements) — {repeat}."))


def drawer(data):
    groups, headers = data
    effects = {f"trained - {key}": (groups["trained"] - groups[key])[:, :, :4]
               for key in DRAWER[1:]}
    drift = np.abs(groups["trained"][:, :, -1] - groups["cut"][:, :, -1]) * 10
    details = ", ".join(f"{h['train_seed']} ({d.mean():.5g}, {d.max():.5g})"
                        for h, d in zip(headers, drift, strict=True))
    return "\n\n".join((table(groups, PULL), table(effects, PULL[:4], True),
                        "At 13 s, the absolute difference in drawer opening between trained and cut "
                        f"by training seed (mean, maximum in mm) was {details}."))


def report(root):
    checks.verify(root)
    early = panel(root, "humanoid/early")
    final = panel(root, "humanoid")
    return "\n\n".join((
        "# Frozen-policy evaluations in Isaac Lab",
        f"Each condition uses {checks.TEST_SIZE} environment IDs per reset and training seed. "
        "Seed columns report means over first episodes, including failures. Percentages include counts. "
        "Mean, sample SD and range describe equally weighted training seeds. "
        "Episodes sharing a trained policy or startup scene are repeated measurements. "
        "Differences use the order shown, with pp denoting percentage points.",
        "## Locomotion",
        f"Reset seeds {', '.join(map(str, checks.WALK_RESETS))}. Forward distance is signed torso displacement "
        "along X. Survival requires reaching 16 s without a fall. Delay shifts commands by two ticks "
        "(33.33 ms). Ablation masks foot wrench inputs. Repeated nominal trials measure simulation drift "
        "and are excluded from the primary estimates.",
        walkers(f"Ant after {TASKS['ant'].iterations(4096):,} updates", panel(root, "ant")),
        walkers(f"Humanoid after {EARLY_INDEX + 1:,} updates", early),
        walkers(f"Humanoid after {TASKS['humanoid'].iterations(4096):,} updates", final),
        "### Humanoid at full budget minus early checkpoint",
        budget_comparison(early, final),
        "## Franka",
        f"Reset seeds {', '.join(map(str, RESETS))}. Held means the top drawer stayed beyond 30 cm "
        "for the final 30 samples (0.5 s). Crossed counts any reading beyond 30 cm. "
        "The last two measures examine the end of the demonstrated interval at tick 780.",
        "Trained uses coordinated exploration. Independent changes the exploration coordinates and scales. "
        "Continue extends the last demonstrated joint velocity through the rest of the episode. "
        "Fast scales that velocity by 1.25, a multiplier selected in a development probe. "
        "Initial uses the demonstration and then holds the commanded pose. Cut disables learned motion after 13 s. "
        "Direct uses the native PPO recipe with the same simulation budget. Open fixes the finger targets open. "
        "Delay adds two command ticks. Contrasts pair reset seed and environment ID within each training seed. "
        "For controls without policy updates, seed columns describe repeated evaluations of the same rule.",
        drawer(panel(root, "franka")),
    )) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs/v2"))
    cli.add_argument("--out", type=Path, help="Also save the report to a new Markdown file")
    args = cli.parse_args()
    text = report(args.runs)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
