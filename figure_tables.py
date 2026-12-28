"""Export the underlying training and motion series for local plotting software."""

import argparse
import csv
import math
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments import TASKS
from verify import read, require


def training(folder):
    meta = read(folder / "training.json")
    log, = folder.glob("events.out.tfevents.*")
    events = EventAccumulator(str(log), size_guidance={"scalars": 0}).Reload()
    values = events.Scalars("Train/mean_reward")
    stride = meta["num_envs"] * meta["horizon"]
    require(len(values) == meta["iterations"] and stride * len(values) == meta["transitions"],
            "Training trace incomplete")
    yield ["transitions_million", "mean_return", "iteration_index", "transitions"]
    for step, row in enumerate(values):
        require(row.step == step and math.isfinite(row.value), "Missing update or non-finite return")
        yield [(step + 1) * stride / 1e6, row.value, step, (step + 1) * stride]


def motion(clip):
    drawer = clip["task"] == "franka"
    bodies = ([["cabinet", "drawer_handle_top"], ["cabinet", "drawer_handle_bottom"]] if drawer
              else [["robot", "torso"]])
    indices = [clip["links"].index(name) for name in bodies]
    first = clip["poses"][0]
    fields = ["top_travel_m", "bottom_travel_m"] if drawer else ["torso_x_m", "torso_y_m"]
    yield ["time_s", *fields]
    for step, frame in enumerate(clip["poses"]):
        values = ([first[i][0] - frame[i][0] for i in indices] if drawer else frame[indices[0]][:2])
        require(all(map(math.isfinite, values)), "Non-finite motion")
        yield [step * clip["sample_period"], *values]


def save(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for task in args.tasks:
        src = args.runs / task
        save(args.out / (task + "_training.csv"), training(src / "train"))
        for path in [src / "eval/replay.json", *sorted((src / "audit").glob("case_*.json")),
                     *sorted((src / "control").glob("*_case.json")), src / "negative/wrong_handle.json"]:
            if path.exists():
                save(args.out / f"{task}_{path.stem}.csv", motion(read(path)))


if __name__ == "__main__":
    main()
