"""Search a low-dimensional, phase-conditioned feedback policy for the same drawer."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean, median
import time

import torch

from experiments import TASKS
from sim_compat import separate_cabinet_views

# Approximate planar inverse kinematics in radians for Panda joints 2, 4 and 6.
# Each knot gives a control tick, the three joint angles and the wrist roll.
KNOTS = (
    (0, -1.10, -2.810, 3.037, 0.741),
    (319, -1.032, -2.439, 2.658, -0.7854),
    (427, -0.771, -2.392, 3.000, -0.7854),
    (486, -0.771, -2.392, 3.000, -0.7854),
    (591, -0.986, -2.434, 2.718, -0.7854),
    (687, -1.139, -2.372, 2.329, -0.7854),
    (814, -1.240, -2.198, 1.799, -0.7854),
    (934, -1.201, -1.928, 1.248, -0.7854),
    (960, -1.201, -1.928, 1.248, -0.7854),
)
SIGMA = (0.032, 0.024, 0.040, 0.034, 0.030, 0.045, 0.055, 0.042, 0.055, 10.0)
FIT_SEED = 42
TEST_SEED = 9060

# The lower handle sits 129.25 mm below the intended target. This deliberately
# misdirected controller checks if a visually plausible reach can fool the metric.
LOWER_KNOTS = (
    KNOTS[0],
    (319, -1.146, -2.821, 2.926, -0.7854),
    (427, -0.763, -2.719, 3.335, -0.7854),
    (486, -0.763, -2.719, 3.335, -0.7854),
    (591, -1.077, -2.807, 3.000, -0.7854),
    (687, -1.337, -2.783, 2.543, -0.7854),
    (814, -1.532, -2.641, 1.950, -0.7854),
    (934, -1.534, -2.408, 1.395, -0.7854),
    (960, -1.534, -2.408, 1.395, -0.7854),
)


def controller_spec():
    """Bind fitted offsets to the exact joint trajectory and command convention."""
    return {"version": 1, "task": TASKS["franka"].gym_id, "control_hz": 60,
            "knots": [list(k) for k in KNOTS], "tracking_gain": 2.0, "ema_alpha": 0.01,
            "close_tick": 450, "close_bounds": [402, 480]}


def trajectory(params, knots=KNOTS):
    """Interpolate grasp, extraction and final posture offsets each over three joints."""
    device = params.device
    knots = params.new_tensor(knots)
    ticks = torch.arange(961, device=device)
    k = torch.searchsorted(knots[:, 0].contiguous(), ticks).clamp_min(1)
    f = ((ticks - knots[k - 1, 0]) / (knots[k, 0] - knots[k - 1, 0]))[:, None, None]
    q = params.new_zeros((len(knots), len(params), 7))
    q[:, :, [1, 3, 5, 6]] = knots[:, None, 1:]
    q[2:4, :, 1:6:2] += params[None, :, :3]
    q[4:6, :, 1:6:2] += params[None, :, 3:6]
    q[6:, :, 1:6:2] += params[None, :, 6:9]
    return torch.lerp(q[k - 1], q[k], f)


class Feedback:
    def __init__(self, raw, params, knots=KNOTS):
        if raw.max_episode_length != 960 or abs(raw.step_dt - 1 / 60) > 1e-7:
            raise ValueError("Expected 960 control steps at 60 Hz")
        self.ref = trajectory(params, knots)
        spec = controller_spec()
        self.gain = spec["tracking_gain"]
        self.inv_alpha = 1 / spec["ema_alpha"]
        self.close = (spec["close_tick"] + params[:, 9]).round().clamp(*spec["close_bounds"])
        limits = raw._robot.data.soft_joint_pos_limits.torch[:, raw.arm_joint_ids]
        self.default = raw._robot.data.default_joint_pos.torch[:, raw.arm_joint_ids]
        self.mid = limits.mean(-1)
        self.half = (limits[:, :, 1] - limits[:, :, 0]) / 2
        self.tick = 0

    def __call__(self, obs):
        t = self.tick
        self.tick += 1
        q = obs["policy"][:, :7] + self.default
        goal = self.ref[t]
        # Invert the nominal EMA filter and correct observed tracking error.
        target = goal + self.inv_alpha * (self.ref[t + 1] - goal) + self.gain * (goal - q)
        command = ((target - self.mid) / self.half).clamp(-1, 1)
        grip = torch.where(t >= self.close, -1.0, 1.0)
        return torch.cat([command, grip[:, None]], dim=1)


@torch.inference_mode()
def search(env, args):
    from trajectory import Recorder
    from interventions import trial, write

    n = env.num_envs
    rng = torch.Generator(device=env.device).manual_seed(183)
    scales = torch.tensor(SIGMA, device=env.device)
    center = torch.zeros_like(scales)
    spread = scales.clone()
    history = []
    for gen in range(args.generations):
        params = center + spread * torch.randn(n, len(center), generator=rng, device=env.device)
        params[0] = center
        recorder = Recorder(env.unwrapped, "franka") if gen == 0 else None
        rows, _, _ = trial(env, Feedback(env.unwrapped, params), "franka", 880 + gen, "nominal", None, recorder)
        scores = torch.tensor([r["peak_opening_m"] + 0.25 * r["final_opening_m"] -
                               0.5 * r["min_handle_distance_m"] for r in rows], device=env.device)
        ids = scores.topk(max(4, n // 10)).indices
        elite = params[ids]
        center = center.lerp(elite.mean(0), 0.8)
        spread = spread.lerp(elite.std(0, correction=0), 0.75).maximum(0.08 * scales)
        if recorder:
            recorder.save(rows, args.out / "prior_case.json", example=0)
            recorder.save(rows, args.out / "best_case.json", example=int(ids[0]))
        write(args.out / f"generation_{gen}.json", {"rows": rows, "params": params.tolist()})
        result = dict(generation=gen, successes=sum(r["success"] for r in rows),
                      mean_peak=sum(r["peak_opening_m"] for r in rows)/n,
                      center_peak=rows[0]["peak_opening_m"], best_peak=rows[int(ids[0])]["peak_opening_m"],
                      center=center.tolist(), spread=spread.tolist())
        history.append(result)
        print("Search", gen, result["successes"], result["mean_peak"], result["center_peak"],
              result["best_peak"], flush=True)
        write(args.out / "progress.json", history)
    write(args.out / "policy.json", {"controller": controller_spec(), "params": center.tolist(),
                                     "generations": args.generations,
                                     "population": n, "startup_seed": FIT_SEED})


@torch.inference_mode()
def wrong_handle(env, out):
    """Recreate the initial pilot's off-target motion for environment zero."""
    from interventions import trial
    from trajectory import Recorder

    recorder = Recorder(env.unwrapped, "franka")
    policy = Feedback(env.unwrapped, torch.zeros(env.num_envs, len(SIGMA), device=env.device), LOWER_KNOTS)
    batch, _, _ = trial(env, policy, "franka", 880, "nominal", None, recorder)
    recorder.save(batch, out / "wrong_handle.json", example=0)


def parameters(path, env):
    model = json.loads(path.read_text(encoding="utf-8"))
    if model.get("controller") != controller_spec():
        raise ValueError("The saved controller specification differs from the current trajectory or decoder")
    values = model["params"]
    params = torch.tensor(values, dtype=torch.float32, device=env.device)
    if list(params.shape) != [len(SIGMA)] or not torch.isfinite(params).all():
        raise ValueError("Expected ten finite search parameters")
    return params[None].expand(env.num_envs, -1)


@torch.inference_mode()
def compare(env, args):
    from interventions import trial, write
    from trajectory import Recorder

    params = parameters(args.test, env)
    labels = ("prior", "fitted", "open")
    groups = {key: [] for key in labels}
    checks = []
    for i, seed in enumerate((9031, 9032, 9033)):
        reference = None
        recorders = {}
        for label in labels[i:] + labels[:i]:
            dec = Feedback(env.unwrapped, params if label != "prior" else torch.zeros_like(params))
            recorder = Recorder(env.unwrapped, "franka") if i == 0 else None
            treatment = "ablation" if label == "open" else "nominal"
            rows, signature, delta = trial(env, dec, "franka", seed, treatment, reference, recorder)
            if reference is None:
                reference = signature
            for row in rows:
                row["controller"] = label
            checks.append(dict(seed=seed, controller=label, max_abs_error=delta,
                               sha256=hashlib.sha256(signature.numpy().tobytes()).hexdigest()))
            if recorder:
                recorders[label] = recorder
            groups[label].extend(rows)
            write(args.out / f"{label}_{seed}.json", rows)
            print("Evaluation", seed, label, sum(r["success"] for r in rows), "/", len(rows), flush=True)
        if recorders:
            pool = groups["fitted"][:recorders["fitted"].count]
            middle = median(r["return"] for r in pool)
            index = min(range(len(pool)), key=lambda j: abs(pool[j]["return"] - middle))
            for label, source in recorders.items():
                source.save(groups[label], args.out / (label + "_case.json"), example=index)
            del source

    summary = {}
    for key, records in groups.items():
        summary[key] = dict(
            episodes=len(records), successes=sum(r["success"] for r in records),
            held=sum(r["held_open"] for r in records),
            peak_m=fmean(r["peak_opening_m"] for r in records),
            final_m=fmean(r["final_opening_m"] for r in records),
        )
    write(args.out / "comparison.json", dict(summary=summary, reset_checks=checks, startup_seed=TEST_SEED,
          policy_sha256=hashlib.sha256(args.test.read_bytes()).hexdigest()))
    print(summary, flush=True)


@torch.inference_mode()
def watch(env, path):
    sim = env.unwrapped.sim
    params = parameters(path, env)
    sim.set_camera_view((-0.46, -1.85, 1.18), (0.44, 0.0, 0.51))
    for seed in (9031, 9032, 9033):
        env.seed(seed)
        obs, _ = env.reset()
        policy = Feedback(env.unwrapped, params)
        for _ in range(env.max_episode_length):
            if not sim.is_running():
                return
            start = time.perf_counter()
            obs, _, _, _ = env.step(policy(obs))
            time.sleep(max(0.0, env.unwrapped.step_dt - (time.perf_counter() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--population", type=int, default=256)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", type=Path, help="Compare fitted center to the prior and a forced-open gripper")
    mode.add_argument("--watch", type=Path, help="Run a fitted policy in the Isaac Sim viewer")
    mode.add_argument("--wrong-handle", action="store_true", help="Recreate the off-target grasp example")
    args = parser.parse_args()
    if not 40 <= args.population <= 256 or not 1 <= args.generations <= 100:
        parser.error("Use 40 to 256 candidates and 1 to 100 generations")
    if args.test or args.watch:
        if not (args.test or args.watch).is_file():
            parser.error("Missing policy JSON")
    if not args.watch:
        if not args.out:
            parser.error("Set an unused --out directory")
        args.out.mkdir(exist_ok=False, parents=True)
    if "ISAACSIM_ASSET_ROOT" not in os.environ and Path("assets/Isaac").is_dir():
        os.environ["ISAACSIM_ASSET_ROOT"] = Path("assets").resolve().as_posix()

    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    key = TASKS["franka"].gym_id
    cfg, _ = resolve_task_config(key, "rsl_rl_cfg_entry_point", overrides=["physics=isaacsim_physx"])
    cfg.scene.num_envs = 1 if args.watch else 192 if args.wrong_handle else args.population
    cfg.sim.device = "cuda:0"
    if not args.watch:
        cfg.log_dir = str(args.out.resolve())
    cfg.seed = TEST_SEED if args.test or args.watch else FIT_SEED
    sim = Path(os.environ.get("ISAAC_PATH", ".")) / "VERSION"
    compat = sim.is_file() and sim.read_text().startswith("6.0.")
    launch = {"headless": not args.watch, "device": "cuda:0"}
    if args.watch:
        launch["visualizer"] = ["kit"]
    with launch_simulation(cfg, launch):
        with separate_cabinet_views() if compat else nullcontext():
            env = RslRlVecEnvWrapper(gym.make(key, cfg=cfg))
        try:
            if args.test:
                compare(env, args)
            elif args.watch:
                watch(env, args.watch)
            elif args.wrong_handle:
                wrong_handle(env, args.out)
            else:
                search(env, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()

