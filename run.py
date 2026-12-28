"""Train or evaluate a single robot using the Isaac Sim PhysX backend."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from experiments import TASKS
from sim_compat import separate_cabinet_views


def positive(s):
    value = int(s)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--num-envs", type=positive)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--watch-steps", type=positive, help="Limit the number of live control steps")
    p.add_argument("--out", type=Path)
    p.add_argument("--no-replay", action="store_true", help="Skip link pose capture during evaluation")
    p.add_argument("--audit-seeds", type=int, nargs="+", default=[2027, 2028, 2029])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--iterations", type=positive, help="Default: full reference interaction budget")
    mode.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="Compare a local checkpoint to initialization")
    mode.add_argument("--watch", type=Path, metavar="CHECKPOINT", help="Show one local policy in the Kit viewer")
    mode.add_argument("--audit", type=Path, metavar="CHECKPOINT", help="Test paired control interventions")
    args = p.parse_args(argv)
    checkpoint = args.evaluate or args.watch or args.audit
    if checkpoint and not checkpoint.is_file():
        p.error("checkpoint does not exist")
    if args.watch and args.num_envs not in (None, 1):
        p.error("--watch follows a single robot")
    if args.watch_steps and not args.watch:
        p.error("--watch-steps requires --watch")
    args.num_envs = args.num_envs or (1 if args.watch else 256 if checkpoint else 4096)
    if args.audit and (len(set(args.audit_seeds)) != len(args.audit_seeds) or
                       min(args.audit_seeds) < 0 or args.seed in args.audit_seeds):
        p.error("audit reset seeds must be distinct, non-negative and separate from training")
    if args.seed == args.eval_seed or min(args.seed, args.eval_seed) < 0:
        p.error("use distinct non-negative seeds for training and evaluation")
    return args


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def watch(env, runner, args):
    """Play the trained policy in real time, keeping the walker in view."""
    import torch

    runner.load(str(args.watch), map_location=env.device)
    policy = runner.get_inference_policy()
    sim = env.unwrapped.sim
    with torch.inference_mode():
        env.seed(args.eval_seed)
        obs, _ = env.reset()
        if args.task == "franka":
            sim.set_camera_view((-0.48, -1.35, 1.18), (0.42, 0.0, 0.52))
        print("Starting the Isaac Sim viewer", flush=True)
        for i in range(args.watch_steps or 3 * env.max_episode_length):
            if not sim.is_running():
                break
            start = time.perf_counter()
            obs, _, _, _ = env.step(policy(obs))
            if args.task != "franka":
                x, y, z = env.unwrapped.torso_position[0].tolist()
                sim.set_camera_view((x + 1.6, y - 3.2, z + 1.0), (x, y, z * 0.75))
            time.sleep(max(0.0, env.unwrapped.step_dt - (time.perf_counter() - start)))
        else:
            print(f"Completed {i + 1} live control steps", flush=True)


def main():
    args = parse_args()
    spec = TASKS[args.task]
    steps = args.iterations or spec.iterations(args.num_envs)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.out or Path("runs") / args.task / stamp).resolve()
    if not args.watch:
        output.mkdir(exist_ok=False, parents=True)
    if "ISAACSIM_ASSET_ROOT" not in os.environ and Path("assets/Isaac").is_dir():
        os.environ["ISAACSIM_ASSET_ROOT"] = Path("assets").resolve().as_posix()

    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg, agent = resolve_task_config(
        spec.gym_id, "rsl_rl_cfg_entry_point", overrides=["physics=isaacsim_physx"]
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    spec.configure(agent)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = agent.device = "cuda:0"
    cfg.seed = agent.seed = args.seed
    if not args.watch:
        cfg.log_dir = str(output)
    agent.max_iterations = steps
    sim_version = Path(os.environ.get("ISAAC_PATH", ".")) / "VERSION"
    meta = {
        "task": args.task, "gym_id": spec.gym_id, "seed": args.seed, "num_envs": args.num_envs,
        "physics": "isaacsim_physx", "physics_dt": cfg.sim.dt, "decimation": cfg.decimation,
        "episode_seconds": cfg.episode_length_s, "started_utc": stamp,
        "sim": sim_version.read_text().strip() if sim_version.is_file() else "unknown",
        "packages": {p: version(p) for p in ("isaaclab", "rsl-rl-lib", "torch", "warp-lang")},
        "gpu": torch.cuda.get_device_name(0), "horizon": spec.horizon,
        "hidden": spec.hidden, "epochs": spec.epochs, "minibatches": spec.batches,
        "minibatch_size": args.num_envs * spec.horizon // spec.batches, "target_kl": spec.kl,
    }
    launch = {"headless": not args.watch, "device": "cuda:0"}
    if args.watch:
        launch["visualizer"] = ["kit"]
    else:
        print(f"Output: {output}", flush=True)
    with launch_simulation(cfg, launch):
        compat = args.task == "franka" and meta["sim"].startswith("6.0.")
        with separate_cabinet_views() if compat else nullcontext():
            env = RslRlVecEnvWrapper(gym.make(spec.gym_id, cfg=cfg), clip_actions=agent.clip_actions)
        try:
            testing = args.evaluate or args.watch or args.audit
            runner = create_rsl_rl_runner(env, agent, log_dir=None if testing else str(output))
            if args.watch:
                watch(env, runner, args)
            elif args.audit:
                from interventions import audit
                runner.load(str(args.audit), map_location=agent.device)
                audit(env, runner.get_inference_policy(), args, output, meta)
            elif args.evaluate:
                from evaluation import evaluate
                from trajectory import Recorder
                meta["checkpoint"] = args.evaluate.name
                meta["checkpoint_sha256"] = fingerprint(args.evaluate)
                for label in ("initial", "trained"):
                    if label == "trained":
                        runner.load(str(args.evaluate), map_location=agent.device)
                    recorder = None if args.no_replay or label == "initial" else Recorder(env.unwrapped, args.task)
                    report = evaluate(env, runner.get_inference_policy(), args.task, args.eval_seed, recorder)
                    rows = report.pop("episodes_data")
                    write_json(output / (label + ".json"), rows)
                    if recorder is not None:
                        recorder.save(rows, output / "replay.json")
                    meta[label] = report
                    print(label, report, flush=True)
                write_json(output / "comparison.json", meta)
            else:
                meta.update(iterations=steps, transitions=steps * args.num_envs * spec.horizon)
                write_json(output / "config.json", meta)
                torch.cuda.synchronize()
                start = time.perf_counter()
                runner.learn(steps, init_at_random_ep_len=agent.init_at_random_ep_len)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                model = output / f"model_{steps - 1}.pt"
                if not model.is_file():
                    raise RuntimeError("Training finished without its expected final checkpoint")
                meta.update(train_seconds=elapsed, transitions_per_second=meta["transitions"] / elapsed,
                            checkpoint=model.name, checkpoint_sha256=fingerprint(model))
                write_json(output / "training.json", meta)
                print("Training completed", meta, flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
