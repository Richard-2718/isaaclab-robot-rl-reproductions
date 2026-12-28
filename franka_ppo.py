"""Train, audit or watch a demonstration-initialized, phase-conditioned PPO actor."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from importlib.metadata import version
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch

from experiments import TASKS
from interventions import EpisodeMetrics, trial, write
import pull_policy as pp
from run import fingerprint
from sim_compat import separate_cabinet_views
from trajectory import Recorder

TEST_SEED = 9060
RESETS = (9031, 9032, 9033)
CONTROLS = ("initial", "trained", "cut", "open", "delay", "continue", "fast")


def initialize(actor):
    """Project a synthetic IK demonstration through tick 780, without CEM offsets."""
    from drawer_search import KNOTS

    # Stop 93 ticks into the segment that starts at tick 687.
    demo = actor.center.new_zeros((781, 7))
    for a, b in zip(KNOTS, KNOTS[1:]):
        if a[0] >= 780:
            break
        ticks = torch.arange(a[0], min(780, b[0]) + 1, device=demo.device)
        t = (ticks - a[0]) / (b[0] - a[0])
        demo[ticks[:, None], [1, 3, 5, 6]] = torch.lerp(
            demo.new_tensor(a[1:]), demo.new_tensor(b[1:]), t[:, None])
    gripper = torch.where(torch.arange(780, device=demo.device) < 450, 1.0, -1.0)
    actor.center.copy_(pp.imitate_prefix(demo, gripper))


@torch.no_grad()
def rollout(env, actor, seed):
    raw = env.unwrapped
    env.seed(seed)
    obs, _ = env.reset()
    raw._compute_intermediate_values()
    obs["policy"] = raw._get_observations()["policy"]
    policy = pp.Controller(raw, actor, sample=True)
    metrics = EpisodeMetrics(raw, "franka")
    compute = raw._get_rewards

    def measure():
        reward = compute()
        metrics.update(reward)
        return reward

    travel = [obs["policy"][:, 18].clone()]
    with patch.object(raw, "_get_rewards", measure):
        for tick in range(1, 961):
            obs, _, _, _ = env.step(policy(obs))
            if tick in pp.BOUNDARIES:
                travel.append(metrics.final.clone())
    if metrics.active.any() or (metrics.steps != 960).any():
        raise RuntimeError("All rollouts must end at the 960th tick")
    x, mu, z = (torch.stack(entries) for entries in zip(*policy.samples, strict=True))
    batch = pp.Batch(x, mu, z, torch.stack(travel))
    summary = dict(reset=seed, peak_m=float(metrics.peak.mean()), final_m=float(metrics.final.mean()),
                   handoff_m=float(policy.handoff.mean()), successes=int((metrics.peak > 0.30).sum()),
                   held=int((metrics.streak >= 30).sum()), native_return=float(metrics.sums.mean()))
    return batch, summary


def save(actor, path, seed, rounds):
    torch.save(dict(actor=actor.state_dict(), spec=pp.specification(actor.independent), seed=seed, rounds=rounds), path)
    return fingerprint(path)


def load(path, device):
    data = torch.load(path, map_location=device, weights_only=True)
    independent = data["spec"] == pp.specification(True)
    if data["spec"] != pp.specification(independent):
        raise ValueError("Incompatible actor specification")
    actor = pp.Actor(independent=independent).to(device)
    actor.load_state_dict(data["actor"], strict=True)
    if not all(torch.isfinite(t).all() for t in actor.state_dict().values()):
        raise ValueError("Non-finite parameters")
    return actor.eval(), data["seed"], data["rounds"]


def train(env, args, meta):
    actor = pp.Actor(independent=args.independent).to(env.device)
    initialize(actor)
    optimizer = torch.optim.Adam(actor.parameters(), lr=pp.LR, eps=1e-6)
    start = time.perf_counter()
    initial = save(actor, args.out / "initial.pt", args.seed, 0)
    history = []
    for i in range(args.rounds):
        batch, row = rollout(env, actor, 10000 + 1000 * args.seed + i)
        row.update(pp.optimize(actor, optimizer, batch), update=i + 1)
        history.append(row)
        print("Round", row, flush=True)
        write(args.out / "progress.json", history)
    digest = save(actor, args.out / "policy.pt", args.seed, args.rounds)
    meta.update(initial_sha256=initial, checkpoint_sha256=digest, rounds=args.rounds,
                specification=pp.specification(actor.independent), transitions=args.rounds * env.num_envs * 960,
                decisions=args.rounds * env.num_envs * pp.COUNT, train_seconds=time.perf_counter()-start,
                clip=pp.CLIP, target_kl=pp.TARGET_KL, epochs=pp.EPOCHS, minibatches=pp.MINIBATCHES,
                lr=pp.LR, progress_sha256=fingerprint(args.out / "progress.json"))
    write(args.out / "training.json", meta)


def direct_policy(env, path):
    """Load the native, equally budgeted PPO comparison into the same test scene."""
    from isaaclab_tasks.utils import resolve_task_config
    from isaaclab_rl.rsl_rl import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    _, cfg = resolve_task_config(TASKS["franka"].gym_id, "rsl_rl_cfg_entry_point",
                                 overrides=["physics=isaacsim_physx"])
    cfg = handle_deprecated_rsl_rl_cfg(cfg, check_rsl_rl_version())
    TASKS["franka"].configure(cfg)
    cfg.device = "cuda:0"
    runner = create_rsl_rl_runner(env, cfg, log_dir=None)
    runner.load(str(path), map_location=cfg.device)
    infer = runner.get_inference_policy()

    def policy(obs):
        if policy.tick == 780:
            policy.handoff = obs["policy"][:, 18].clone()
        policy.tick += 1
        action = infer(obs)
        if cfg.clip_actions is not None:
            action = action.clamp(-cfg.clip_actions, cfg.clip_actions)
        return action

    return policy


class BoundaryProbe:
    """Record the physical state just before the first unobserved action."""

    def __init__(self, raw, policy, recorder):
        self.raw = raw
        self.policy = policy
        self.recorder = recorder

    def sample(self, tick):
        if self.recorder:
            self.recorder.sample(tick)
        if tick == 780:
            self.peak = self.raw._best_drawer_pos.clone()
            if isinstance(self.policy, pp.Controller):
                self.state = torch.cat([self.raw._get_observations()["policy"], self.policy.goal,
                                        self.raw._arm_action.processed_actions], dim=1).cpu()


def extrapolate(initial, factor=1.0):
    """Zero training updates. Maintain the last demonstrated joint velocities."""
    baseline = pp.Actor(independent=True).to(initial.center.device)
    baseline.center.copy_(initial.center)
    baseline.center[pp.START:] = initial.center[pp.START - 1]
    baseline.center[pp.START:, :7] *= factor
    return baseline.eval()


def training_record(path):
    record = json.loads(path.with_name("training.json").read_text(encoding="utf-8"))
    if record["checkpoint_sha256"] != fingerprint(path):
        raise ValueError("Training and evaluation checkpoints differ")
    return record


@torch.inference_mode()
def audit(env, args, meta):
    actor, seed, rounds = load(args.audit, env.device)
    init_path = args.audit.with_name("initial.pt")
    initial, init_seed, n = load(init_path, env.device)
    record = training_record(args.audit)
    if (record["initial_sha256"] != fingerprint(init_path) or record["seed"] != seed
            or record["rounds"] != rounds or record["transitions"] != record["num_envs"] * rounds * 960):
        raise ValueError("Invalid initialization or budget")
    if (seed != init_seed or n or not rounds or initial.weight.any()
            or not torch.equal(initial.center, actor.center) or not torch.equal(initial.scale, actor.scale)):
        raise ValueError("Incompatible control or final policy")
    checks = []
    constant = extrapolate(initial)
    faster = extrapolate(initial, 1.25)
    controls = CONTROLS
    if args.direct:
        baseline = training_record(args.direct)
        if (baseline["seed"] != seed or baseline["task"] != "franka"
                or baseline["transitions"] != record["transitions"]):
            raise ValueError("Unmatched direct PPO run")
        direct = direct_policy(env, args.direct)
        meta.update(direct_sha256=fingerprint(args.direct))
        other_path = args.audit.parent.parent / "independent" / "policy.pt"
        other = training_record(other_path)
        uncoupled, other_seed, count = load(other_path, env.device)
        if (other_seed != seed or not uncoupled.independent or actor.independent or count != rounds
                or other["transitions"] != record["transitions"]
                or not torch.equal(uncoupled.center, actor.center)):
            raise ValueError("Unmatched independent exploration control")
        meta.update(independent_sha256=fingerprint(other_path))
        controls += ("direct", "independent")
    boundary_checks = []
    for i, reset in enumerate(RESETS):
        signature = None
        order = controls[i:] + controls[:i]
        out = {}
        boundaries = {}
        for key in order:
            treatment = {"open": "ablation", "delay": "delay"}.get(key, "nominal")
            if key == "direct":
                policy = direct
                policy.tick = 0
            elif key == "independent":
                policy = pp.Controller(env.unwrapped, uncoupled)
            elif key in ("continue", "fast"):
                policy = pp.Controller(env.unwrapped, constant if key == "continue" else faster)
            else:
                policy = pp.Controller(env.unwrapped, initial if key == "initial" else actor, cut=key == "cut")
            recorder = Recorder(env.unwrapped, "franka") if i == 0 and seed == 42 else None
            probe = BoundaryProbe(env.unwrapped, policy, recorder)
            rows, observed, err = trial(env, policy, "franka", reset, treatment, signature, probe)
            if key in ("trained", "cut"):
                boundaries[key] = probe.state
            if signature is None:
                signature = observed
            for row, pos, peak in zip(rows, policy.handoff.tolist(), probe.peak.tolist(), strict=True):
                row.update(controller=key, handoff_m=pos, prefix_peak_m=peak, train_seed=seed)
            if recorder:
                recorder.save(rows, args.out / f"{key}_case.json", example=0)
            checks.append(dict(reset=reset, controller=key, max_error=err,
                               sha256=hashlib.sha256(observed.numpy().tobytes()).hexdigest()))
            print("Evaluation", seed, reset, key, sum(r["success"] for r in rows), "/", len(rows),
                  "held", sum(r["held_open"] for r in rows), flush=True)
            out[key] = rows
        diff = (boundaries["trained"] - boundaries["cut"]).abs()
        boundary_checks.append(dict(reset=reset, max_state_delta=float(diff.max()),
                                    max_drawer_delta_m=float(diff[:, 18].max()),
                                    mean_drawer_delta_m=float(diff[:, 18].mean())))
        write(args.out / f"reset_{reset}.json", out)
    meta.update(boundary_checks=boundary_checks)
    meta.update(train_seed=seed, rounds=rounds, reset_checks=checks, resets=RESETS,
                initial_sha256=fingerprint(init_path), checkpoint_sha256=fingerprint(args.audit))
    write(args.out / "audit.json", meta)


@torch.inference_mode()
def watch(env, path, steps):
    actor, _, _ = load(path, env.device)
    sim = env.unwrapped.sim
    sim.set_camera_view((-0.48, -1.35, 1.18), (0.42, 0, 0.52))
    for tick in range(steps):
        if not sim.is_running():
            break
        if tick % 960 == 0:
            policy = pp.Controller(env.unwrapped, actor)
            env.seed(RESETS[(tick // 960) % len(RESETS)])
            obs, _ = env.reset()
            env.unwrapped._compute_intermediate_values()
            obs["policy"] = env.unwrapped._get_observations()["policy"]
        start = time.perf_counter()
        obs, _, _, _ = env.step(policy(obs))
        time.sleep(max(0.0, 1/60 - (time.perf_counter() - start)))
    else:
        print(f"Completed {steps} live control steps", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--num-envs", type=int)
    cli.add_argument("--rounds", type=int, default=24)
    cli.add_argument("--direct", type=Path, help="Include matched direct and sibling independent PPO controls")
    cli.add_argument("--independent", action="store_true", help="Train with independent exploration at each joint")
    cli.add_argument("--watch-steps", type=int, default=2880)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--audit", type=Path)
    mode.add_argument("--watch", type=Path)
    args = cli.parse_args()
    testing = args.watch or args.audit
    if testing and args.independent:
        cli.error("The saved policy already specifies its action coordinates")
    count = args.num_envs if args.num_envs is not None else 256
    if args.direct and (not args.audit or not args.direct.is_file()):
        cli.error("Use --direct with --audit and an existing checkpoint")
    if count < 4 or count % 4 or not 0 <= args.seed < 9000 or not 1 <= args.rounds <= 999:
        cli.error("Use a positive multiple of four environments, seed 0..8999 and 1..999 rounds")
    if testing and not testing.is_file():
        cli.error("Missing checkpoint")
    if not args.watch:
        if not args.out:
            cli.error("Set a fresh --out directory")
        args.out.mkdir(exist_ok=False, parents=True)
    if "ISAACSIM_ASSET_ROOT" not in os.environ and Path("assets/Isaac").is_dir():
        os.environ["ISAACSIM_ASSET_ROOT"] = Path("assets").resolve().as_posix()
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    key = TASKS["franka"].gym_id
    cfg, _ = resolve_task_config(key, "rsl_rl_cfg_entry_point", overrides=["physics=isaacsim_physx"])
    cfg.scene.num_envs = 1 if args.watch else count
    cfg.sim.device = "cuda:0"
    cfg.seed = TEST_SEED if testing else args.seed
    sim = Path(os.environ.get("ISAAC_PATH", ".")) / "VERSION"
    meta = dict(task="franka", gym_id=key, seed=cfg.seed, num_envs=cfg.scene.num_envs,
                sim=sim.read_text().strip() if sim.is_file() else "unknown",
                packages={p: version(p) for p in ("isaaclab", "rsl-rl-lib", "torch", "warp-lang")},
                started_utc=datetime.now(timezone.utc).isoformat())
    launch = {"headless": not args.watch, "device": "cuda:0"}
    if args.watch:
        launch["visualizer"] = ["kit"]
    else:
        cfg.log_dir = str(args.out.resolve())
    with launch_simulation(cfg, launch):
        with separate_cabinet_views() if meta["sim"].startswith("6.0.") else nullcontext():
            env = RslRlVecEnvWrapper(gym.make(key, cfg=cfg))
        try:
            if args.audit:
                audit(env, args, meta)
            elif args.watch:
                watch(env, args.watch, args.watch_steps)
            else:
                train(env, args, meta)
        finally:
            env.close()


if __name__ == "__main__":
    main()
