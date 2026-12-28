"""Paired inference experiments for the Isaac Lab 3.0 Direct environments."""

from collections import deque
from contextlib import ExitStack
import hashlib
import json
import math
from unittest.mock import patch

import torch

from experiments import TASKS
from trajectory import Recorder


# Indices of incoming joint forces and moments, immediately before previous actions.
# The other observation components occupy 12 + 2 * number_of_joints coordinates.
WRENCH = {k: slice(*v.wrench) for k, v in TASKS.items() if v.wrench}
CONDITIONS = ("nominal", "delay", "ablation")


class CommandDelay:
    """Delay by two control intervals. Hold the first command until the queue fills."""

    def __init__(self):
        self.queue = deque()

    def __call__(self, command):
        if not self.queue:
            self.queue.extend([command.clone(), command.clone()])
        self.queue.append(command.clone())
        return self.queue.popleft()


def condition_input(obs, task, condition, tick):
    """Treat a missing initial wrench and a sustained sensor outage separately."""
    if obs["policy"].shape[-1] != TASKS[task].observation_width:
        raise ValueError("Unexpected observation layout. Check Isaac Lab version.")
    if task in WRENCH and (tick == 0 or condition == "ablation"):
        obs = obs.clone()
        obs["policy"][:, WRENCH[task]] = 0
    return obs


def open_gripper(raw):
    """Override the finger target after action decoding, preserving the network command."""
    decode = raw._pre_physics_step

    def apply(action):
        decode(action)
        raw.finger_joint_targets.fill_(raw.cfg.gripper_open_command)

    return patch.object(raw, "_pre_physics_step", apply)


def reset_signature(raw, task, obs):
    """Match robot and drawer states, action history and the first policy observation."""
    state = [obs["policy"]]
    for actor in (["robot", "cabinet"] if task == "franka" else ["robot"]):
        data = raw.scene[actor].data
        state.extend([data.root_pose_w.torch, data.root_vel_w.torch, data.joint_pos.torch, data.joint_vel.torch])
    result = torch.cat(state, dim=1).cpu()
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite reset state")
    return result


class EpisodeMetrics:
    """Read the first episode's physical state after reward computation, before auto-reset."""

    def __init__(self, raw, task):
        self.raw = raw
        self.drawer = task == "franka"
        self.active = torch.ones(raw.num_envs, dtype=torch.bool, device=raw.device)
        self.steps = torch.zeros_like(self.active, dtype=torch.long)
        self.sums = torch.zeros_like(self.active, dtype=torch.float64)
        self.terminated = torch.zeros_like(self.active)
        self.timeout = torch.zeros_like(self.active)
        zeros = self.sums.float()
        if self.drawer:
            self.peak = zeros.clone()
            self.final = zeros.clone()
            self.minimum = torch.full_like(zeros, float("inf"))
            self.streak = self.steps.clone()
            self.gap = zeros.clone()
            self.close_count = self.steps.clone()
        else:
            self.start_xy = raw.torso_position[:, :2].clone()
            self.delta = torch.zeros_like(self.start_xy)
            self.max_lateral = zeros.clone()

    def update(self, reward):
        raw, active = self.raw, self.active
        self.steps += active
        self.sums += torch.where(active, reward, 0.0)
        if self.drawer:
            pos = raw._cabinet.data.joint_pos.torch[:, raw.drawer_joint_idx]
            self.final = torch.where(active, pos, self.final)
            self.peak = torch.maximum(self.peak, self.final)
            distance = (raw.ee_pos_w - raw.drawer_handle_pos_w).norm(dim=-1)
            self.minimum = torch.where(active, torch.minimum(self.minimum, distance), self.minimum)
            opened = pos > raw.cfg.success_drawer_pos_threshold
            self.streak = torch.where(active, (self.streak + 1) * opened, self.streak)
            self.close_count += active & (raw.actions[:, -1] < 0)
            gap = raw._robot.data.joint_pos.torch[:, raw.finger_joint_ids].sum(dim=-1)
            self.gap += torch.where(active, gap, 0.0)
        else:
            self.delta = torch.where(active[:, None], raw.torso_position[:, :2] - self.start_xy, self.delta)
            self.max_lateral = torch.maximum(self.max_lateral, self.delta[:, 1].abs())
        self.terminated |= active & raw.reset_terminated
        self.timeout |= active & raw.reset_time_outs
        self.active &= ~(self.terminated | self.timeout)

    def results(self, seed, task, condition):
        if self.active.any() or (self.steps < 1).any():
            raise ValueError("Incomplete first episodes")
        fields = {"steps": self.steps, "return": self.sums, "terminated": self.terminated,
                  "truncated": self.timeout}
        if self.drawer:
            fields.update(
                success=self.peak > self.raw.cfg.success_drawer_pos_threshold,
                peak_opening_m=self.peak, final_opening_m=self.final,
                held_open=self.streak >= round(0.5 / self.raw.step_dt),
                min_handle_distance_m=self.minimum,
                mean_finger_gap_m=self.gap / self.steps,
                close_command_fraction=self.close_count / self.steps,
            )
        else:
            fields.update(success=self.timeout & ~self.terminated, displacement_m=self.delta[:, 0],
                          lateral_m=self.delta[:, 1], max_lateral_m=self.max_lateral)
        columns = {name: x.cpu().tolist() for name, x in fields.items()}
        return [dict(task=task, seed=seed, condition=condition, env_id=i,
                     **{name: values[i] for name, values in columns.items()})
                for i in range(self.raw.num_envs)]


@torch.inference_mode()
def trial(env, policy, task, seed, condition, reference, recorder=None):
    raw = env.unwrapped
    if not math.isclose(raw.step_dt, 1 / 60, rel_tol=1e-6):
        raise ValueError("The delay and persistence windows require a 60 Hz controller")
    env.seed(seed)
    obs, _ = env.reset()
    if task == "franka":
        # Recompute frame offsets after sim.forward() finishes the global reset.
        raw._compute_intermediate_values()
        obs["policy"] = raw._get_observations()["policy"]
    obs = condition_input(obs, task, condition, 0)
    signature = reset_signature(raw, task, obs)
    delta = 0.0 if reference is None else (signature - reference).abs().max().item()
    if delta > 1e-5:
        raise RuntimeError(f"Reset mismatch for seed {seed}, {condition}: max difference {delta}")
    metrics = EpisodeMetrics(raw, task)
    delay = CommandDelay()
    compute = raw._get_rewards

    def measure():
        reward = compute()
        metrics.update(reward)
        return reward

    with ExitStack() as cleanup:
        cleanup.enter_context(patch.object(raw, "_get_rewards", measure))
        if condition == "ablation" and task == "franka":
            cleanup.enter_context(open_gripper(raw))
        for tick in range(env.max_episode_length):
            if recorder is not None:
                recorder.sample(tick)
            if tick:
                obs = condition_input(obs, task, condition, tick)
            command = policy(obs)
            obs, _, _, _ = env.step(delay(command) if condition == "delay" else command)
            if tick % 32 == 31 and not metrics.active.any():
                break
    return metrics.results(seed, task, condition), signature, delta


def save_example(recorders, results, folder, task):
    """Choose the first nominal success lost under delay, else the first nominal success."""
    count = recorders["nominal"].count
    successful = [i for i in range(count) if results["nominal"][i]["success"]]
    lost = [i for i in successful if not results["delay"][i]["success"]]
    index = (lost or successful or [0])[0]
    for key in CONDITIONS:
        recorders[key].save(results[key], folder / f"case_{key}.json", example=index)
    return {"env_id": index, "task": task, "lost_under_delay": bool(lost)}


def audit(env, policy, args, output, meta):
    """Cycle through three condition orders and repeat the first nominal batch as a control."""
    rows, checks = [], []
    with args.audit.open("rb") as file:
        meta["checkpoint_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    meta.update(checkpoint=args.audit.name, reset_seeds=args.audit_seeds, delay_steps=2)
    for k, seed in enumerate(args.audit_seeds):
        order = CONDITIONS[k % 3:] + CONDITIONS[:k % 3]
        if k == 0:
            order += ("repeat",)
        reference = None
        recorders, results = {}, {}
        for condition in order:
            key = "nominal" if condition == "repeat" else condition
            if k == 0 and condition != "repeat" and not args.no_replay:
                recorders[key] = Recorder(env.unwrapped, args.task)
            batch, signature, delta = trial(env, policy, args.task, seed, key, reference, recorders.get(condition))
            if reference is None:
                reference = signature
            checks.append({"seed": seed, "condition": condition, "reset_max_abs_error": delta,
                           "reset_sha256": hashlib.sha256(signature.numpy().tobytes()).hexdigest()})
            results[condition] = batch
            if condition != "repeat":
                rows.extend(batch)
            print(f"Reset {seed}, {condition}: {sum(r['success'] for r in batch)}/{len(batch)}", flush=True)
        if k == 0:
            if recorders:
                meta["example"] = save_example(recorders, results, output, args.task)
            write(output / "repeat.json", results["repeat"])
            primary = "peak_opening_m" if args.task == "franka" else "displacement_m"
            pairs = list(zip(results["nominal"], results["repeat"], strict=True))
            meta["repeat_check"] = {
                "reset_seed": seed, "distance_field": primary,
                "mean_abs_difference_m": sum(abs(a[primary] - b[primary]) for a, b in pairs) / len(pairs),
                "success_disagreements": sum(a["success"] != b["success"] for a, b in pairs),
            }
        write(output / f"reset_{seed}.json", results)
    meta["reset_checks"] = checks
    write(output / "audit.json", meta)
    write(output / "episodes.json", rows)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
