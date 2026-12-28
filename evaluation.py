"""First-episode evaluation for the three Isaac Lab 3.0 Direct environments."""

import torch


# RSL-RL creates some simulator buffers in inference mode while collecting rollouts.
@torch.inference_mode()
def evaluate(env, policy, task: str, seed: int, recorder=None) -> dict:
    """Run the deterministic RSL-RL MLP for one complete episode per environment.

    The two walkers target positive world X. Their distance is signed net progress,
    including the terminal step. Survival alone does not imply forward motion.
    Franka uses the task's maximum drawer position and strict success threshold.
    """
    if task not in {"ant", "humanoid", "franka"}:
        raise ValueError(f"Unsupported task: {task}")
    raw = env.unwrapped
    seed = env.seed(seed)
    obs, _ = env.reset()
    drawer = task == "franka"
    if not drawer:
        initial_x = raw.torso_position[:, 0].clone()

    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    terminated = torch.zeros_like(active)
    truncated = torch.zeros_like(active)
    steps = torch.zeros_like(active, dtype=torch.long)
    returns = torch.zeros_like(active, dtype=torch.float64)
    metric = torch.full_like(active, float("nan"), dtype=torch.float32)

    # DirectRLEnv.step calls _reset_idx after the last reward, before returning
    # observations. Read the terminal state here, before that call erases it.
    reset = raw._reset_idx
    had_override = "_reset_idx" in vars(raw)

    def capture(ids):
        values = raw._best_drawer_pos if drawer else raw.torso_position[:, 0] - initial_x
        metric[ids] = torch.where(active[ids], values[ids], metric[ids])
        return reset(ids)

    raw._reset_idx = capture
    try:
        for tick in range(1, env.max_episode_length + 1):
            if recorder is not None:
                recorder.sample(tick - 1)
            obs, reward, done, _ = env.step(policy(obs))
            returns += torch.where(active, reward, 0.0)
            steps += active
            terminated |= active & raw.reset_terminated
            truncated |= active & raw.reset_time_outs
            active &= ~done.bool()
            # Check for early completion occasionally, avoiding a GPU sync per step.
            if tick % 32 == 0 and not active.any():
                break
    finally:
        if had_override:
            raw._reset_idx = reset
        else:
            del raw._reset_idx

    if active.any() or not (terminated | truncated).all():
        raise RuntimeError("Some environments did not finish their first episode.")
    if not (torch.isfinite(returns) & torch.isfinite(metric)).all():
        raise RuntimeError("Non-finite return or missing terminal measurement.")

    if drawer:
        field = "peak_opening_m"
        threshold = raw.cfg.success_drawer_pos_threshold
        success = metric > threshold
    else:
        field = "displacement_m"
        success = truncated & ~terminated

    columns = {
        "return": returns.cpu().tolist(),
        "steps": steps.cpu().tolist(),
        "terminated": terminated.cpu().tolist(),
        "truncated": truncated.cpu().tolist(),
        "success": success.cpu().tolist(),
        field: metric.cpu().tolist(),
    }
    return {
        "seed": seed,
        "episodes": env.num_envs,
        "return_mean": returns.mean().item(),
        "return_std": returns.std(correction=0).item(),
        "steps_mean": steps.double().mean().item(),
        "success_rate": success.double().mean().item(),
        f"{field}_mean": metric.double().mean().item(),
        **({"success_drawer_pos_threshold": threshold} if drawer else {}),
        "episodes_data": [
            {"env_id": i, **{key: values[i] for key, values in columns.items()}}
            for i in range(env.num_envs)
        ],
    }
