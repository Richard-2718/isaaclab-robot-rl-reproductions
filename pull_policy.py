"""Phase-conditioned Gaussian actor and full-episode PPO-Clip for the Panda.

The simulator sees eight position / gripper commands at 60 Hz. The policy
samples eight velocity / gripper coordinates once per decision interval.
"""

from dataclasses import dataclass

import torch
from torch import nn


BOUNDARIES = (0, 319, 427, 450, 486, 591, 687, 780, 810, 840, 870, 900, 930, 960)
START = BOUNDARIES.index(780)
COUNT = len(BOUNDARIES) - 1
FEATURES = 12
CLIP = 0.2
TARGET_KL = 0.024
MINIBATCHES = 4
EPOCHS = 5
LR = 0.018


def specification(independent=False):
    spec = dict(version=1, boundaries=list(BOUNDARIES), control_hz=60, alpha=0.01,
                tracking_gain=2.0, features=FEATURES, max_speed=0.32, demonstration_ticks=780)
    if not independent:
        spec.update(version=2, tangent_axis=5, transverse_scale=0.006)
    return spec


def imitate_prefix(demo, fingers):
    """Least-squares projection of a partial demonstration onto constant velocities."""
    if demo.shape != (781, 7) or fingers.shape != (780,):
        raise ValueError("Only supply the 780 demonstrated transitions")
    samples = torch.cat([60 * demo.diff(dim=0), fingers[:, None]], dim=1)
    center = samples.new_zeros(COUNT, 8)
    for j in range(START):
        center[j] = samples[BOUNDARIES[j]:BOUNDARIES[j + 1]].mean(0)
    # Beyond the demonstration, initialize with zero joint speed and no grip change.
    center[START:, 7] = fingers[-1]
    return center


def features(observation):
    """Use only measured state at each decision boundary."""
    if observation.shape[-1] != 31:
        raise ValueError("Expected the 31-dimensional Franka Direct state")
    ones = torch.ones_like(observation[:, :1])
    return torch.cat([ones, 0.12 * torch.tanh(observation[:, :7]),
                      0.12 * torch.tanh(5 * observation[:, 18:19]),
                      0.12 * torch.tanh(10 * observation[:, 20:23])], dim=1)


class Actor(nn.Module):
    """A distinct linear policy for each phase, in units of exploration noise."""

    def __init__(self, independent=False):
        super().__init__()
        self.independent = independent
        self.weight = nn.Parameter(torch.zeros(COUNT, FEATURES, 8))
        self.register_buffer("center", torch.zeros(COUNT, 8))
        scale = torch.full_like(self.center, 0.00035)
        scale[:, -1] = 0.12
        scale[START:, 1:6:2] = 0.18
        if not independent:
            scale[START:, 1:5:2] = specification()["transverse_scale"]
        self.register_buffer("scale", scale)

    def forward(self, x):
        return torch.bmm(x, self.weight)

    def command(self, phase, z):
        """Map a latent Gaussian decision to motor coordinates, with no drift at zero."""
        action = self.center[phase] + self.scale[phase] * z
        if not self.independent and phase >= START:
            # Use the last demonstrated velocity as a coordinate axis. The actor
            # must learn the sign, speed, timing and transverse corrections.
            axis = self.center[START - 1]
            speed = action[:, 5:6].clamp(-0.32, 0.32)
            action[:, 1:5:2] += speed * (axis[1:5:2] / axis[5])
        return action


class Controller:
    """Integrate the network's commands and compensate the native position filter."""

    def __init__(self, raw, actor, *, sample=False, cut=False):
        if raw.max_episode_length != 960 or abs(raw.step_dt - 1/60) > 1e-7:
            raise ValueError("Controller requires a 16 s, 60 Hz episode")
        if abs(raw.cfg.arm_action.alpha - 0.01) > 1e-7:
            raise ValueError("Unexpected EMA coefficient")
        limits = raw._robot.data.soft_joint_pos_limits.torch[:, raw.arm_joint_ids]
        self.default = raw._robot.data.default_joint_pos.torch[:, raw.arm_joint_ids]
        self.mid = limits.mean(-1)
        self.half = (limits[..., 1] - limits[..., 0]) / 2
        self.goal = self.default.clone()
        self.tick = self.phase = 0
        self.actor = actor
        self.sample = sample
        self.cut = cut
        self.samples = []

    def __call__(self, obs):
        state = obs["policy"]
        if self.tick >= BOUNDARIES[-1]:
            raise ValueError("Reset controller between episodes")
        if self.tick == BOUNDARIES[self.phase]:
            i = self.phase
            x = features(state)
            if i == START:
                self.handoff = state[:, 18].clone()
            mu = x @ self.actor.weight[i]
            if self.cut and i >= START:
                mu = torch.zeros_like(mu)
            z = mu
            if self.sample:
                z = mu + torch.randn_like(mu)
                self.samples.append((x, mu, z))
            action = self.actor.command(i, z)
            self.delta = action[:, :7].clamp(-0.32, 0.32) / 60
            self.gripper = action[:, 7:].clamp(-1, 1)
            self.phase += 1
        self.tick += 1
        error = self.goal - (state[:, :7] + self.default)
        target = self.goal + 100 * self.delta + 2 * error
        self.goal = self.goal + self.delta
        return torch.cat([((target - self.mid) / self.half).clamp(-1, 1), self.gripper], dim=1)


@dataclass
class Batch:
    x: torch.Tensor
    old: torch.Tensor
    z: torch.Tensor
    travel: torch.Tensor


def advantages(travel):
    """Undiscounted Monte Carlo advantages with a per-phase constant value fit."""
    # Position at the start and end of each decision. Give the final half
    # second extra weight by also scoring the penultimate boundary.
    rewards = travel.diff(dim=0)
    rewards[-2] += 0.5 * travel[-2]
    returns = rewards.flip(0).cumsum(0).flip(0)
    return (returns - returns.mean(1, keepdim=True)) / returns.std(
        1, correction=0, keepdim=True).clamp_min(1e-5)


def likelihood_ratio(mu, old, z):
    """Density ratio on the sampled latent action, before all motor limits."""
    return (0.5 * ((z - old).square() - (z - mu).square()).sum(-1)).exp()


def clipped_loss(ratio, advantage):
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()


def optimize(model, optimizer, batch):
    adv = advantages(batch.travel)
    n = batch.x.size(1)
    if n < MINIBATCHES or n % MINIBATCHES:
        raise ValueError("Use equal-sized mini-batches")
    updates = 0
    for _ in range(EPOCHS):
        for ids in torch.randperm(n, device=adv.device).chunk(MINIBATCHES):
            mu = model(batch.x[:, ids])
            ratio = likelihood_ratio(mu, batch.old[:, ids], batch.z[:, ids])
            loss = clipped_loss(ratio, adv[:, ids])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
        with torch.no_grad():
            new = model(batch.x)
            kl = 0.5 * (new - batch.old).square().sum(-1).mean().item()
            if kl >= TARGET_KL:
                break
    ratio = likelihood_ratio(new, batch.old, batch.z)
    return dict(kl=kl, clip_fraction=float(((ratio - 1).abs() > CLIP).float().mean()),
                optimizer_steps=updates, objective_gain=float(-clipped_loss(ratio, adv)))
