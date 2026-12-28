"""Downsample real link poses for offline playback without changing actions or rewards."""

import json
from statistics import median

import torch


class Recorder:
    """Keep a bounded set of candidate episodes in memory until evaluation finishes."""

    stride = 2
    limit = 256

    def __init__(self, raw, task):
        self.count = min(raw.num_envs, self.limit)
        self.dt = raw.step_dt
        self.task = task
        self.actors = {"robot": raw.scene["robot"]}
        if task == "franka":
            self.actors["cabinet"] = raw.scene["cabinet"]
        self.origins = raw.scene.env_origins[:self.count].clone()
        self.names = [[owner, name] for owner, obj in self.actors.items() for name in obj.body_names]
        self.samples = []

    def sample(self, tick):
        if tick % self.stride:
            return
        poses = torch.cat([a.data.body_link_pose_w.torch[:self.count] for a in self.actors.values()], dim=1)
        poses[:, :, :3] -= self.origins[:, None, :]
        self.samples.append(poses)

    def save(self, rows, path, *, example=None):
        # Select a typical episode by return, even if the selected robot fell over.
        pool = rows[:self.count]
        center = median(row["return"] for row in pool)
        row = min(pool, key=lambda r: abs(r["return"] - center)) if example is None else pool[example]
        # Samples are taken immediately before actions. Exclude all post-reset poses.
        count = (row["steps"] + self.stride - 1) // self.stride
        poses = torch.stack([p[row["env_id"]] for p in self.samples[:count]])
        if len(poses) != count or not torch.isfinite(poses).all():
            raise ValueError("Invalid link pose history")
        payload = {
            "task": self.task, "sample_period": self.dt * self.stride, "links": self.names,
            "episode": row, "pool_size": self.count,
            "poses": poses.cpu().numpy().astype("float64").round(6).tolist(),
        }
        path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
