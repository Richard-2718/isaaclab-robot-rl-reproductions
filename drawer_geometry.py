"""Inspect the grasp geometry independently from the simulator and reward code."""

import argparse
import json
from pathlib import Path

import numpy as np


def rotation(xyzw):
    """Map local basis vectors to world coordinates, using XYZW quaternions."""
    q = np.asarray(xyzw, dtype=float)
    if q.shape[-1] != 4 or not np.allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-4):
        raise ValueError("Expected normalized XYZW orientations")
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    components = [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                  2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                  2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    return np.stack(components, axis=-1).reshape(q.shape[:-1] + (3, 3))


def best_axes(handle_quaternion):
    """Maximize each of the two signed squared cosines in the Direct task."""
    handle = rotation(handle_quaternion) @ rotation([0.5, -0.5, -0.5, 0.5])
    approach = -handle[:, 0]
    hand_x = -handle[:, 1]
    opening = np.cross(approach, hand_x)
    return approach, opening


def analyze(clip):
    if clip["task"] != "franka":
        raise ValueError("Expected a Franka recording")
    poses = np.asarray(clip["poses"])
    if not np.isfinite(poses).all():
        raise ValueError("Invalid poses")

    def body(name):
        owner = "robot" if name.startswith("panda") else "cabinet"
        return poses[:, clip["links"].index([owner, name])]

    def point(name, offset):
        values = body(name)
        return values[:, :3] + rotation(values[:, 3:]) @ offset

    top = body("drawer_handle_top")
    bottom = body("drawer_handle_bottom")
    target = point("drawer_handle_top", [0.305, 0, 0.01])
    tcp = point("panda_hand", [0, 0, 0.1034])
    left = point("panda_leftfinger", [0, 0, 0.046])
    right = point("panda_rightfinger", [0, 0, 0.046])
    approach, opening = best_axes(top[0, 3:])
    error = np.linalg.norm(tcp - target, axis=1)
    near = error <= 0.03
    straddle = (left[:, 2] > target[:, 2]) & (target[:, 2] > right[:, 2])
    return {
        "recorded_frames": int(len(top)),
        "env_id": clip["episode"]["env_id"],
        "alignment_max_approach_xyz": approach.round(5).tolist(),
        "alignment_max_opening_xyz": opening.round(5).tolist(),
        "handle_height_difference_m": float(top[0, 2] - bottom[0, 2]),
        "minimum_sampled_tcp_error_m": float(error.min()),
        "near_frames": int(near.sum()),
        "near_and_straddling_frames": int((near & straddle).sum()),
        "max_sampled_top_travel_m": float(top[0, 0] - top[:, 0].min()),
        "max_sampled_bottom_travel_m": float(bottom[0, 0] - bottom[:, 0].min()),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clips", type=Path, nargs="+")
    for path in cli.parse_args().clips:
        print(path, json.dumps(analyze(json.loads(path.read_text(encoding="utf-8"))), indent=2))
