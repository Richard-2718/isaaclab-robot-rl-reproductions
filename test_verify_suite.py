"""Synthetic, CPU-only checks for the study manifest and experiment pairing."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_suite as v


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def clip(path, row):
    pose = [[0, 0, 0, 0, 0, 0, 1]]
    write(path, dict(episode=row, links=[["robot", "link"]], sample_period=1 / 30,
                     poses=[pose] * ((row["steps"] + 1) // 2)))


def native(folder, task, seed, iterations):
    spec = v.TASKS[task]
    n = 4096 * iterations * spec.horizon
    checkpoint = folder / f"model_{iterations - 1}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(f"{task}-{seed}-{iterations}".encode())
    header = dict(task=task, gym_id=spec.gym_id, seed=seed, num_envs=4096, physics="isaacsim_physx",
                  sim="sim", packages={}, epochs=spec.epochs, hidden=list(spec.hidden), horizon=spec.horizon,
                  minibatches=spec.batches, target_kl=spec.kl, physics_dt=1/60, decimation=1, episode_seconds=16,
                  iterations=iterations, transitions=n, train_seconds=1, transitions_per_second=n,
                  checkpoint=checkpoint.name, checkpoint_sha256=v.digest(checkpoint))
    write(folder / "training.json", header)
    return header


def walker(folder, task, seed):
    header = native(folder / "train", task, seed, v.TASKS[task].iterations(4096))
    for base in ([folder, folder / "early"] if task == "humanoid" else [folder]):
        if base != folder:
            model = folder / "train" / f"model_{v.EARLY_INDEX}.pt"
            model.write_bytes(f"early-{seed}".encode())
            header.update(checkpoint=model.name, checkpoint_sha256=v.digest(model))
        header["num_envs"] = 1
        row = dict(env_id=0, steps=1, terminated=True, truncated=False, success=False, displacement_m=-1.,
                   **{"return": 0.})
        stats = dict(episodes=1, seed=2027, success_rate=0., steps_mean=1, displacement_m_mean=-1.,
                     return_mean=0., return_std=0.)
        for key in ("initial", "trained"):
            write(base / f"eval/{key}.json", [row])
        write(base / "eval/comparison.json", dict(header, initial=stats, trained=stats))
        clip(base / "eval/replay.json", row)
        checks, rows = [], []
        audit = base / "audit"
        for reset in v.WALK_RESETS:
            block = {c: [dict(row, task=task, seed=reset, condition=c, lateral_m=0.)] for c in v.CONDITIONS}
            rows.extend(group[0] for group in block.values())
            if reset == v.WALK_RESETS[0]:
                for c in block:
                    clip(audit / f"case_{c}.json", block[c][0])
                block["repeat"] = block["nominal"]
                write(audit / "repeat.json", block["repeat"])
            write(audit / f"reset_{reset}.json", block)
            checks.extend(dict(seed=reset, condition=c, reset_max_abs_error=0, reset_sha256="a"*64) for c in block)
        write(audit / "episodes.json", rows)
        write(audit / "audit.json", dict(header, reset_seeds=v.WALK_RESETS, delay_steps=2, reset_checks=checks,
              example=dict(env_id=0), repeat_check=dict(mean_abs_difference_m=0., success_disagreements=0)))


def drawer(folder, seed):
    direct = native(folder / "direct", "franka", seed, v.DIRECT_UPDATES)
    train, audit = folder / "train", folder / "audit"
    pp, fp = v.pp, v.fp
    history = [dict(update=i+1, reset=10000+1000*seed+i, held=0, successes=1, peak_m=.2, handoff_m=.15,
                    final_m=.19, kl=.03, optimizer_steps=pp.MINIBATCHES, clip_fraction=.2, native_return=78.,
                    objective_gain=.01) for i in range(v.ROUNDS)]
    write(train / "progress.json", history)
    actor = pp.Actor()
    fp.initialize(actor)
    initial = fp.save(actor, train / "initial.pt", seed, 0)
    with v.torch.no_grad():
        actor.weight[-1, 0, 1] = seed / 100
    meta = dict(task="franka", gym_id=direct["gym_id"], sim="sim", packages={}, rounds=v.ROUNDS,
                initial_sha256=initial, checkpoint_sha256=fp.save(actor, train / "policy.pt", seed, v.ROUNDS))
    write(train / "training.json", dict(meta, seed=seed, num_envs=v.PULL_BATCH, train_seconds=1,
          transitions=direct["transitions"], decisions=v.ROUNDS*v.PULL_BATCH*pp.COUNT, clip=pp.CLIP,
          target_kl=pp.TARGET_KL, epochs=pp.EPOCHS, minibatches=pp.MINIBATCHES, lr=pp.LR,
          specification=pp.specification(), progress_sha256=v.digest(train / "progress.json")))
    other = folder / "independent"
    write(other / "progress.json", history)
    actor = pp.Actor(independent=True)
    fp.initialize(actor)
    start = fp.save(actor, other / "initial.pt", seed, 0)
    with v.torch.no_grad():
        actor.weight[-1, 0, 1] = seed / 100
    policy = fp.save(actor, other / "policy.pt", seed, v.ROUNDS)
    write(other / "training.json", dict(v.read(train / "training.json"), initial_sha256=start,
          checkpoint_sha256=policy, specification=pp.specification(True)))
    meta.update(independent_sha256=policy)
    checks, boundaries = [], []
    for reset in fp.RESETS:
        block = {}
        for key in v.CONTROLLERS:
            row = dict(task="franka", controller=key, train_seed=seed, seed=reset, env_id=0, steps=960,
                       condition={"open": "ablation", "delay": "delay"}.get(key, "nominal"),
                       success=True, held_open=True, terminated=False, truncated=True,
                       peak_opening_m=.34, final_opening_m=.32, min_handle_distance_m=.01,
                       handoff_m=.1999 if key == "cut" else .2, prefix_peak_m=.2,
                       mean_finger_gap_m=.05, close_command_fraction=.5, **{"return": 80.})
            block[key] = [row]
            checks.append(dict(reset=reset, controller=key, sha256="b"*64, max_error=0.))
            if seed == 42 and reset == fp.RESETS[0]:
                clip(audit / f"{key}_case.json", row)
        write(audit / f"reset_{reset}.json", block)
        boundaries.append(dict(reset=reset, max_state_delta=.1, max_drawer_delta_m=.0001, mean_drawer_delta_m=.0001))
    write(audit / "audit.json", dict(meta, train_seed=seed, seed=fp.TEST_SEED, num_envs=1, resets=fp.RESETS,
          reset_checks=checks, boundary_checks=boundaries, direct_sha256=direct["checkpoint_sha256"]))


@patch.object(v, "TEST_SIZE", 1)
class TestSuite(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "seed_42"

    def test_snapshot_and_recheck(self):
        for seed in v.SEEDS:
            base = self.root / f"seed_{seed}"
            for task in ("ant", "humanoid"):
                walker(base / task, task, seed)
            drawer(base / "franka", seed)
        manifest = v.verify(self.root, snapshot=True)
        ids = {r["id"] for r in manifest["files"]}
        self.assertEqual(len(ids), len(manifest["files"]))
        for record in manifest["files"]:
            self.assertTrue(set(record["parents"]) <= ids)
            self.assertFalse(Path(record["path"]).is_absolute())
        self.assertFalse((self.root / "summary.csv").exists())
        self.assertEqual(v.verify(self.root), manifest)
        with self.assertRaisesRegex(ValueError, "already exists"):
            v.verify(self.root, snapshot=True)
        with (self.folder / "ant/eval/initial.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            v.verify(self.root)

    def test_wrong_early_model_and_budget(self):
        path = self.folder / "humanoid"
        walker(path, "humanoid", 42)
        with self.assertRaisesRegex(ValueError, "iterations"):
            v.native_training(path / "train", "humanoid", 42, 500)
        (path / f"train/model_{v.EARLY_INDEX}.pt").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            v.early_humanoid(path, v.read(path / "train/training.json"), None)

    def test_invalid_ppo_and_pairing(self):
        path = self.folder / "franka"
        drawer(path, 42)
        checks = v.read(path / "audit/audit.json")
        checks["reset_checks"][-1]["max_error"] = 1e-3
        with self.assertRaisesRegex(ValueError, "Bad reset"):
            v.reset_checks(checks["reset_checks"], drawer=True)
        with self.assertRaisesRegex(ValueError, "Missing reset"):
            v.reset_checks(checks["reset_checks"][:-1], drawer=True)
        reset = v.fp.RESETS[0]
        block = v.read(path / f"audit/reset_{reset}.json")
        for field, bad in (("success", False), ("prefix_peak_m", .1), ("handoff_m", .1), ("env_id", 7)):
            row = block["cut"][0]
            old, row[field] = row[field], bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                v.drawer_block(block, 42, reset, checks["boundary_checks"][0])
            row[field] = old
        history = v.read(path / "train/progress.json")
        history[-1]["optimizer_steps"] = 0
        with self.assertRaisesRegex(ValueError, "PPO update"):
            v.progress_checks(history, 42)
        actor, _, _ = v.fp.load(path / "train/initial.pt", "cpu")
        v.fp.save(actor, path / "train/policy.pt", 42, v.ROUNDS)
        with self.assertRaisesRegex(ValueError, "learned suffix"):
            v.actor_checks(path / "train", 42)
