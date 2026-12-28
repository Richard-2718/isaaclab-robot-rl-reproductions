"""Validate control timing, masking, terminal measurements and replay selection on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest

import torch

from interventions import CommandDelay, EpisodeMetrics, condition_input, open_gripper
from trajectory import Recorder


class Obs(dict):
    def clone(self):
        return Obs(policy=self["policy"].clone())


def fixture():
    fingers = SimpleNamespace(torch=torch.full((1, 2), .04))
    return SimpleNamespace(
        device="cpu", num_envs=1, step_dt=1 / 60, torso_position=torch.zeros((1, 3)),
        reset_terminated=torch.tensor([False]), reset_time_outs=torch.tensor([False]),
        cfg=SimpleNamespace(success_drawer_pos_threshold=.3, gripper_open_command=.04),
        drawer_joint_idx=0, finger_joint_ids=[0, 1], actions=torch.zeros((1, 8)),
        _cabinet=SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(1, 1)))),
        _robot=SimpleNamespace(data=SimpleNamespace(joint_pos=fingers)),
        ee_pos_w=torch.zeros((1, 3)), drawer_handle_pos_w=torch.tensor([[.03, 0, 0]]),
    )


class Tests(unittest.TestCase):
    def test_exact_delay_with_mutable_commands(self):
        cmd = torch.zeros(2, 1)
        delay = CommandDelay()
        delivered = [delay(cmd.fill_(v))[0].item() for v in [1, 2, 3, 4, 5]]
        self.assertEqual(delivered, [1, 1, 1, 2, 3])

    def test_mask_boundaries_and_zero_start(self):
        for task, width, begin, end in (("ant", 60, 28, 52), ("humanoid", 87, 54, 66)):
            original = Obs(policy=torch.ones(2, width))
            for name, tick in [("ablation", 14), ("nominal", 0), ("delay", 0)]:
                out = condition_input(original, task, name, tick)["policy"]
                self.assertEqual(out[:, begin:end].sum(), 0)
                self.assertEqual(out.sum(), 2 * (width - end + begin))
            self.assertTrue(condition_input(original, task, "nominal", 1)["policy"].all())
            self.assertTrue(original["policy"].all())

    def test_gripper_intervention_preserves_history(self):
        raw = fixture()
        def decode(a):
            raw.actions[:] = a
            raw.finger_joint_targets = torch.zeros(1, 2)
        raw._pre_physics_step = decode
        with open_gripper(raw):
            raw._pre_physics_step(-torch.ones(1, 8))
            self.assertEqual(raw.actions[0, -1], -1)
            self.assertTrue((raw.finger_joint_targets == .04).all())
        self.assertIs(raw._pre_physics_step, decode)

    def test_episode_stops_on_terminal_step(self):
        raw = fixture()
        m = EpisodeMetrics(raw, "ant")
        raw.torso_position[0] = torch.tensor([2, -3, .1])
        raw.reset_terminated[:] = True
        m.update(torch.ones(1))
        raw.torso_position *= 2
        m.update(torch.ones(1))
        row = m.results(42, "ant", "nominal")[0]
        self.assertEqual((row["displacement_m"], row["lateral_m"], row["return"]), (2, -3, 1))
        self.assertFalse(row["success"])

    def test_holding_requires_all_last_30_actions(self):
        for n in (29, 30):
            raw = fixture()
            m = EpisodeMetrics(raw, "franka")
            for t in range(40):
                raw._cabinet.data.joint_pos.torch[0, 0] = .3 if t == 39 - n else .32
                raw.reset_time_outs[:] = t == 39
                m.update(torch.ones(1))
            row = m.results(2027, "franka", "nominal")[0]
            self.assertTrue(row["success"])
            self.assertEqual(row["held_open"], n == 30)
            self.assertAlmostEqual(row["mean_finger_gap_m"], .08)

    def test_replay_uses_median_and_ignores_reset_poses(self):
        raw = fixture()
        raw.num_envs = 3
        frames = torch.zeros(3, 1, 7)
        robot = SimpleNamespace(body_names=["torso"],
                                data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=frames)))
        class Scene(dict):
            env_origins = torch.full((3, 3), 2.0)
        raw.scene = Scene(robot=robot)
        rec = Recorder(raw, "ant")
        for tick in range(6):
            frames[:, :, 0] = tick
            rec.sample(tick)
        rows = [{"env_id": i, "return": value, "steps": 3} for i, value in enumerate([1, 9, 3])]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            rec.save(rows, path)
            saved = json.loads(path.read_text())
        self.assertEqual(saved["episode"]["env_id"], 2)
        self.assertEqual([pose[0][0] for pose in saved["poses"]], [-2, 0])


if __name__ == "__main__":
    unittest.main()
