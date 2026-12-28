"""CPU checks for phase timing, feedback and identification of the target drawer."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from drawer_search import Feedback, KNOTS, LOWER_KNOTS, controller_spec, parameters, trajectory
from verify_drawer import check_wrong_handle, fit_contrast, link_travel


class TestDrawerSearch(unittest.TestCase):
    def setUp(self):
        self.p = torch.zeros(2, 10)
        self.data = SimpleNamespace(soft_joint_pos_limits=SimpleNamespace(
            torch=torch.tensor([-4., 4.]).expand(2, 7, 2)),
            default_joint_pos=SimpleNamespace(torch=torch.zeros(2, 7)))
        self.raw = SimpleNamespace(max_episode_length=960, step_dt=1/60, arm_joint_ids=torch.arange(7),
                                   _robot=SimpleNamespace(data=self.data))

    def test_knots_and_offsets(self):
        self.p[1, :9] = torch.arange(1, 10) * 0.01
        seq = trajectory(self.p)
        self.assertEqual(list(seq.shape), [961, 2, 7])
        for t, *joints in KNOTS:
            torch.testing.assert_close(seq[t, 0, [1, 3, 5, 6]], torch.tensor(joints))
        for i, t in enumerate([427, 591, 934]):
            torch.testing.assert_close((seq[t, 1] - seq[t, 0])[1:6:2], self.p[1, i*3:i*3+3])
        self.assertFalse(torch.equal(seq[427], trajectory(self.p, LOWER_KNOTS)[427]))

    def test_grip_schedule_and_saturation(self):
        self.p[1, 9] = 20
        policy = Feedback(self.raw, self.p)
        obs = {"policy": torch.full((2, 31), 100.)}
        policy.tick = 450
        out = policy(obs)
        self.assertEqual(out[:, -1].tolist(), [-1, 1])
        self.assertTrue(torch.all(out[:, :-1] == -1))
        policy.tick = 959
        self.assertTrue(torch.all(policy(obs)[:, -1] == -1))

    def test_fail_closed_on_invalid_inputs(self):
        self.raw.max_episode_length = 600
        with self.assertRaises(ValueError):
            Feedback(self.raw, self.p)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "params.json"
            path.write_text('{"params": [0]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                parameters(path, SimpleNamespace(device="cpu", num_envs=2))

    def test_negative_example(self):
        clip = {"links": [["cabinet", "drawer_handle_bottom"], ["cabinet", "drawer_handle_top"]],
                "poses": [[[0.75], [0.75]], [[0.42], [0.75]]]}
        self.assertAlmostEqual(link_travel(clip, "drawer_handle_bottom"), .33)
        self.assertEqual(link_travel(clip, "drawer_handle_top"), 0)

    def test_fitted_policy_effect_preserves_clusters(self):
        rows = [dict(seed=s, env_id=j, peak_opening_m=.25, success=False, held_open=False)
                for s in (9031, 9032, 9033) for j in range(2)]
        fitted = [dict(r, peak_opening_m=.35, success=True) for r in rows]
        stats = fit_contrast(rows, fitted, 2)
        self.assertEqual(stats["success_pp"], [100., 100., 100.])
        self.assertEqual(stats["held_pp"], [0., 0., 0.])
        self.assertAlmostEqual(stats["peak_cm"][0], 10.)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            fit_contrast(rows, fitted[::-1], 2)

    def test_offsets_cannot_transfer_to_another_set_of_knots(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.json"
            model = {"controller": controller_spec(), "params": [0.] * 10}
            env = SimpleNamespace(device="cpu", num_envs=2)
            path.write_text(json.dumps(model), encoding="utf-8")
            torch.testing.assert_close(parameters(path, env), self.p)
            model["controller"]["knots"][1][1] += .05
            path.write_text(json.dumps(model), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "specification"):
                parameters(path, env)

    def test_motionless_failure_is_not_an_off_target_grasp(self):
        pose = [0., 0., 0., 0., 0., 0., 1.]
        clip = {"task": "franka", "sample_period": 1 / 30,
                "episode": {"success": False, "steps": 960, "return": 0.0, "peak_opening_m": 0.0,
                            "truncated": True, "terminated": False},
                "links": [["cabinet", "drawer_handle_bottom"], ["cabinet", "drawer_handle_top"]],
                "poses": [[pose.copy(), pose.copy()] for _ in range(480)]}
        with self.assertRaisesRegex(ValueError, "lower drawer"):
            check_wrong_handle(clip)
        clip["poses"][-1][0][0] = -0.33
        self.assertEqual(check_wrong_handle(clip), (0.0, 0.33))
