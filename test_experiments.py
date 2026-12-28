"""Validate budget rounding, argument handling and mixed-root discovery on CPU."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments import TASKS
from run import parse_args
from sim_compat import separate_cabinet_views


class RecipeTests(unittest.TestCase):
    def test_budgets(self):
        expected = {"ant": (489, 32768), "humanoid": (2495, 32768), "franka": (400, 98304)}
        for name, spec in TASKS.items():
            batch = spec.horizon * 4096
            iterations = spec.iterations(4096)
            self.assertEqual((iterations, batch // spec.batches), expected[name])
            self.assertLess((iterations - 1) * batch, spec.budget)
            self.assertGreaterEqual(iterations * batch, spec.budget)

    def test_ppo_settings(self):
        for spec in TASKS.values():
            agent = SimpleNamespace(actor=SimpleNamespace(), critic=SimpleNamespace(), algorithm=SimpleNamespace())
            spec.configure(agent)
            self.assertEqual(agent.actor.hidden_dims, list(spec.hidden))
            self.assertEqual(agent.critic.hidden_dims, list(spec.hidden))
            self.assertEqual(agent.algorithm.num_learning_epochs, spec.epochs)
            self.assertEqual(agent.algorithm.desired_kl, spec.kl)
            self.assertEqual(agent.num_steps_per_env, spec.horizon)

    def test_defaults(self):
        self.assertEqual(parse_args(["ant"]).num_envs, 4096)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            path.touch()
            self.assertEqual(parse_args(["humanoid", "--evaluate", str(path)]).num_envs, 256)
            self.assertEqual(parse_args(["franka", "--watch", str(path)]).num_envs, 1)

    def test_invalid_args(self):
        for args in (["--num-envs", "0"], ["--iterations", "-1"], ["--eval-seed", "42"],
                     ["--evaluate", "missing.pt"], ["--watch", "a.pt", "--iterations", "1"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parse_args(["ant", *args])

    def test_mixed_root_view_preserves_order_and_restores_original(self):
        calls = []

        class View:
            def create_articulation_view(self, paths):
                calls.append(paths)
                return SimpleNamespace(prim_paths=paths, link_paths=[[p + "/base"] for p in paths])

        roots = ["/0/Robot", "/0/Cabinet", "/1/Robot", "/1/Cabinet"]
        original = View.create_articulation_view
        fake = SimpleNamespace(SimulationView=View)
        with patch.dict(sys.modules, {"omni.physics.tensors.api": fake}), separate_cabinet_views():
            result = View().create_articulation_view(roots)
            self.assertEqual(result.link_paths, [[p + "/base"] for p in roots])
            self.assertEqual(calls, [roots[::2], roots[1::2]])
            View().create_articulation_view("/World/envs/*/Robot")
            self.assertEqual(calls[-1], "/World/envs/*/Robot")
        self.assertIs(View.create_articulation_view, original)


if __name__ == "__main__":
    unittest.main()
