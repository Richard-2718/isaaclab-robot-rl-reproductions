"""Check study dispatch and the restart boundary without starting Isaac Sim."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import run
import suite


class StudyTests(unittest.TestCase):
    def test_consistent_budgets(self):
        self.assertEqual(suite.DIRECT_UPDATES * 4096 * 96, suite.PULL_BATCH * suite.ROUNDS * 960)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cmds = suite.plan(root, suite.SEEDS, suite.STAGES)
            self.assertEqual(len(cmds), 36)
            self.assertEqual(sum("--independent" in c for c in cmds), 3)
            self.assertEqual(sum(any(s.endswith("model_500.pt") for s in c) for c in cmds), 6)
            with self.assertRaises(ValueError):
                suite.plan(root, [42], ["pull-test", "direct-train"])
            with self.assertRaises(ValueError):
                suite.plan(root, [44, 44], ["pull-train"])

    def test_only_latest_checkpoint_of_an_unfinished_run(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            record = dict(iterations=2495, task="humanoid", seed=42, num_envs=4096)
            (root / "config.json").write_text(json.dumps(record), encoding="utf-8")
            old, latest = root / "model_2200.pt", root / "model_2250.pt"
            old.touch()
            latest.touch()
            args = run.parse_args(["humanoid", "--resume", str(latest), "--prior-seconds", "3119"])
            self.assertEqual(run.continuation(args.resume, args.task, args.seed, args.num_envs), (record, 2250))
            with self.assertRaises(ValueError):
                run.continuation(old, "humanoid", 42, 4096)
            with self.assertRaises(ValueError):
                run.continuation(latest, "humanoid", 43, 4096)
            (root / "training.json").touch()
            with self.assertRaises(ValueError):
                run.continuation(latest, "humanoid", 42, 4096)

    def test_next_update(self):
        runner = SimpleNamespace(device="cpu", load=Mock(), logger=SimpleNamespace(), current_learning_iteration=2250)
        run.restore(runner, Path("model_2250.pt"), 2250, 4096, 32)
        self.assertEqual(runner.current_learning_iteration, 2251)
        self.assertEqual(runner.logger.tot_timesteps, 295043072)
        self.assertEqual(2495 - runner.current_learning_iteration, 244)
        with self.assertRaises(ValueError):
            run.restore(runner, Path("model_2200.pt"), 2200, 4096, 32)
