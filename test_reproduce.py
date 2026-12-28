"""CPU-only tests for the suite launcher. No simulator is started."""

import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments import TASKS
import reproduce


def value(args, flag):
    return args[args.index(flag) + 1]


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "trial runs"
        self.execute = self.enterContext(patch.object(reproduce.subprocess, "run"))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def launch(self, *args):
        reproduce.main(["--runs", str(self.runs), *args])

    def test_local_plan_and_inherited_environment(self):
        self.launch("--tasks", "franka", "humanoid")
        calls = self.execute.call_args_list
        self.assertEqual(len(calls), 8)
        for call in calls:
            self.assertEqual(call.kwargs, {"cwd": reproduce.ROOT, "check": True})
            self.assertEqual(call.args[0][0], sys.executable)
            self.assertEqual(Path(call.args[0][1]).parent, reproduce.ROOT)
        plan = [call.args[0] for call in calls]
        self.assertEqual([line[2] for line in plan[:-2]], ["franka"] * 3 + ["humanoid"] * 3)
        for i, name in ((0, "franka"), (3, "humanoid")):
            train, evaluate, audit = plan[i:i + 3]
            count = TASKS[name].local_iterations
            self.assertEqual(value(train, "--iterations"), str(count))
            self.assertEqual([value(c, "--num-envs") for c in plan[i:i + 3]], ["4096", "256", "256"])
            model = self.runs / name / "train" / f"model_{count-1}.pt"
            self.assertEqual(value(evaluate, "--evaluate"), str(model))
            self.assertEqual(value(audit, "--audit"), str(model))
            self.assertEqual(audit[audit.index("--audit-seeds") + 1:-2], ["2027", "2028", "2029"])
        self.assertEqual(Path(plan[-2][1]).name, "verify.py")
        self.assertIn("--snapshot", plan[-2])
        self.assertEqual(Path(plan[-1][1]).name, "statistics_report.py")
        self.assertEqual(value(plan[-1], "--num-envs"), "256")

    def test_reference_plan(self):
        self.launch("--profile", "reference")
        for i, (name, spec) in enumerate(TASKS.items()):
            train = self.execute.call_args_list[i * 3].args[0]
            self.assertEqual(train[2], name)
            self.assertEqual(value(train, "--iterations"), str(spec.iterations(4096)))

    def test_smoke_and_dry_run(self):
        self.launch("--profile", "smoke", "--tasks", "ant", "--dry-run")
        self.execute.assert_not_called()
        self.assertFalse(self.runs.exists())
        output = self.output.getvalue()
        self.assertEqual(len(output.splitlines()), 5)
        self.assertIn("--num-envs 32 --iterations 2", output)
        self.assertIn("--num-envs 8 --evaluate", output)
        self.assertIn("--audit-seeds 2027 --out", output)
        self.assertIn("--seeds 2027 --num-envs 8", output)
        self.assertEqual(output.count("model_1.pt"), 2)

    def test_check_all_stages_before_any_execution(self):
        for stage in ("train", "eval", "audit"):
            with self.subTest(stage=stage):
                existing = self.runs / "franka" / stage
                existing.mkdir(parents=True)
                with self.assertRaises(SystemExit):
                    self.launch()
                self.assertTrue(existing.is_dir())
                existing.rmdir()
        self.execute.assert_not_called()

    def test_protect_snapshot_and_reject_repeated_tasks(self):
        with self.assertRaises(SystemExit):
            self.launch("--tasks", "ant", "ant")
        self.runs.mkdir()
        for item in ("evidence.json", "summary.csv"):
            output = self.runs / item
            output.write_text("keep", encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.launch("--tasks", "ant")
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")
            output.unlink()
        self.execute.assert_not_called()

    def test_stop_on_first_failed_subprocess(self):
        self.execute.side_effect = subprocess.CalledProcessError(1, ["run.py"])
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch()
        self.execute.assert_called_once()


if __name__ == "__main__":
    unittest.main()
