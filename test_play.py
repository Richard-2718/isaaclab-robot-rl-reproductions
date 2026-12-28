"""Check that the desktop menu follows local task records and verifies a saved digest."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from play import command


class MenuTests(unittest.TestCase):
    def test_selects_final_checkpoint_and_detects_drift(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            train = root / "ant/train"
            train.mkdir(parents=True)
            model = train / "model_9.pt"
            model.write_bytes(b"sample")
            cfg = {"task": "ant", "iterations": 10, "checkpoint": model.name,
                   "checkpoint_sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
            (train / "training.json").write_text(json.dumps(cfg), encoding="utf-8")
            self.assertEqual(command("ant", root)[1:], ["run.py", "ant", "--watch", str(model.resolve())])
            model.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                command("ant", root)

    def test_drawer_is_separate(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "franka/search/policy.json"
            path.parent.mkdir(parents=True)
            path.write_text("{}", encoding="utf-8")
            self.assertEqual(command("search", root)[1:], ["drawer_search.py", "--watch", str(path.resolve())])
