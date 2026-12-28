"""CPU-only checks for the audit report using synthetic episodes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import suite_report as report
import test_verify_suite as fixture


class TestReport(unittest.TestCase):
    def test_seed_statistics_and_paired_units(self):
        # Three training replicates, each evaluated on two matched episode IDs.
        values = np.array([[[0], [0]], [[100], [0]], [[100], [100]]], dtype=float)
        means = report.table({"A": values}, ("Held (%)",))
        self.assertIn("0.00 (0/2) | 50.00 (1/2) | 100.00 (2/2) | 50.00 | 50.00 | 0.00 to 100.00", means)
        contrast = report.table({"A - B": values - 100}, ("Held (%)",), True)
        self.assertIn("Held (pp) | -100.00 | -50.00 | 0.00 | -50.00 | 50.00", contrast)

    def test_prefix_threshold_in_simulator_precision(self):
        row = dict(task="franka", held_open=True, success=True, final_opening_m=.36, peak_opening_m=.39,
                   prefix_peak_m=float(np.float32(.3)), handoff_m=.23)
        self.assertEqual(report.measures(row), (100, 100, 36, 39, 0, 23))
        row["prefix_peak_m"] = .30001
        self.assertEqual(report.measures(row)[4], 100)

    @patch.object(report.checks, "TEST_SIZE", 1)
    def test_full_report_and_cross_budget_warning(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for seed in report.SEEDS:
                folder = root / f"seed_{seed}"
                for task in ("ant", "humanoid"):
                    fixture.walker(folder / task, task, seed)
                fixture.drawer(folder / "franka", seed)
            text = report.report(root)
            self.assertIn("Reset state hashes match in all 27 condition blocks", text)
            self.assertIn("trained - continue | Held (pp)", text)
            self.assertIn("trained - fast | Held (pp)", text)
            self.assertIn("Nominal repeat on reset 2027", text)
            self.assertIn("42 (0.1, 0.1)", text)
            self.assertEqual(set(report.DRAWER), set(report.checks.CONTROLLERS))

            # Mismatched signatures must trigger a warning while preserving seed-level changes.
            early = report.panel(root, "humanoid/early")
            final = report.panel(root, "humanoid")
            final[1][0]["reset_checks"][0]["reset_sha256"] = "d" * 64
            final[0]["nominal"][:, :, 0] += 2.5
            changes = report.budget_comparison(early, final)
            self.assertIn("Reset mismatch", changes)
            self.assertIn("42/2027/nominal", changes)
            self.assertIn("nominal | Forward (m) | 2.50 | 2.50 | 2.50 | 2.50 | 0.00", changes)

            # The report must fail verification before producing any estimates.
            (folder / "franka/train/policy.pt").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
                report.report(root)
