"""CPU-only tests for matched simulation episodes and cluster resampling."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

import statistics_report as report


def trials(task="ant"):
    rows = []
    for seed in (2027, 2028):
        for i in range(4):
            for condition in report.CONDITIONS:
                row = dict(task=task, seed=seed, env_id=i, condition=condition, steps=960, success=True)
                row["return"] = 5.0
                if task == "franka":
                    success = condition == "nominal" or (condition == "delay" and i < 3)
                    row.update(success=success, peak_opening_m=.35 if success else .30,
                               final_opening_m=.32 if success and i == 0 else .25,
                               held_open=success and i == 0, min_handle_distance_m=.012)
                else:
                    change = {"nominal": 0, "delay": -2, "ablation": i}[condition]
                    row.update(displacement_m=5 + i + change, lateral_m=(-1)**i)
                rows.append(row)
    return rows


def summarize(rows):
    with patch.object(Path, "read_text", return_value=json.dumps(rows)):
        return report.summarize("episodes.json", rows[0]["task"], [2027, 2028], 4)


class PairedTests(unittest.TestCase):
    def test_contrasts_reproducible_under_shuffle(self):
        rows = trials()
        result = summarize(rows)
        self.assertEqual(summarize(rows[::-1]), result)
        self.assertEqual(result["clusters"], 4)
        self.assertEqual(result["episodes_per_condition"], 8)
        self.assertEqual(result["means"]["nominal"]["Absolute lateral displacement (m)"], 1)
        self.assertEqual(result["means"]["nominal"]["Duration (s)"], 16)
        delay = result["primary_contrasts"]["delay"]
        self.assertEqual(delay["change"], -2)
        self.assertEqual(delay["interval_95"], [-2, -2])
        self.assertEqual(delay["lower_same_higher"], [8, 0, 0])
        self.assertEqual(result["primary_contrasts"]["ablation"]["change"], 1.5)

    def test_same_environment_stays_paired_across_resets(self):
        # Within each cluster the seed-specific effects cancel. Resampling
        # seed strata separately would falsely assign variance to this mean.
        rows = trials("humanoid")
        for row in rows:
            if row["seed"] == 2028 and row["condition"] == "ablation":
                row["displacement_m"] -= 2 * row["env_id"]
        result = summarize(rows)
        self.assertEqual(result["primary_contrasts"]["ablation"]["interval_95"], [0, 0])
        detail = result["primary_by_reset_seed"]
        self.assertGreater(detail["2027"]["ablation"], detail["2027"]["nominal"])
        self.assertLess(detail["2028"]["ablation"], detail["2028"]["nominal"])

    def test_drawer_percentage_points_and_units(self):
        result = summarize(trials("franka"))
        means = result["means"]["nominal"]
        self.assertEqual(means["Held open (%)"], 25)
        self.assertEqual(means["Peak opening (cm)"], 35)
        self.assertAlmostEqual(means["Closest handle distance (cm)"], 1.2)
        self.assertEqual(result["change_unit"], "percentage points")
        delay = result["primary_contrasts"]["delay"]
        self.assertEqual(delay["change"], -25)
        self.assertEqual(delay["lower_same_higher"], [2, 6, 0])
        self.assertEqual(result["primary_contrasts"]["ablation"]["change"], -100)
        self.assertIn("Gripper forced open", report.task_report(result))

    def test_reject_missing_or_duplicate_records(self):
        rows = trials()
        for broken in (rows[:-1], rows + rows[:1], rows[:-3], rows[:12], rows[3:12] + rows[15:]):
            with self.assertRaises(ValueError):
                summarize(broken)

    def test_reject_invalid_values(self):
        for key, bad in [("return", np.inf), ("env_id", 0.0), ("lateral_m", None), ("steps", 0),
                         ("displacement_m", np.nan), ("condition", "other"), ("success", 1)]:
            rows = trials()
            rows[-1][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(rows)
        for key, bad in [("success", False), ("final_opening_m", .42), ("min_handle_distance_m", -.1)]:
            rows = trials("franka")
            rows[0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(rows)

    def test_json_cli_matches_api(self):
        rows = trials()
        args = ["statistics_report.py", "--tasks", "ant", "--json", "--num-envs", "4", "--seeds", "2027", "2028"]
        output = io.StringIO()
        with patch.object(sys, "argv", args), patch.object(Path, "read_text", return_value=json.dumps(rows)):
            with redirect_stdout(output):
                report.main()
        self.assertEqual(json.loads(output.getvalue())["ant"], summarize(rows))


if __name__ == "__main__":
    unittest.main()
