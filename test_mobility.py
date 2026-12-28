"""CPU checks for the locomotion survival decomposition."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import mobility


def trials():
    rows = []
    for seed in (2027, 2028):
        for env in range(4):
            for condition in ("nominal", "delay", "ablation"):
                fell = {"nominal": env >= 2, "delay": env in (1, 3), "ablation": True}[condition]
                steps = 960 if not fell or env == 3 else 22
                row = dict(task="ant", seed=seed, env_id=env, condition=condition,
                           success=not fell, steps=steps, terminated=fell, truncated=steps == 960,
                           displacement_m=10.0 if condition == "nominal" else [6.0, -2.0, 12.0, 8.0][env],
                           lateral_m=(-1 if seed == 2027 else 1) * (2 if condition == "nominal" else 5))
                row["return"] = 1.0
                rows.append(row)
    return rows


class MobilityTests(unittest.TestCase):
    def test_strata_recover_full_contrast(self):
        rows = trials()
        result = mobility.decompose(rows, "ant")
        self.assertEqual(result, mobility.decompose(rows[::-1], "ant"))
        self.assertEqual(result["pairs"], 8)
        self.assertEqual(result["clusters"], 4)
        delay = result["contrasts"]["delay"]
        self.assertEqual(delay["mean_change_m"], -4)
        for key, delta in (("survive_survive", -4), ("survive_fall", -12), ("fall_survive", 2), ("fall_fall", -2)):
            row = delay["strata"][key]
            self.assertEqual(row["count"], 2)
            self.assertEqual(row["mean_change_m"], delta)
            self.assertEqual(row["contribution_m"], delta / 4)
        matched = delay["paired_survivors"]
        self.assertEqual(matched["count"], 2)
        self.assertEqual(matched["nominal"], {"forward_m": 10, "abs_lateral_m": 2})
        self.assertEqual(matched["intervention"], {"forward_m": 6, "abs_lateral_m": 5})

    def test_weight_by_number_of_pairs(self):
        rows = [row for row in trials() if row["env_id"] < 3]
        for row in rows:
            if row["env_id"] == 1 and row["condition"] == "delay":
                row.update(steps=960, truncated=True, terminated=False, success=True)
        delay = mobility.decompose(rows, "ant")["contrasts"]["delay"]
        self.assertEqual(delay["strata"]["survive_survive"]["count"], 4)
        self.assertAlmostEqual(delay["strata"]["survive_survive"]["contribution_m"], -16 / 3)
        self.assertAlmostEqual(delay["mean_change_m"], -14 / 3)

    def test_empty_group_does_not_imply_zero_change(self):
        result = mobility.decompose(trials(), "ant")
        ablated = result["contrasts"]["ablation"]
        self.assertIsNone(ablated["paired_survivors"]["intervention"]["forward_m"])
        self.assertIsNone(ablated["strata"]["survive_survive"]["mean_change_m"])
        self.assertEqual(ablated["strata"]["survive_survive"]["contribution_m"], 0)
        self.assertIn("n/a", mobility.markdown(result))
        json.dumps(result, allow_nan=False)

    def test_validate_pairs_and_termination(self):
        rows = trials()
        for broken in (rows[1:], rows + rows[:1], [dict(rows[0], terminated=True)] + rows[1:],
                       [dict(rows[0], truncated=False)] + rows[1:]):
            with self.assertRaises(ValueError):
                mobility.decompose(broken, "ant")
        with self.assertRaises(ValueError):
            mobility.decompose(rows, "franka")

    def test_audit_metadata_catches_missing_batch(self):
        metadata = dict(task="ant", reset_seeds=[2027, 2028, 2029], num_envs=4)
        with patch.object(Path, "is_file", return_value=True):
            with patch.object(Path, "read_text", side_effect=[json.dumps(trials()), json.dumps(metadata)]):
                with self.assertRaisesRegex(ValueError, "Reset seeds"):
                    mobility.summarize("episodes.json", "ant")


if __name__ == "__main__":
    unittest.main()
