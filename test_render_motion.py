"""Validate motion figure geometry without loading Blender, USD or Isaac Sim."""

from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from render_motion import graduations, handle_target, sample_frames, track_view


class SequenceTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "replay.json"
        replay = {
            "task": "ant", "sample_period": 1 / 30, "links": [["robot", "torso"]],
            "poses": [[[float(i), 0, 0, 0, 0, 0, 1]] for i in range(4)],
        }
        self.path.write_text(json.dumps(replay), encoding="utf-8")

    def test_snap_to_records_without_interpolation(self):
        task, frames = sample_frames(self.path, [0., .029, .099])
        self.assertEqual(task, "ant")
        self.assertEqual([f[1] for f in frames], [0, 1, 3])
        self.assertEqual([f[3]["robot", "torso"][0] for f in frames], [0., 1., 3.])
        self.assertAlmostEqual(frames[1][2], 1 / 30)

    def test_time_errors(self):
        for times in ([], [0], [0, .001], [.1, 0], [0, .11], [0, float("nan")]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                sample_frames(self.path, times)

    def test_metric_ruler(self):
        ticks = list(graduations(-1.01, .59))
        np.testing.assert_allclose([x for x, _, _ in ticks], np.arange(-10, 6) / 10)
        self.assertGreater(ticks[0][1], ticks[5][1])
        self.assertGreater(ticks[5][1], ticks[6][1])
        self.assertEqual(ticks[0][1:], ticks[10][1:])

    def test_handle_camera_uses_rotated_local_target(self):
        poses = {("cabinet", "drawer_handle_top"): np.array([.7485, 0., .7172, 0., 0., 1., 0.])}
        np.testing.assert_allclose(handle_target(poses), [.4435, 0., .7272])
        poses["cabinet", "drawer_handle_top"][0] -= .35
        np.testing.assert_allclose(handle_target(poses), [.0935, 0., .7272])

    def test_camera_covers_all_bounds_and_ruler(self):
        corners = np.array(list(product([-3.5, 4.], [-.4, .8], [0., 1.9])))
        for tilt, yaw in ((12, 17), (38, 0), (65, -57)):
            target, view, width, height, (lo, hi, y) = track_view(corners, tilt, yaw)
            right = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw)), 0.])
            up = np.cross(view, right)
            points = np.vstack((corners, [lo, y, 0], [hi, y, 0])) - target
            self.assertAlmostEqual(np.linalg.norm(up), 1.)
            self.assertLess(np.max(abs(points @ right)), width / 2)
            self.assertLess(np.max(abs(points @ up)), height / 2)


if __name__ == "__main__":
    unittest.main()
