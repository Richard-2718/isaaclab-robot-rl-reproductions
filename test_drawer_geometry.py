"""Frame conventions and a geometric counterexample for the drawer objective."""

import unittest

import numpy as np

from drawer_geometry import best_axes, rotation


class FrameChecks(unittest.TestCase):
    def test_alignment_optimum_is_horizontal(self):
        approach, opening = best_axes([0, 0, 1, 0])
        np.testing.assert_allclose(approach, [0, -1, 0])
        np.testing.assert_allclose(opening, [1, 0, 0])
        # An ideal symmetric jaw pair needs vertical separation to straddle the handle.
        self.assertEqual(opening[2], 0)

    def test_front_grasp(self):
        front = rotation([0.5, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(front[:, 2], [1, 0, 0])
        np.testing.assert_allclose(front[:, 1], [0, 0, 1])
        np.testing.assert_allclose(front @ front.T, np.eye(3))

    def test_ambiguous_quaternion_sign_and_invalid_input(self):
        q = np.array([0, 0.6, 0.8, 0])
        np.testing.assert_allclose(rotation(q), rotation(-q))
        with self.assertRaises(ValueError):
            rotation([0, 0, 0, 0])
