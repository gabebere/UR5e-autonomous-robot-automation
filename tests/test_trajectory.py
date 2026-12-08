import unittest

import numpy as np

from ur5e_portfolio.trajectory import quintic_joint_trajectory


class QuinticTrajectoryTests(unittest.TestCase):
    def test_boundary_conditions_and_endpoint_holds(self):
        start, goal = [-1, 2, 0], [2, -2, 1]
        q, v, a = quintic_joint_trajectory(start, goal, 2, [-1, 0, 2, 3])
        np.testing.assert_allclose(q, [start, start, goal, goal])
        np.testing.assert_allclose(v, 0, atol=1e-12)
        np.testing.assert_allclose(a, 0, atol=1e-12)

    def test_derivatives_against_central_differences(self):
        times = np.linspace(0.1, 1.9, 30)
        h = 1e-5
        args = ([0, 1], [1, -2], 2)
        q, v, a = quintic_joint_trajectory(*args, times)
        qm, vm, _ = quintic_joint_trajectory(*args, times - h)
        qp, vp, _ = quintic_joint_trajectory(*args, times + h)
        np.testing.assert_allclose(v, (qp - qm) / (2 * h), atol=1e-8)
        np.testing.assert_allclose(a, (vp - vm) / (2 * h), atol=1e-8)

    def test_duration_scaling_and_no_overshoot(self):
        times = np.linspace(0, 1, 101)
        q, v, a = quintic_joint_trajectory([0], [1], 1, times)
        q2, v2, a2 = quintic_joint_trajectory([0], [1], 2, 2 * times)
        np.testing.assert_allclose(q, q2)
        np.testing.assert_allclose(v, 2 * v2)
        np.testing.assert_allclose(a, 4 * a2)
        self.assertTrue(np.all(np.diff(q[:, 0]) >= 0))
        self.assertTrue(np.all((q >= 0) & (q <= 1)))

    def test_invalid_inputs(self):
        for start, goal, duration, times in (
            ([], [], 1, [0]),
            ([0], [1, 2], 1, [0]),
            ([0], [1], 0, [0]),
            ([0], [1], float('nan'), [0]),
            ([float('inf')], [1], 1, [0]),
            ([0], [1], 1, [float('nan')]),
            ([0], [1], 1, [[0]]),
        ):
            with self.subTest(inputs=(start, goal, duration, times)):
                with self.assertRaises(ValueError):
                    quintic_joint_trajectory(start, goal, duration, times)


if __name__ == "__main__":
    unittest.main()
