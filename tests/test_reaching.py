import importlib.util
from pathlib import Path
import unittest

import numpy as np

from ur5e_portfolio.kinematics import axis_rotation, rotation_vector


class RotationVectorTests(unittest.TestCase):
    def test_zero_small_and_pi_rotation_roundtrips(self):
        for axis in ([1, 0, 0], [0, 0, 1], [1, -2, 3]):
            for angle in (0.0, 1e-9, 0.3, np.pi - 1e-6, np.pi):
                matrix = axis_rotation(axis, angle)
                vector = rotation_vector(matrix)
                magnitude = np.linalg.norm(vector)
                rebuilt = np.eye(3) if magnitude < 1e-15 else axis_rotation(vector, magnitude)
                np.testing.assert_allclose(matrix, rebuilt, atol=1e-8, rtol=0)

    def test_rejects_invalid_rotations(self):
        for matrix in (np.zeros((3, 3)), np.eye(2), np.diag([1, 1, -1]), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                rotation_vector(matrix)


SCENE = Path(__file__).resolve().parents[1] / 'vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml'


@unittest.skipUnless(importlib.util.find_spec('mujoco') is not None and SCENE.is_file(), 'Requires MuJoCo/assets')
class CartesianReachingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ur5e_portfolio.reaching import run_trial
        cls.updated_rows, cls.updated = run_trial(True, 'jump_and_push')
        cls.frozen_rows, cls.frozen = run_trial(False, 'jump_and_push')

    def test_retargeting_reaches_new_goal_while_frozen_reference_fails(self):
        self.assertTrue(self.updated['success'], self.updated)
        self.assertFalse(self.frozen['success'], self.frozen)
        self.assertGreater(self.frozen['final_position_error_m'], 0.08)
        self.assertLess(self.updated['final_position_error_m'], 0.002)
        self.assertLess(self.updated['retarget_settle_time_s'], 3.0)

    def test_force_pulse_causes_error_then_feedback_recovers(self):
        before = [r for r in self.updated_rows if 5.5 <= r['time_s'] < 6.0]
        during = [r for r in self.updated_rows if 6.0 <= r['time_s'] < 6.5]
        after = [r for r in self.updated_rows if 8.5 <= r['time_s'] <= 10.0]
        self.assertGreater(max(r['position_error_m'] for r in during), 0.002)
        self.assertGreater(max(r['position_error_m'] for r in during), max(r['position_error_m'] for r in before))
        self.assertLess(max(r['position_error_m'] for r in after), 0.002)
        self.assertTrue(any(r['external_force_x_N'] == 40 for r in during))

    def test_orientation_limits_contacts_and_warnings(self):
        self.assertLess(self.updated['final_orientation_error_rad'], np.deg2rad(2))
        self.assertEqual(self.updated['max_contacts'], 0)
        self.assertEqual(self.updated['joint_limit_violation_samples'], 0)
        self.assertEqual(self.updated['force_limit_samples'], 0)
        self.assertFalse(any(self.updated['warning_counts']))
        self.assertLess(self.updated['max_fk_disagreement_m'], 1e-12)

    def test_both_modes_are_identical_before_target_jump(self):
        for adaptive, frozen in zip(self.updated_rows, self.frozen_rows):
            if adaptive['time_s'] >= 3.0:
                break
            for key in ('tool_x_m', 'tool_y_m', 'tool_z_m', 'orientation_error_rad'):
                self.assertEqual(adaptive[key], frozen[key])

    def test_command_rate_at_controller_ticks_respects_bound(self):
        commands = np.array([[r[f'q{i+1}_command_rad'] for i in range(6)] for r in self.updated_rows])
        # 100 Hz controller, 500 Hz physics: inspect commands every five steps.
        rates = np.diff(commands[::5], axis=0) / 0.01
        self.assertLessEqual(np.max(np.abs(rates)), 0.4 + 1e-9)


if __name__ == '__main__':
    unittest.main()
