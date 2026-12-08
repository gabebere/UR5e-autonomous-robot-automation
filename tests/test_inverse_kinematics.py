import importlib.util
from pathlib import Path
import unittest

import numpy as np

from ur5e_portfolio.inverse_kinematics import solve_position_ik
from ur5e_portfolio.kinematics import forward_kinematics


HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
LOWER, UPPER = np.full(6, -3.0), np.full(6, 3.0)


class PositionIKTests(unittest.TestCase):
    def test_target_already_reached_takes_no_update(self):
        target = forward_kinematics(HOME)[:3, 3]
        result = solve_position_ik(HOME, target, LOWER, UPPER)
        self.assertTrue(result.converged)
        self.assertEqual(len(result.path_rad), 1)
        np.testing.assert_array_equal(result.q, HOME)

    def test_upward_target_converges_with_bounded_monotonic_updates(self):
        target = forward_kinematics(HOME)[:3, 3] + [0, 0, 0.05]
        result = solve_position_ik(HOME, target, LOWER, UPPER, tolerance_m=1e-6)
        self.assertTrue(result.converged, result.reason)
        self.assertLessEqual(result.errors_m[-1], 1e-6)
        self.assertTrue(np.all(np.diff(result.errors_m) < 0))
        self.assertTrue(np.all(result.path_rad >= LOWER))
        self.assertTrue(np.all(result.path_rad <= UPPER))
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(result.path_rad, axis=0), axis=1)), 0.1 + 1e-12)

    def test_small_seeded_reachable_targets_converge(self):
        rng = np.random.default_rng(12)
        for goal in HOME + rng.uniform(-0.15, 0.15, size=(10, 6)):
            target = forward_kinematics(goal)[:3, 3]
            result = solve_position_ik(HOME, target, LOWER, UPPER)
            self.assertTrue(result.converged, result.reason)
            self.assertLessEqual(np.linalg.norm(forward_kinematics(result.q)[:3, 3] - target), 1e-5)

    def test_singular_start_keeps_updates_finite_and_bounded(self):
        initial = np.zeros(6)
        target = forward_kinematics(initial)[:3, 3] + [0, 0, 0.01]
        result = solve_position_ik(initial, target, LOWER, UPPER)
        self.assertTrue(np.all(np.isfinite(result.path_rad)))
        self.assertTrue(result.converged, result.reason)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(result.path_rad, axis=0), axis=1)), 0.1 + 1e-12)

    def test_far_target_reports_failure_instead_of_success(self):
        result = solve_position_ik(HOME, [10, 10, 10], LOWER, UPPER, max_iterations=40)
        self.assertFalse(result.converged)
        self.assertLessEqual(len(result.path_rad), 41)
        self.assertGreater(result.errors_m[-1], 1)
        self.assertTrue(np.all(np.isfinite(result.path_rad)))

    def test_locked_joints_report_stalling(self):
        target = forward_kinematics(HOME)[:3, 3] + [0, 0, 0.05]
        result = solve_position_ik(HOME, target, HOME, HOME)
        self.assertFalse(result.converged)
        self.assertEqual(result.reason, 'stalled_at_limits_or_local_geometry')
        np.testing.assert_array_equal(result.q, HOME)

    def test_iteration_budget_is_respected(self):
        target = forward_kinematics(HOME)[:3, 3] + [0, 0, 0.2]
        result = solve_position_ik(HOME, target, LOWER, UPPER, max_iterations=1, max_step_rad=0.01)
        self.assertFalse(result.converged)
        self.assertEqual(result.reason, 'iteration_budget_exhausted')
        self.assertEqual(len(result.path_rad), 2)

    def test_invalid_inputs_are_rejected(self):
        for kwargs in ({'damping': 0}, {'max_step_rad': -1}, {'tolerance_m': np.nan},
                       {'max_iterations': 0}, {'max_iterations': 2.5}):
            with self.assertRaises(ValueError):
                solve_position_ik(HOME, [0, 0, 0.5], LOWER, UPPER, **kwargs)
        for q, target, lower, upper in (([0] * 5, [0, 0, 0], LOWER, UPPER),
                                         (HOME, [np.nan, 0, 0], LOWER, UPPER),
                                         (HOME, [0, 0, 0], UPPER, LOWER),
                                         (HOME, [0, 0, 0], np.zeros(6), UPPER)):
            with self.assertRaises(ValueError):
                solve_position_ik(q, target, lower, upper)


SCENE = Path(__file__).resolve().parents[1] / 'vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml'


@unittest.skipUnless(importlib.util.find_spec('mujoco') is not None and SCENE.is_file(), 'Requires MuJoCo and assets')
class PositionIKMuJoCoTests(unittest.TestCase):
    def test_solution_reaches_same_target_in_simulator_geometry(self):
        import mujoco
        from ur5e_portfolio.simulation import ArmMapping
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        arm = ArmMapping.from_model(model)
        arm.reset_home(model, data)
        initial = data.qpos[arm.qpos].copy()
        target = data.site('attachment_site').xpos.copy() + [0, 0, 0.05]
        lower = np.maximum(model.jnt_range[arm.joints, 0], model.actuator_ctrlrange[arm.actuators, 0])
        upper = np.minimum(model.jnt_range[arm.joints, 1], model.actuator_ctrlrange[arm.actuators, 1])
        result = solve_position_ik(initial, target, lower, upper)
        self.assertTrue(result.converged, result.reason)
        data.qpos[arm.qpos] = result.q
        mujoco.mj_kinematics(model, data)
        self.assertLessEqual(np.linalg.norm(data.site('attachment_site').xpos - target), 1e-5)


if __name__ == '__main__':
    unittest.main()
