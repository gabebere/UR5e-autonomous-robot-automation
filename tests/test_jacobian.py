import importlib.util
from pathlib import Path
import unittest

import numpy as np

from ur5e_portfolio.kinematics import forward_kinematics, geometric_jacobian
from ur5e_portfolio.jacobian_experiment import finite_difference_jacobian


SCENE = Path(__file__).resolve().parents[1] / 'vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml'
HAS_SIM = importlib.util.find_spec('mujoco') is not None and SCENE.is_file()


class JacobianMathTests(unittest.TestCase):
    def test_matches_central_differences_in_world_axes(self):
        rng = np.random.default_rng(17)
        for q in rng.uniform(-2, 2, size=(20, 6)):
            np.testing.assert_allclose(geometric_jacobian(q), finite_difference_jacobian(q), atol=1e-8, rtol=0)

    def test_first_column_and_last_joint_geometry(self):
        q = np.array([0.2, -0.4, 0.8, 0.3, -0.7, 0.1])
        j = geometric_jacobian(q)
        position = forward_kinematics(q)[:3, 3]
        np.testing.assert_allclose(j[:3, 0], [-position[1], position[0], 0], atol=1e-14)
        np.testing.assert_allclose(j[3:, 0], [0, 0, 1], atol=1e-14)
        np.testing.assert_allclose(j[:3, -1], 0, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(j[3:], axis=0), 1, atol=1e-14)

    def test_halving_step_reduces_linearization_error_quadratically(self):
        q = np.array([0.2, -0.4, 0.8, 0.3, -0.7, 0.1])
        direction = np.array([0.3, -0.2, 0.15, 0.1, -0.1, 0.2])
        position = forward_kinematics(q)[:3, 3]
        velocity = geometric_jacobian(q)[:3] @ direction
        errors = [np.linalg.norm(forward_kinematics(q + h * direction)[:3, 3] - position - h * velocity)
                  for h in (0.01, 0.005)]
        self.assertGreater(errors[0], 1e-10)
        self.assertLess(errors[1], 0.3 * errors[0])

    def test_singular_and_regular_configurations(self):
        self.assertLess(np.linalg.matrix_rank(geometric_jacobian(np.zeros(6)), tol=1e-10), 6)
        self.assertEqual(np.linalg.matrix_rank(geometric_jacobian([0.2, -0.4, 0.8, 0.3, -0.7, 0.1]), tol=1e-10), 6)

    def test_invalid_inputs_are_rejected(self):
        for q in ([0] * 5, [np.nan] * 6):
            with self.assertRaises(ValueError):
                geometric_jacobian(q)
        for step in (0, -1e-6, np.inf):
            with self.assertRaises(ValueError):
                finite_difference_jacobian(np.zeros(6), step)


@unittest.skipUnless(HAS_SIM, 'Requires MuJoCo and Menagerie assets')
class JacobianAgainstMuJoCoTests(unittest.TestCase):
    def test_both_blocks_match_mujoco_at_seeded_and_singular_poses(self):
        import mujoco
        from ur5e_portfolio.simulation import ArmMapping
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        arm = ArmMapping.from_model(model)
        ranges = model.jnt_range[arm.joints]
        rng = np.random.default_rng(42)
        for q in [np.zeros(6), *rng.uniform(ranges[:, 0], ranges[:, 1], size=(100, 6))]:
            data.qpos[arm.qpos] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jacp, jacr, model.site('attachment_site').id)
            expected = np.vstack((jacp[:, arm.dofs], jacr[:, arm.dofs]))
            np.testing.assert_allclose(geometric_jacobian(q), expected, atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
