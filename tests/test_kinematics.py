import importlib.util
from pathlib import Path
import unittest

import numpy as np

from ur5e_portfolio.kinematics import axis_rotation, chain_transforms, forward_kinematics


SCENE = Path(__file__).resolve().parents[1] / "vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml"
HAS_SIM = importlib.util.find_spec("mujoco") is not None and SCENE.is_file()


class KinematicsMathTests(unittest.TestCase):
    def test_right_hand_rotation_and_normalized_axis(self):
        np.testing.assert_allclose(axis_rotation([0, 0, 7], np.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-14)

    def test_rotation_inverse_and_rigid_transform_properties(self):
        r = axis_rotation([1, 2, -3], 0.7)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(r.T, axis_rotation([1, 2, -3], -0.7), atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(r), 1)
        for t in chain_transforms([0.2, -0.4, 0.8, 0.3, -0.7, 0.1]).values():
            np.testing.assert_array_equal(t[3], [0, 0, 0, 1])
            np.testing.assert_allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-14)
            self.assertAlmostEqual(np.linalg.det(t[:3, :3]), 1)

    def test_base_rotation_moves_tool_on_horizontal_circle(self):
        q = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
        before = forward_kinematics(q)
        q[0] += 0.2
        after = forward_kinematics(q)
        rz = axis_rotation([0, 0, 1], 0.2)
        np.testing.assert_allclose(after[:3, 3], rz @ before[:3, 3], atol=1e-14)
        np.testing.assert_allclose(after[:3, :3], rz @ before[:3, :3], atol=1e-14)

    def test_last_joint_rotates_orientation_but_not_this_sites_position(self):
        q = np.array([0.2, -0.4, 0.8, 0.3, -0.7, 0.1])
        before = forward_kinematics(q)
        q[-1] += 0.5
        after = forward_kinematics(q)
        np.testing.assert_allclose(after[:3, 3], before[:3, 3], atol=1e-14)
        self.assertGreater(np.linalg.norm(after[:3, :3] - before[:3, :3]), 0.1)

    def test_full_revolutions_preserve_pose(self):
        q = np.array([0.2, -0.4, 0.8, 0.3, -0.7, 0.1])
        expected = forward_kinematics(q)
        for i in range(6):
            wrapped = q.copy()
            wrapped[i] += 2 * np.pi
            np.testing.assert_allclose(forward_kinematics(wrapped), expected, atol=1e-14)

    def test_rejects_invalid_inputs(self):
        for q in ([0] * 5, [0] * 7, [np.nan] * 6, [[0] * 6]):
            with self.assertRaises(ValueError):
                forward_kinematics(q)
        for axis, angle in (([0, 0, 0], 0), ([1, 0], 0), ([1, 0, 0], np.inf), ([1, 0, 0], [0])):
            with self.assertRaises(ValueError):
                axis_rotation(axis, angle)


@unittest.skipUnless(HAS_SIM, "Requires MuJoCo and Menagerie assets")
class KinematicsAgainstMuJoCoTests(unittest.TestCase):
    def test_all_frames_match_model_at_named_and_seeded_poses(self):
        import mujoco
        from ur5e_portfolio.simulation import ArmMapping
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        arm = ArmMapping.from_model(model)
        data = mujoco.MjData(model)
        arm.reset_home(model, data)
        home = data.qpos[arm.qpos].copy()
        rng = np.random.default_rng(42)
        ranges = model.jnt_range[arm.joints]
        configurations = [np.zeros(6), home, home + [0.25, 0.10, -0.15, 0.10, 0.15, -0.10]]
        configurations.extend(rng.uniform(ranges[:, 0], ranges[:, 1], size=(100, 6)))
        for q in configurations:
            data.qpos[arm.qpos] = q
            mujoco.mj_kinematics(model, data)
            for name, transform in chain_transforms(q).items():
                actual = data.site(name) if name == 'attachment_site' else data.body(name)
                with self.subTest(q=q.tolist(), frame=name):
                    np.testing.assert_allclose(transform[:3, 3], actual.xpos, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(transform[:3, :3], actual.xmat.reshape(3, 3), atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
