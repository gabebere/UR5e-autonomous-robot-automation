import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ASSETS = all((ROOT / path).is_file() for path in (
    'vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml',
    'vendor/mujoco_menagerie/robotiq_2f85/2f85.xml'))
HAS_SIM = importlib.util.find_spec('mujoco') is not None and ASSETS


@unittest.skipUnless(HAS_SIM, 'Requires MuJoCo and both external arm/gripper models')
class GripperIntegrationTests(unittest.TestCase):
    def test_free_object_and_only_internal_gripper_equalities(self):
        import mujoco
        from ur5e_portfolio.pick_place import build_scene, PickPlacePolicy
        model = build_scene()
        data = mujoco.MjData(model)
        policy = PickPlacePolicy(model, data)
        self.assertEqual(int(model.joint('object_free').type[0]), int(mujoco.mjtJoint.mjJNT_FREE))
        self.assertGreater(model.nq, 6)
        self.assertEqual(len(policy.arm.qpos), 6)
        self.assertEqual(model.nu, 7)
        self.assertEqual(model.neq, 3)
        for i, equality_type in enumerate(model.eq_type):
            if int(equality_type) in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
                self.assertTrue(model.body(model.eq_obj1id[i]).name.startswith('gripper/'))
                self.assertTrue(model.body(model.eq_obj2id[i]).name.startswith('gripper/'))
            else:
                self.assertEqual(int(equality_type), int(mujoco.mjtEq.mjEQ_JOINT))
                self.assertTrue(model.joint(model.eq_obj1id[i]).name.startswith('gripper/'))
                self.assertTrue(model.joint(model.eq_obj2id[i]).name.startswith('gripper/'))
        np.testing.assert_array_equal(model.actuator_ctrlrange[policy.grip_actuator], [0, 255])
        self.assertGreater(sum(model.body_mass[i] for i in range(model.nbody) if model.body(i).name.startswith('gripper/')), 0.8)
        self.assertAlmostEqual(model.body_mass[model.body('object').id], 0.06)

    def test_tcp_offset_and_adjusted_jacobian_match_simulator(self):
        import mujoco
        from ur5e_portfolio.pick_place import build_scene, PickPlacePolicy
        from ur5e_portfolio.kinematics import forward_kinematics, geometric_jacobian
        model = build_scene()
        data = mujoco.MjData(model)
        policy = PickPlacePolicy(model, data)
        np.testing.assert_allclose(policy.offset, [0, 0, 0.1558], atol=1e-12, rtol=0)
        for shift in (np.zeros(6), np.array([0.1, 0.2, -0.1, 0.1, -0.15, 0.1])):
            q = policy.command + shift
            data.qpos[policy.arm.qpos] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            pose = forward_kinematics(q)
            offset = pose[:3, :3] @ policy.offset
            np.testing.assert_allclose(pose[:3, 3] + offset, data.site('gripper/pinch').xpos, atol=1e-12, rtol=0)
            j = geometric_jacobian(q)
            jp = j[:3] + np.cross(j[3:].T, offset).T
            simulator_jp = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, simulator_jp, None, model.site('gripper/pinch').id)
            np.testing.assert_allclose(jp, simulator_jp[:, policy.arm.dofs], atol=1e-12, rtol=0)

    def test_command_closes_and_reopens_physical_finger_linkages(self):
        import mujoco
        from ur5e_portfolio.pick_place import build_scene, PickPlacePolicy
        model = build_scene()
        data = mujoco.MjData(model)
        policy = PickPlacePolicy(model, data)
        def gap():
            return np.linalg.norm(data.geom('gripper/left_pad1').xpos - data.geom('gripper/right_pad1').xpos)
        gaps = []
        for command in (0, 255, 0):
            data.ctrl[policy.grip_actuator] = command
            for _ in range(1000):
                mujoco.mj_step(model, data)
            gaps.append(gap())
        self.assertGreater(gaps[0] - gaps[1], 0.04)
        self.assertGreater(gaps[2] - gaps[1], 0.04)
        self.assertFalse(any(w.number for w in data.warning))

    def test_invalid_timestep_rejected(self):
        from ur5e_portfolio.pick_place import build_scene
        for timestep in (0, -0.001, np.nan, 0.003):
            with self.assertRaises(ValueError):
                build_scene(timestep=timestep)


@unittest.skipUnless(HAS_SIM, 'Requires MuJoCo and both external arm/gripper models')
class ContactManipulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ur5e_portfolio.pick_place import run_trial
        cls.nominal_rows, cls.nominal = run_trial(False, True)
        cls.no_retry_rows, cls.no_retry = run_trial(True, False)
        cls.retry_rows, cls.retry = run_trial(True, True)

    def test_nominal_sustained_lift_transport_release_and_supported_placement(self):
        r = self.nominal
        self.assertTrue(r['success'], r)
        self.assertTrue(r['lift_verified'])
        self.assertGreaterEqual(r['lift_verification_duration_s'], 1)
        self.assertTrue(r['transport_retained'])
        self.assertGreaterEqual(r['peak_object_lift_m'], 0.05)
        self.assertGreater(r['bilateral_lift_contact_samples'], 1000)
        self.assertLess(r['placement_error_m'], 0.02)
        self.assertEqual(r['unexpected_table_contacts'], 0)
        self.assertEqual(r['joint_limit_violation_samples'], 0)
        self.assertFalse(any(r['warning_counts']))
        self.assertLess(r['max_pad_object_penetration_m'], 0.002)
        last = self.nominal_rows[-1]
        self.assertEqual(last['gripper_command_0_255'], 0)
        self.assertEqual(last['bilateral_pad_contact'], 0)
        self.assertEqual(last['object_supported_by_table'], 1)

    def test_displaced_object_fails_verification_when_retry_disabled(self):
        self.assertFalse(self.no_retry['success'])
        self.assertFalse(self.no_retry['lift_verified'])
        self.assertEqual(self.no_retry['failure_reason'], 'object_did_not_lift')
        self.assertEqual(self.no_retry['attempts'], 1)
        self.assertEqual(self.no_retry['unexpected_table_contacts'], 0)

    def test_single_retry_reacquires_object_and_completes_task(self):
        r = self.retry
        self.assertTrue(r['success'], r)
        self.assertEqual(r['attempts'], 2)
        self.assertLess(r['duration_s'], 30)
        self.assertLess(r['placement_error_m'], 0.02)
        self.assertEqual(r['unexpected_table_contacts'], 0)
        self.assertTrue(any(event['to'] == 'RECOVER_OPEN' and event['reason'] == 'object_did_not_lift' for event in r['events']))

    def test_retry_modes_share_identical_initial_failed_attempt(self):
        failure_time = self.no_retry_rows[-1]['time_s']
        for a, b in zip(self.no_retry_rows, self.retry_rows):
            if a['time_s'] >= failure_time:
                break
            for key in ('object_x_m', 'object_y_m', 'object_z_m', 'tcp_x_m', 'tcp_y_m', 'tcp_z_m'):
                self.assertEqual(a[key], b[key])


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(HAS_SIM, 'Requires MuJoCo and external models')
class SensorPolicyTests(unittest.TestCase):
    def test_complete_dropout_fails_with_bounded_time(self):
        from ur5e_portfolio.pick_place import run_trial
        from ur5e_portfolio.sensing import SensorConfig
        _, report = run_trial(sensor_config=SensorConfig(dropout_probability=1))
        self.assertFalse(report['success'])
        self.assertEqual(report['failure_reason'], 'object_sensor_unavailable')
        self.assertLess(report['duration_s'], 0.6)

    def test_lift_decision_uses_observation_even_when_truth_differs(self):
        import mujoco
        from types import SimpleNamespace
        from ur5e_portfolio.pick_place import build_scene, PickPlacePolicy
        from ur5e_portfolio.sensing import ObjectObservation
        m = build_scene(); d = mujoco.MjData(m); p = PickPlacePolicy(m, d, retry=False)
        # Only time is available here: any direct body/qvel/contact access fails.
        p.state = 'LIFT'; p.state_start = 1
        p.target = np.array([0, 0, 0.3])
        p.observation = ObjectObservation(2, 2, (0, 0, 0.3), (0, 0, 0))
        p._task_update(m, SimpleNamespace(time=2), p.target.copy(), 0)
        self.assertEqual(p.state, 'VERIFY_LIFT')
        # Real block remains on the table; policy is deliberately fooled by observation.
        self.assertLess(d.body('object').xpos[2], .25)

    def test_noisy_displaced_recovery_and_ablation(self):
        from ur5e_portfolio.pick_place import run_trial
        from ur5e_portfolio.sensing import noisy_config
        for retry in (False, True):
            _, report = run_trial(displaced=True, retry=retry, sensor_config=noisy_config(0))
            self.assertEqual(report['success'], retry, report)
            self.assertEqual(report['attempts'], 2 if retry else 1)
            self.assertGreater(report['sensor_dropped'], 0)
