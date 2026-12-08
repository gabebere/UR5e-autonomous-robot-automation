"""Physical baseline checks; skipped when optional simulator/assets are absent."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


SCENE = Path(__file__).resolve().parents[1] / "vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml"
HAS_SIM = importlib.util.find_spec("mujoco") is not None and SCENE.is_file()


@unittest.skipUnless(HAS_SIM, "Requires MuJoCo and downloaded Menagerie UR5e assets")
class UR5eSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco
        from ur5e_portfolio.simulation import ArmMapping
        from ur5e_portfolio.joint_tracking import run_tracking
        cls.mujoco = mujoco
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE))
        cls.arm = ArmMapping.from_model(cls.model)
        cls.arrays, cls.report = run_tracking(SCENE)

    def test_home_reset_is_repeatable_after_motion(self):
        data = self.mujoco.MjData(self.model)
        self.arm.reset_home(self.model, data)
        initial = [data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()]
        data.ctrl[self.arm.actuators] += 0.1
        for _ in range(200):
            self.mujoco.mj_step(self.model, data)
        self.assertGreater(data.time, 0)
        self.arm.reset_home(self.model, data)
        for before, after in zip(initial, (data.qpos, data.qvel, data.ctrl)):
            np.testing.assert_array_equal(before, after)
        self.assertEqual(data.time, 0)

    def test_rejects_out_of_range_and_invalid_commands(self):
        for command in ([0] * 5, [np.nan] * 6, [100] * 6):
            with self.assertRaises(ValueError):
                self.arm.validate_reference(self.model, command)

    def test_ten_second_home_hold_remains_finite_and_contact_free(self):
        data = self.mujoco.MjData(self.model)
        self.arm.reset_home(self.model, data)
        for _ in range(round(10 / self.model.opt.timestep)):
            self.mujoco.mj_step(self.model, data)
            self.assertTrue(np.all(np.isfinite(data.qpos)))
            self.assertTrue(np.all(np.isfinite(data.qvel)))
            self.assertTrue(np.all(np.isfinite(data.qacc)))
            self.assertEqual(data.ncon, 0)
        self.assertAlmostEqual(data.time, 10)
        self.assertFalse(any(w.number for w in data.warning))

    def test_rejects_incorrect_actuator_semantics(self):
        from ur5e_portfolio.simulation import ArmMapping
        model = self.mujoco.MjModel.from_xml_path(str(SCENE))
        model.actuator_gear[self.arm.actuators[0], 0] = 2
        with self.assertRaises(ValueError):
            ArmMapping.from_model(model)

    def test_motion_tracks_without_contacts_limits_or_saturation(self):
        self.assertTrue(self.report["passed"], self.report)
        self.assertEqual(len(self.arrays["time_s"]), 2501)
        self.assertEqual(self.arrays["time_s"][-1], 5.0)
        np.testing.assert_allclose(self.arrays["qdot_ref_rad_s"][[0, -1]], 0, atol=1e-12)
        for value in self.arrays.values():
            self.assertTrue(np.all(np.isfinite(value)))

    def test_repeated_trial_is_deterministic(self):
        from ur5e_portfolio.joint_tracking import run_tracking
        repeated, _ = run_tracking(SCENE)
        for key in self.arrays:
            np.testing.assert_array_equal(self.arrays[key], repeated[key])

    def test_tracking_metrics_are_consistent_at_half_timestep(self):
        from ur5e_portfolio.joint_tracking import run_tracking
        _, refined = run_tracking(SCENE, timestep=0.001)
        self.assertTrue(refined["passed"], refined)
        for key in ("moving_rmse_rad", "final_window_max_abs_error_rad"):
            np.testing.assert_allclose(self.report["metrics"][key], refined["metrics"][key], atol=0.001, rtol=0)

    def test_invalid_timestep_is_rejected(self):
        from ur5e_portfolio.joint_tracking import run_tracking
        for timestep in (0, -0.001, np.nan, 0.003):
            with self.assertRaises(ValueError):
                run_tracking(SCENE, timestep=timestep)


if __name__ == "__main__":
    unittest.main()
