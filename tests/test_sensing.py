import unittest
import numpy as np
from ur5e_portfolio.sensing import PositionSensor, SensorConfig, noisy_config


class PositionSensingTests(unittest.TestCase):
    def test_delivery_delay_sample_hold_and_age(self):
        calls = []
        sensor = PositionSensor(lambda: calls.append(1) or [1, 2, 3],
                                SensorConfig(rate_hz=10, latency_s=0.08))
        self.assertIsNone(sensor.observe(0))
        self.assertIsNone(sensor.observe(0.079))
        obs = sensor.observe(0.08)
        self.assertEqual(obs.captured_s, 0)
        self.assertEqual(obs.position_m, (1, 2, 3))
        self.assertIs(sensor.observe(0.09), obs)
        self.assertEqual(len(calls), 1)
        self.assertFalse(obs.fresh(0.3, 0.25))

    def test_seed_reproduces_noise_and_dropouts(self):
        def sequence(seed):
            sensor = PositionSensor(lambda: [0, 0, 0], noisy_config(seed))
            return [(t, sensor.observe(t)) for t in np.arange(0, 2, .01)], sensor
        a, sensor = sequence(7)
        self.assertEqual(a, sequence(7)[0])
        self.assertNotEqual(a, sequence(8)[0])
        self.assertGreater(sensor.dropped, 0)
        self.assertLess(sensor.dropped, sensor.captures)
        self.assertTrue(any(obs and np.linalg.norm(obs.position_m) > 0 for _, obs in a))

    def test_total_dropout_never_calls_position_provider(self):
        sensor = PositionSensor(lambda: self.fail('Provider called during dropout'),
                                SensorConfig(dropout_probability=1))
        for t in np.arange(0, 1, .01):
            self.assertIsNone(sensor.observe(t))
        self.assertEqual(sensor.captures, sensor.dropped)

    def test_velocity_is_estimated_from_positions(self):
        position = np.zeros(3)
        sensor = PositionSensor(lambda: position.copy())
        for t in np.arange(0, .5, .01):
            position[:] = [2*t, 0, -t]
            obs = sensor.observe(t)
        np.testing.assert_allclose(obs.velocity_m_s, [2, 0, -1], atol=1e-12)

    def test_invalid_settings(self):
        for kwargs in ({'rate_hz':0}, {'latency_s':-1}, {'noise_std_m':-1},
                       {'dropout_probability':1.1}, {'max_age_s':0}, {'rate_hz':np.nan}):
            with self.assertRaises(ValueError):SensorConfig(**kwargs)


if __name__ == '__main__':
    unittest.main()
