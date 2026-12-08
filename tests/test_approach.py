import math
import unittest

import numpy as np

from ur5e_portfolio.approach import ApproachLimits, approach_speed_cap
from ur5e_portfolio.approach_experiment import run_trial


class ApproachTests(unittest.TestCase):
    def test_cap_satisfies_braking_inequality(self):
        limits = ApproachLimits()
        for age in (0, 0.04, 0.1):
            for distance in np.linspace(0.1, 1, 50):
                v = approach_speed_cap(distance, age, limits)
                required = (limits.margin + limits.uncertainty + limits.max_speed * age
                            + v * limits.reaction_time + v**2 / (2 * limits.braking))
                self.assertLessEqual(required, distance + 1e-12)

    def test_smaller_clearance_and_older_data_never_raise_cap(self):
        self.assertLess(approach_speed_cap(0.08, 0), approach_speed_cap(0.12, 0))
        self.assertLess(approach_speed_cap(0.1, 0.1), approach_speed_cap(0.1, 0))

    def test_stale_missing_invalid_and_inside_margin_request_stop(self):
        for distance, age in ((0.05, 0), (-1, 0), (math.nan, 0),
                              (math.inf, 0), (1, math.nan), (1, -1), (1, 0.101)):
            self.assertEqual(approach_speed_cap(distance, age), 0)
        for kwargs in ({"braking": 0}, {"margin": -1}, {"max_speed": math.inf}):
            with self.assertRaises(ValueError):
                ApproachLimits(**kwargs)

    def test_nominal_converges_with_or_without_governor(self):
        for governed in (False, True):
            _, result = run_trial("nominal", governed)
            self.assertTrue(result["reached_target"])
            self.assertFalse(result["collision"])

    def test_obstacle_baseline_collides_and_governor_stops_with_margin(self):
        _, baseline = run_trial("obstacle", False)
        _, governed = run_trial("obstacle", True)
        self.assertTrue(baseline["collision"])
        self.assertFalse(governed["collision"])
        self.assertGreaterEqual(governed["min_clearance_m"], ApproachLimits().margin)
        self.assertLess(governed["final_speed_m_s"], 1e-6)

    def test_dropout_requests_braking_then_resumes(self):
        rows, result = run_trial("dropout", True)
        stale = [r for r in rows if r["sensor_age_s"] is not None and r["sensor_age_s"] > 0.1]
        self.assertTrue(stale)
        self.assertTrue(all(r["command_m_s"] == 0 for r in stale))
        self.assertLess(next(r["speed_m_s"] for r in rows if r["time_s"] == 1.75), 1e-6)
        self.assertTrue(result["reached_target"])


if __name__ == "__main__":
    unittest.main()
