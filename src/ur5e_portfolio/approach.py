"""One-dimensional approach speed governor; not a robot safety function."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ApproachLimits:
    max_speed: float = 0.3  # m/s
    braking: float = 1.0  # assumed minimum available deceleration, m/s²
    reaction_time: float = 0.05  # actuation delay plus controller period, s
    margin: float = 0.05  # m
    uncertainty: float = 0.005  # bounded range error, m
    max_sensor_age: float = 0.1  # s

    def __post_init__(self):
        values = vars(self)
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("Limits must be finite and nonnegative")
        if self.max_speed <= 0 or self.braking <= 0:
            raise ValueError("Speed and braking must be positive")


def approach_speed_cap(clearance, sensor_age, limits=ApproachLimits()):
    """Maximum positive approach speed in m/s under a scalar braking model.

    clearance is measured from the moving point to a stationary obstacle in m.
    During measurement age, reserve max_speed * age of travel. Then require
    v * reaction_time + v² / (2 * braking) <= remaining clearance.
    Invalid, stale or exhausted range returns zero (request braking).
    This cannot ensure stopping if the current velocity is already infeasible.
    Rotating links, moving obstacles and manipulator dynamics are not modeled.
    """
    if (not math.isfinite(clearance) or not math.isfinite(sensor_age)
            or sensor_age < 0 or sensor_age > limits.max_sensor_age):
        return 0.0
    available = (clearance - limits.margin - limits.uncertainty
                 - limits.max_speed * sensor_age)
    if available <= 0:
        return 0.0
    # Rationalized positive quadratic root avoids cancellation near zero.
    cap = 2 * available / (
        math.sqrt(limits.reaction_time**2 + 2 * available / limits.braking)
        + limits.reaction_time)
    return min(limits.max_speed, cap)
