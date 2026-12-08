"""Time-parameterized joint interpolation; this does not check collisions."""

import numpy as np


def quintic_joint_trajectory(q_start, q_goal, duration, times):
    """Return position, velocity, acceleration arrays of shape (samples, joints).

    Positions are radians, duration and sample times are seconds. Endpoints have
    zero velocity and acceleration. Before/after the motion, hold the endpoint.
    Joint wrapping, motion limits and collision checking are the caller's job.
    """
    start = np.asarray(q_start, dtype=float)
    goal = np.asarray(q_goal, dtype=float)
    t = np.asarray(times, dtype=float)
    if start.ndim != 1 or start.size == 0 or goal.shape != start.shape:
        raise ValueError("Endpoints must be nonempty joint vectors of equal shape")
    if t.ndim != 1:
        raise ValueError("Sample times must be a one-dimensional array")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive")
    if not all(np.all(np.isfinite(x)) for x in (start, goal, t)):
        raise ValueError("Inputs must be finite")

    s = np.clip(t / duration, 0.0, 1.0)[:, None]
    delta = goal - start
    position = start + (10 * s**3 - 15 * s**4 + 6 * s**5) * delta
    velocity = 30 * s**2 * (1 - s)**2 * delta / duration
    acceleration = 60 * s * (1 - s) * (1 - 2 * s) * delta / duration**2
    return position, velocity, acceleration
