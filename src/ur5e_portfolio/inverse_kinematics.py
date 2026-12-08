"""Position-only numerical IK using standard damped least squares (DLS).

This solves a geometric position problem, not orientation, collision avoidance,
trajectory timing or dynamics. Failure to converge does not prove unreachability.
"""

from dataclasses import dataclass

import numpy as np

from .kinematics import forward_kinematics, geometric_jacobian


@dataclass
class IKResult:
    q: np.ndarray
    converged: bool
    reason: str
    path_rad: np.ndarray
    errors_m: np.ndarray


def solve_position_ik(initial_q, target_world_m, lower_rad, upper_rad,
                      damping=0.03, max_step_rad=0.1, tolerance_m=1e-5,
                      max_iterations=200):
    """Find angles for attachment_site position; orientation is unconstrained.

    delta_q = Jp.T @ solve(Jp @ Jp.T + damping² I, target - current_position)
    is the regularized least-squares update. damping has units m/rad; max_step
    bounds the Euclidean norm of each accepted angle update. Candidate angles
    are projected into caller-supplied limits, and backtracking accepts only
    smaller position errors. Every update re-evaluates the nonlinear FK and Jp.
    Returned path is an optimization history, NOT a checked robot motion path.
    """
    q = np.asarray(initial_q, dtype=float).copy()
    target = np.asarray(target_world_m, dtype=float)
    lower, upper = np.asarray(lower_rad, dtype=float), np.asarray(upper_rad, dtype=float)
    if (q.shape != (6,) or target.shape != (3,) or lower.shape != (6,) or upper.shape != (6,)
            or not all(np.all(np.isfinite(a)) for a in (q, target, lower, upper))):
        raise ValueError('Expected finite q/limit vectors of length 6 and target of length 3')
    if np.any(lower > upper) or np.any(q < lower) or np.any(q > upper):
        raise ValueError('Invalid limits or initial configuration outside limits')
    for value in (damping, max_step_rad, tolerance_m):
        if np.ndim(value) != 0 or not np.isfinite(value) or value <= 0:
            raise ValueError('Damping, step and tolerance must be finite positive scalars')
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError('Iteration budget must be a positive integer')
    path = [q.copy()]
    errors = [float(np.linalg.norm(target - forward_kinematics(q)[:3, 3]))]

    def result(converged, reason):
        return IKResult(q.copy(), converged, reason, np.array(path), np.array(errors))

    for iteration in range(max_iterations + 1):
        if not np.isfinite(errors[-1]):
            return result(False, 'numerical_failure')
        if errors[-1] <= tolerance_m:
            return result(True, 'converged')
        if iteration == max_iterations:
            return result(False, 'iteration_budget_exhausted')
        error_vector = target - forward_kinematics(q)[:3, 3]
        jp = geometric_jacobian(q)[:3]
        try:
            update = jp.T @ np.linalg.solve(jp @ jp.T + damping**2 * np.eye(3), error_vector)
        except np.linalg.LinAlgError:
            return result(False, 'numerical_failure')
        norm = np.linalg.norm(update)
        if not np.isfinite(norm):
            return result(False, 'numerical_failure')
        if norm > max_step_rad:
            update *= max_step_rad / norm
        for backtrack in range(12):
            candidate = np.clip(q + (0.5**backtrack) * update, lower, upper)
            candidate_error = float(np.linalg.norm(target - forward_kinematics(candidate)[:3, 3]))
            if candidate_error < errors[-1] - 1e-12 * max(1.0, errors[-1]):
                q = candidate
                path.append(q.copy())
                errors.append(candidate_error)
                break
        else:
            return result(False, 'stalled_at_limits_or_local_geometry')
    raise AssertionError('Unreachable control flow')
