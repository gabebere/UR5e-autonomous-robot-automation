"""Geometric Jacobian validation, independent finite differences and a lesson plot.

Run: python -m ur5e_portfolio.jacobian_experiment
This is an instantaneous/static kinematic comparison, not a physics rollout.
"""

import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from .kinematics import forward_kinematics, geometric_jacobian


def finite_difference_jacobian(q, step=1e-6):
    """Independent central differences of FK, with world angular velocity.

    Rdot @ R.T = skew(omega_world), whereas R.T @ Rdot would give body axes.
    This avoids interpreting differences of Euler angles as angular velocity.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError('Finite-difference step must be finite and positive')
    q = np.asarray(q, dtype=float)
    base = forward_kinematics(q)
    jacobian = np.zeros((6, 6))
    for i in range(6):
        offset = np.zeros(6)
        offset[i] = step
        plus, minus = forward_kinematics(q + offset), forward_kinematics(q - offset)
        jacobian[:3, i] = (plus[:3, 3] - minus[:3, 3]) / (2 * step)
        rdot = (plus[:3, :3] - minus[:3, :3]) / (2 * step)
        omega_skew = rdot @ base[:3, :3].T
        jacobian[3:, i] = 0.5 * np.array([
            omega_skew[2, 1] - omega_skew[1, 2],
            omega_skew[0, 2] - omega_skew[2, 0],
            omega_skew[1, 0] - omega_skew[0, 1]])
    return jacobian


def main():
    import importlib.metadata
    import mujoco
    from .simulation import ArmMapping

    output = Path('results/jacobian')
    scene = Path('vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml')
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    arm = ArmMapping.from_model(model)
    arm.reset_home(model, data)
    home = data.qpos[arm.qpos].copy()
    rng = np.random.default_rng(42)
    limits = model.jnt_range[arm.joints]
    cases = [('zero', np.zeros(6)), ('home', home),
             ('regular', np.array([0.2, -0.4, 0.8, 0.3, -0.7, 0.1]))]
    cases.extend((f'random_{i}', q) for i, q in enumerate(
        rng.uniform(limits[:, 0], limits[:, 1], size=(100, 6))))
    samples, rows, rank_examples = [], [], {}
    for name, q in cases:
        own = geometric_jacobian(q)
        numeric = finite_difference_jacobian(q)
        data.qpos[arm.qpos] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, model.site('attachment_site').id)
        reference = np.vstack((jacp[:, arm.dofs], jacr[:, arm.dofs]))
        samples.append({'case': name, 'q_rad': q.tolist(), 'jacobian_world': own.tolist(),
                        'finite_difference_world': numeric.tolist(), 'mujoco_world': reference.tolist()})
        row = {'case': name,
               'mujoco_linear_max_abs_m_per_rad': float(np.max(np.abs(own[:3] - reference[:3]))),
               'mujoco_angular_max_abs': float(np.max(np.abs(own[3:] - reference[3:]))),
               'fd_linear_max_abs_m_per_rad': float(np.max(np.abs(own[:3] - numeric[:3]))),
               'fd_angular_max_abs': float(np.max(np.abs(own[3:] - numeric[3:]))) }
        rows.append(row)
        if not name.startswith('random'):
            # Express translation in units of a chosen 1 m characteristic length
            # before SVD; never present a mixed-unit condition number as intrinsic.
            scaled = own.copy()
            scaled[:3] /= 1.0
            singular_values = np.linalg.svd(scaled, compute_uv=False)
            rank_examples[name] = {'singular_values_scaled': singular_values.tolist(),
                                   'rank_at_absolute_tolerance_1e-10': int(np.sum(singular_values > 1e-10))}

    j_home = geometric_jacobian(home)
    qdot = np.array([0.1, 0, 0, 0, 0, 0])
    velocity = j_home @ qdot
    increments = []
    start = forward_kinematics(home)[:3, 3]
    for dt in (0.1, 0.01, 0.001):
        actual = forward_kinematics(home + qdot * dt)[:3, 3] - start
        predicted = velocity[:3] * dt
        increments.append({'dt_s': dt, 'actual_displacement_m': actual.tolist(),
                           'predicted_displacement_m': predicted.tolist(),
                           'linearization_error_m': float(np.linalg.norm(actual - predicted))})

    maxima = {key: max(r[key] for r in rows) for key in rows[0] if key != 'case'}
    passed = all(value < (1e-8 if key.startswith('fd_') else 1e-12) for key, value in maxima.items())

    def git(directory, *arguments):
        r = subprocess.run(['git', '-C', str(directory), *arguments], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    sources = [Path(__file__), Path(__file__).with_name('kinematics.py'),
               Path('tests/test_jacobian.py'), scene, scene.with_name('ur5e.xml')]
    summary = {'experiment': 'world geometric Jacobian; linear then angular velocity',
               'seed': 42, 'random_samples': 100, 'total_cases': len(cases),
               'fd_step_rad': 1e-6, 'fd_absolute_tolerance': 1e-8, 'mujoco_absolute_tolerance': 1e-12,
               'row_units': ['m/rad'] * 3 + ['rad/rad'] * 3,
               'passed': passed, 'max_errors': maxima, 'home_jacobian': j_home.tolist(),
               'single_joint_example_qdot_rad_s': qdot.tolist(),
               'single_joint_example_velocity_world': velocity.tolist(),
               'small_step_examples': increments, 'rank_examples': rank_examples,
               'svd_characteristic_length_m': 1.0,
               'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                            'mujoco': mujoco.__version__, 'matplotlib': importlib.metadata.version('matplotlib')},
               'model_revision': git(scene.parent, 'rev-parse', 'HEAD'),
               'model_status': git(scene.parent, 'status', '--porcelain'),
               'source_revision': git(Path.cwd(), 'rev-parse', 'HEAD'),
               'source_status': git(Path.cwd(), 'status', '--porcelain'),
               'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
               'limitations': ['Shared model geometry; not physical robot validation',
                               'Static random configurations may collide',
                               'Jacobian gives instantaneous velocities; finite moves have linearization error',
                               'No IK, trajectory feasibility or dynamic tracking demonstrated']}
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'errors.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'jacobians.json').write_text(json.dumps(samples, indent=2) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, matrix, label in ((axes[0], j_home[:3], 'Linear block (m/rad)'),
                                (axes[1], j_home[3:], 'Angular block (rad/rad)')):
        scale = max(float(np.max(np.abs(matrix))), 1e-12)
        picture = axis.imshow(matrix, cmap='coolwarm', vmin=-scale, vmax=scale)
        axis.set_xticks(range(6), labels=[f'q{i+1}' for i in range(6)])
        axis.set_yticks(range(3), labels=list('xyz'))
        axis.set_xlabel('Joint velocity column')
        axis.set_title(label)
        for i in range(3):
            for j in range(6):
                displayed = 0.0 if abs(matrix[i, j]) < 0.0005 else matrix[i, j]
                axis.text(j, i, f'{displayed:.3f}', ha='center', va='center', fontsize=8)
        figure.colorbar(picture, ax=axis, shrink=0.7)
    figure.suptitle('UR5e home Jacobian — all output components in world axes')
    figure.tight_layout()
    figure.savefig(output / 'home_jacobian.png', dpi=160)
    plt.close(figure)
    print(json.dumps({'passed': passed, 'cases': len(cases), 'max_errors': maxima,
                      'single_joint_velocity_world': velocity.tolist(),
                      'small_step_examples': increments, 'rank_examples': rank_examples}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
