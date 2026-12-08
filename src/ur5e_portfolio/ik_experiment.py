"""Position-only IK lesson: 50 mm up, with failure cases and raw iteration logs.

Run: python -m ur5e_portfolio.ik_experiment
No robot motion is executed: optimization iterations are not physical time.
"""

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from .inverse_kinematics import solve_position_ik
from .kinematics import forward_kinematics


def main():
    import mujoco
    from .simulation import ArmMapping
    scene = Path('vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml')
    output = Path('results/position_ik')
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    arm = ArmMapping.from_model(model)
    arm.reset_home(model, data)
    initial_q = data.qpos[arm.qpos].copy()
    initial_pose = forward_kinematics(initial_q)
    target = initial_pose[:3, 3] + [0, 0, 0.05]
    lower = np.maximum(model.jnt_range[arm.joints, 0], model.actuator_ctrlrange[arm.actuators, 0])
    upper = np.minimum(model.jnt_range[arm.joints, 1], model.actuator_ctrlrange[arm.actuators, 1])
    settings = {'damping': 0.03, 'max_step_rad': 0.1, 'tolerance_m': 1e-5, 'max_iterations': 200}
    result = solve_position_ik(initial_q, target, lower, upper, **settings)
    pose = forward_kinematics(result.q)
    data.qpos[arm.qpos] = result.q
    mujoco.mj_kinematics(model, data)
    measured_position = data.site('attachment_site').xpos.copy()
    orientation_delta = initial_pose[:3, :3].T @ pose[:3, :3]
    orientation_change = float(np.arccos(np.clip((np.trace(orientation_delta) - 1) / 2, -1, 1)))
    far = solve_position_ik(initial_q, [10, 10, 10], lower, upper, **settings)
    locked = solve_position_ik(initial_q, target, initial_q, initial_q, **settings)
    tests = {'upward_target_converged': result.converged,
             'mujoco_position_within_tolerance': bool(np.linalg.norm(measured_position - target) <= settings['tolerance_m']),
             'far_target_not_reported_as_success': not far.converged,
             'locked_joints_not_reported_as_success': not locked.converged}

    def git(directory, *arguments):
        r = subprocess.run(['git', '-C', str(directory), *arguments], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    files = [Path(__file__), Path(__file__).with_name('inverse_kinematics.py'),
             Path(__file__).with_name('kinematics.py'), Path('tests/test_inverse_kinematics.py'),
             scene, scene.with_name('ur5e.xml')]
    summary = {'experiment': 'position-only static IK; no execution', 'settings': settings,
               'initial_q_rad': initial_q.tolist(), 'initial_position_world_m': initial_pose[:3, 3].tolist(),
               'target_position_world_m': target.tolist(), 'solution_q_rad': result.q.tolist(),
               'solution_position_world_m': pose[:3, 3].tolist(),
               'joint_lower_rad': lower.tolist(), 'joint_upper_rad': upper.tolist(),
               'accepted_updates': len(result.path_rad) - 1, 'reason': result.reason,
               'final_geometric_error_m': float(result.errors_m[-1]),
               'mujoco_geometric_error_m': float(np.linalg.norm(measured_position - target)),
               'unconstrained_orientation_change_rad': orientation_change,
               'far_target': {'converged': far.converged, 'reason': far.reason,
                              'final_error_m': float(far.errors_m[-1]), 'updates': len(far.path_rad) - 1},
               'locked_joints': {'converged': locked.converged, 'reason': locked.reason},
               'checks': tests, 'passed': all(tests.values()), 'seed': None, 'randomness': 'none',
               'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                            'mujoco': mujoco.__version__, 'matplotlib': importlib.metadata.version('matplotlib')},
               'model_revision': git(scene.parent, 'rev-parse', 'HEAD'),
               'model_status': git(scene.parent, 'status', '--porcelain'),
               'source_revision': git(Path.cwd(), 'rev-parse', 'HEAD'),
               'source_status': git(Path.cwd(), 'status', '--porcelain'),
               'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
               'limitations': ['Position only; orientation is unconstrained',
                               'Optimization history is not a timed/collision-checked path',
                               'No physics rollout or actual servo tracking measured',
                               'Failure of this local solver does not prove global unreachability',
                               'Geometry shared with simulator; not measured physical robot accuracy']}
    output.mkdir(parents=True, exist_ok=True)
    for name, trial in (('upward', result), ('far', far), ('locked', locked)):
        with (output / (name + '_iterations.csv')).open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['iteration', 'position_error_m', *[f'q{i+1}_rad' for i in range(6)],
                             'tool_world_x_m', 'tool_world_y_m', 'tool_world_z_m'])
            for i, (q, error) in enumerate(zip(trial.path_rad, trial.errors_m)):
                writer.writerow([i, error, *q, *forward_kinematics(q)[:3, 3]])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].semilogy(np.arange(len(result.errors_m)), result.errors_m * 1000, 'o-', label='Position error')
    axes[0].axhline(settings['tolerance_m'] * 1000, color='gray', linestyle='--', label='Tolerance')
    axes[0].set(xlabel='Accepted optimization update', ylabel='Position error (mm)')
    axes[0].legend()
    for i in range(6):
        axes[1].plot(result.path_rad[:, i] - initial_q[i], 'o-', label=f'q{i+1}')
    axes[1].set(xlabel='Accepted optimization update', ylabel='Joint offset from home (rad)')
    axes[1].legend(ncol=3)
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle('Position-only IK: 50 mm upward — iterations, not physical motion')
    fig.tight_layout()
    fig.savefig(output / 'convergence.png', dpi=160)
    plt.close(fig)
    print(json.dumps({key: summary[key] for key in ('passed', 'accepted_updates', 'reason',
                      'initial_position_world_m', 'target_position_world_m', 'solution_q_rad',
                      'final_geometric_error_m', 'mujoco_geometric_error_m',
                      'unconstrained_orientation_change_rad', 'far_target', 'locked_joints')}, indent=2))
    if not summary['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
