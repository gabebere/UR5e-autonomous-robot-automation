"""Validate independent FK; save pose comparisons and a teaching figure.

Run: python -m ur5e_portfolio.kinematics_experiment
No physics is advanced and no viewer is opened by this geometric experiment.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

import mujoco
import numpy as np

from .joint_tracking import DEFAULT_SCENE
from .kinematics import chain_transforms, forward_kinematics
from .simulation import ArmMapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/forward_kinematics'))
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.samples < 0:
        parser.error('--samples must be nonnegative')
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE))
    arm = ArmMapping.from_model(model)
    data = mujoco.MjData(model)
    arm.reset_home(model, data)
    home = data.qpos[arm.qpos].copy()
    turned = home.copy()
    turned[0] += np.pi / 12
    poses = [('zero', np.zeros(6)), ('home', home),
             ('tracking_goal', home + [0.25, 0.10, -0.15, 0.10, 0.15, -0.10]),
             ('home_pan_plus_15_degrees', turned)]
    rng = np.random.default_rng(args.seed)
    limits = model.jnt_range[arm.joints]
    poses.extend((f'random_{i}', q) for i, q in enumerate(
        rng.uniform(limits[:, 0], limits[:, 1], size=(args.samples, 6))))
    rows = []
    examples = {}
    for name, q in poses:
        predicted = forward_kinematics(q)
        data.qpos[arm.qpos] = q
        mujoco.mj_kinematics(model, data)
        actual = np.eye(4)
        actual[:3, 3] = data.site('attachment_site').xpos
        actual[:3, :3] = data.site('attachment_site').xmat.reshape(3, 3)
        delta = predicted[:3, :3].T @ actual[:3, :3]
        sine = 0.5 * np.linalg.norm([delta[2, 1] - delta[1, 2],
                                     delta[0, 2] - delta[2, 0],
                                     delta[1, 0] - delta[0, 1]])
        cosine = np.clip((np.trace(delta) - 1) / 2, -1, 1)
        row = {'case': name, 'position_error_m': float(np.linalg.norm(predicted[:3, 3] - actual[:3, 3])),
               'orientation_error_rad': float(np.arctan2(sine, cosine))}
        row.update({f'q{j+1}_rad': float(value) for j, value in enumerate(q)})
        for prefix, transform in (('predicted', predicted), ('mujoco', actual)):
            row.update({f'{prefix}_{axis}_m': float(transform[i, 3]) for i, axis in enumerate('xyz')})
            row.update({f'{prefix}_R{i}{j}': float(transform[i, j]) for i in range(3) for j in range(3)})
        rows.append(row)
        if not name.startswith('random_'):
            examples[name] = {'q_rad': q.tolist(), 'world_T_attachment': predicted.tolist()}

    def git(directory, *arguments):
        result = subprocess.run(['git', '-C', str(directory), *arguments], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    model_directory = DEFAULT_SCENE.parent
    source_directory = Path(__file__).parent
    provenance_files = [source_directory / 'kinematics.py', Path(__file__),
                        source_directory.parent.parent / 'tests/test_kinematics.py',
                        model_directory / 'scene.xml', model_directory / 'ur5e.xml']
    max_position = max(r['position_error_m'] for r in rows)
    max_orientation = max(r['orientation_error_rad'] for r in rows)
    passed = max_position < 1e-10 and max_orientation < 1e-10
    summary = {'experiment': 'static geometric FK agreement; no dynamics',
               'python': platform.python_version(), 'numpy': np.__version__, 'mujoco': mujoco.__version__,
               'matplotlib': importlib.metadata.version('matplotlib'),
               'seed': args.seed, 'random_samples': args.samples, 'total_cases': len(rows),
               'sampling': 'uniform within compiled joint ranges; collisions are not rejected',
               'source_revision': git(source_directory, 'rev-parse', 'HEAD'),
               'source_status': git(source_directory, 'status', '--porcelain'),
               'model_revision': git(model_directory, 'rev-parse', 'HEAD'),
               'model_status': git(model_directory, 'status', '--porcelain'),
               'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in provenance_files},
               'frame': 'world_T_attachment_site; local coordinates map into world coordinates',
               'max_position_error_m': max_position, 'max_orientation_error_rad': max_orientation,
               'position_tolerance_m': 1e-10, 'orientation_tolerance_rad': 1e-10,
               'passed': passed, 'examples': examples,
               'limitations': ['Shared model geometry; not independent validation of real UR5e dimensions',
                               'Static poses may be in collision; no reachability/dynamic tracking claim',
                               'attachment_site is a mounting frame; no gripper/TCP offset yet']}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'poses.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    frames = chain_transforms(home)
    points = np.array([t[:3, 3] for t in frames.values()])
    ax.plot(points[:, 0], points[:, 1], points[:, 2], 'o-', color='black', label='Body-frame origins')
    for i, name in enumerate(list(frames)[1:-1], start=1):
        pos = frames[name][:3, 3]
        ax.text(*pos, f'  joint {i}', fontsize=8)
    for label, transform in (('world', np.eye(4)), ('tool', frames['attachment_site'])):
        origin = transform[:3, 3]
        for j, color in enumerate(('red', 'green', 'blue')):
            ax.quiver(*origin, *transform[:3, j], length=0.12, color=color)
        ax.text(*origin, '  ' + label, fontsize=10)
    turned_position = forward_kinematics(turned)[:3, 3]
    ax.scatter(*turned_position, color='purple', s=50, label='Tool after +15° at joint 1')
    ax.set(xlabel='World x (m)', ylabel='World y (m)', zlabel='World z (m)',
           title='Independent UR5e forward kinematics at home\nFrame axes: x red, y green, z blue')
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.1, 1.0)
    ax.set_zlim(0, 1.1)
    ax.set_box_aspect((1, 1, 1))
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / 'home_frames.png', dpi=160)
    plt.close(fig)
    print(json.dumps({key: summary[key] for key in ('total_cases', 'max_position_error_m',
                                                  'max_orientation_error_rad', 'passed', 'examples')}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
