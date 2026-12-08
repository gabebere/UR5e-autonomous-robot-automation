"""Physics-based Cartesian reaching, orientation hold and online retargeting.

Watch: python -m ur5e_portfolio.reaching --viewer
Measure: python -m ur5e_portfolio.reaching --benchmark
The managed viewer works with ordinary Python on macOS. No gripper/planner.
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
from .kinematics import forward_kinematics, geometric_jacobian, rotation_vector
from .simulation import ArmMapping


SETTINGS = {'duration_s': 10.0, 'viewer_cycle_s': 16.0, 'control_period_s': 0.01,
            'position_gain_per_s': 2.5, 'orientation_gain_per_s': 2.5,
            'linear_speed_limit_m_s': 0.08, 'angular_speed_limit_rad_s': 0.3,
            'joint_command_rate_limit_rad_s': 0.4, 'command_lead_limit_rad': 0.15,
            'characteristic_length_m': 0.3, 'damping_m_per_rad': 0.02,
            'first_offset_m': [0.07, -0.03, 0.07], 'jump_delta_m': [-0.08, 0.04, 0.02],
            'approach_start_s': 1.0, 'jump_s': 3.0,
            'push_start_s': 6.0, 'push_duration_s': 0.2, 'push_force_world_N': [40.0, 0, 0],
            'position_tolerance_m': 0.002, 'orientation_tolerance_rad': float(np.deg2rad(2)),
            'success_hold_s': 0.5}
SCENARIOS = ('nominal', 'target_jump', 'push', 'jump_and_push')


def make_scene():
    """Add non-colliding visual target/actual markers without changing the arm."""
    spec = mujoco.MjSpec.from_file(str(DEFAULT_SCENE))
    for name, color, radius in (('observed_target', [0.15, 0.95, 0.25, 0.8], 0.018),
                                 ('actual_tool_marker', [0.05, 0.75, 1, 0.8], 0.012),
                                 ('original_target', [1, 0.65, 0.1, 0.45], 0.01)):
        body = spec.worldbody.add_body(name=name, mocap=True)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], rgba=color,
                      contype=0, conaffinity=0, group=1)
        if name == 'observed_target':
            for axis, color_axis in enumerate(([1, 0, 0, 0.8], [0, 1, 0, 0.8], [0, 0.3, 1, 0.8])):
                endpoint = np.zeros(3)
                endpoint[axis] = 0.07
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.002, 0, 0],
                              fromto=[0, 0, 0, *endpoint], rgba=color_axis,
                              contype=0, conaffinity=0, group=1)
    return spec.compile()


def _limit(vector, maximum):
    norm = np.linalg.norm(vector)
    return vector * min(1.0, maximum / max(norm, 1e-15))


class CartesianReacher:
    """100 Hz resolved-rate outer loop around external position PD actuators.

    Uses exact simulated joint angles and exact scheduled target coordinates;
    this is privileged sensing, not vision. Targets are observations, not forces.
    Outer-loop command integration compensates residual servo errors indirectly.
    """

    def __init__(self, model, data, adaptive=True, scenario='jump_and_push', repeat=False):
        if scenario not in SCENARIOS:
            raise ValueError('Unknown scenario')
        self.arm = ArmMapping.from_model(model)
        self.arm.reset_home(model, data)
        self.home_q = data.qpos[self.arm.qpos].copy()
        self.home = forward_kinematics(self.home_q)
        self.first = self.home[:3, 3] + SETTINGS['first_offset_m']
        self.second = self.first + SETTINGS['jump_delta_m']
        self.lower = np.maximum(model.jnt_range[self.arm.joints, 0], model.actuator_ctrlrange[self.arm.actuators, 0])
        self.upper = np.minimum(model.jnt_range[self.arm.joints, 1], model.actuator_ctrlrange[self.arm.actuators, 1])
        self.command = self.home_q.copy()
        self.adaptive, self.scenario, self.repeat = adaptive, scenario, repeat
        self.last_tick = -1
        self.last_time = -1.0
        self.command_clips = 0
        self.wrist_body = model.body('wrist_3_link').id
        self.marker_ids = [model.body(name).mocapid[0] for name in
                           ('observed_target', 'actual_tool_marker', 'original_target')]
        self.target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(self.target_quat, self.home[:3, :3].reshape(-1))

    def time_in_cycle(self, time_s):
        return time_s % SETTINGS['viewer_cycle_s'] if self.repeat else time_s

    def observed_target(self, time_s):
        t = self.time_in_cycle(time_s)
        if t < SETTINGS['approach_start_s'] or (self.repeat and t >= SETTINGS['duration_s']):
            return self.home[:3, 3].copy()
        return self.second.copy() if 'jump' in self.scenario and t >= SETTINGS['jump_s'] else self.first.copy()

    def update(self, model, data):
        t = self.time_in_cycle(data.time)
        target = self.observed_target(data.time)
        q = data.qpos[self.arm.qpos].copy()
        pose = forward_kinematics(q)
        data.mocap_pos[self.marker_ids[0]] = target
        data.mocap_quat[self.marker_ids[0]] = self.target_quat
        data.mocap_pos[self.marker_ids[1]] = pose[:3, 3]
        data.mocap_pos[self.marker_ids[2]] = self.first
        data.xfrc_applied[self.wrist_body] = 0
        if 'push' in self.scenario and SETTINGS['push_start_s'] <= t < SETTINGS['push_start_s'] + SETTINGS['push_duration_s']:
            data.xfrc_applied[self.wrist_body, :3] = SETTINGS['push_force_world_N']
        tick = int((data.time + 1e-9) / SETTINGS['control_period_s'])
        if data.time < self.last_time - 1e-8:
            self.command = q.copy()
            self.last_tick = -1
        self.last_time = data.time
        if tick != self.last_tick:
            reference = target if self.adaptive else (self.home[:3, 3] if t < SETTINGS['approach_start_s'] or
                                                      (self.repeat and t >= SETTINGS['duration_s']) else self.first)
            linear = _limit(SETTINGS['position_gain_per_s'] * (reference - pose[:3, 3]), SETTINGS['linear_speed_limit_m_s'])
            angular = _limit(SETTINGS['orientation_gain_per_s'] * rotation_vector(self.home[:3, :3] @ pose[:3, :3].T),
                             SETTINGS['angular_speed_limit_rad_s'])
            j = geometric_jacobian(q)
            length = SETTINGS['characteristic_length_m']
            scaled_j = np.vstack((j[:3], length * j[3:]))
            desired = np.r_[linear, length * angular]
            qdot = scaled_j.T @ np.linalg.solve(scaled_j @ scaled_j.T + SETTINGS['damping_m_per_rad']**2 * np.eye(6), desired)
            qdot *= min(1.0, SETTINGS['joint_command_rate_limit_rad_s'] / max(np.max(np.abs(qdot)), 1e-15))
            candidate = self.command + SETTINGS['control_period_s'] * qdot
            lower = np.maximum(self.lower, q - SETTINGS['command_lead_limit_rad'])
            upper = np.minimum(self.upper, q + SETTINGS['command_lead_limit_rad'])
            self.command = np.clip(candidate, lower, upper)
            self.command_clips += int(np.any(np.abs(candidate - self.command) > 1e-12))
            self.last_tick = tick
        data.ctrl[self.arm.actuators] = self.command


def run_trial(adaptive=True, scenario='jump_and_push', timestep=None):
    model = make_scene()
    if timestep is not None:
        if timestep <= 0 or not np.isfinite(timestep):
            raise ValueError('Timestep must be finite and positive')
        model.opt.timestep = timestep
    dt = model.opt.timestep
    if not np.isclose(round(SETTINGS['control_period_s'] / dt) * dt, SETTINGS['control_period_s'], atol=1e-12, rtol=0):
        raise ValueError('Physics timestep must divide control period')
    data = mujoco.MjData(model)
    policy = CartesianReacher(model, data, adaptive, scenario)
    rows = []
    for index in range(round(SETTINGS['duration_s'] / dt) + 1):
        policy.update(model, data)
        mujoco.mj_forward(model, data)
        pose = forward_kinematics(data.qpos[policy.arm.qpos])
        actual_tool = data.site('attachment_site').xpos.copy()
        orientation = rotation_vector(policy.home[:3, :3] @ data.site('attachment_site').xmat.reshape(3, 3).T)
        q = data.qpos[policy.arm.qpos]
        qdot = data.qvel[policy.arm.dofs]
        tau = data.actuator_force[policy.arm.actuators]
        if not all(np.all(np.isfinite(a)) for a in (q, qdot, tau, data.qacc)):
            raise RuntimeError('Nonfinite state')
        ranges = model.jnt_range[policy.arm.joints]
        force_ranges = model.actuator_forcerange[policy.arm.actuators]
        row = {'time_s': float(data.time), 'position_error_m': float(np.linalg.norm(policy.observed_target(data.time) - actual_tool)),
               'orientation_error_rad': float(np.linalg.norm(orientation)), 'contacts': int(data.ncon),
               'joint_limit_violation': int(np.any(q < ranges[:, 0] - 1e-6) or np.any(q > ranges[:, 1] + 1e-6)),
               'force_limit_sample': int(np.any((tau <= force_ranges[:, 0] + 1e-6) | (tau >= force_ranges[:, 1] - 1e-6))),
               'fk_disagreement_m': float(np.linalg.norm(pose[:3, 3] - actual_tool))}
        row.update({f'external_force_{axis}_N': float(data.xfrc_applied[policy.wrist_body, j])
                    for j, axis in enumerate('xyz')})
        for prefix, vector in (('target', policy.observed_target(data.time)), ('tool', actual_tool)):
            row.update({prefix + '_' + axis + '_m': float(vector[j]) for j, axis in enumerate('xyz')})
        for j in range(6):
            row.update({f'q{j+1}_rad': float(q[j]), f'q{j+1}_command_rad': float(policy.command[j]),
                        f'q{j+1}_velocity_rad_s': float(qdot[j]), f'q{j+1}_torque_Nm': float(tau[j])})
        rows.append(row)
        if index < round(SETTINGS['duration_s'] / dt):
            mujoco.mj_step(model, data)
    valid = np.array([r['position_error_m'] <= SETTINGS['position_tolerance_m'] and
                      r['orientation_error_rad'] <= SETTINGS['orientation_tolerance_rad'] for r in rows])
    final_window = np.array([r['time_s'] >= SETTINGS['duration_s'] - SETTINGS['success_hold_s'] - 1e-9 for r in rows])
    violations = sum(r['joint_limit_violation'] for r in rows)
    contacts = max(r['contacts'] for r in rows)
    warnings = [int(w.number) for w in data.warning]
    success = bool(np.all(valid[final_window]) and not violations and contacts == 0 and not any(warnings))
    settled_after_jump = None
    if 'jump' in scenario:
        for i in range(len(rows) - round(SETTINGS['success_hold_s'] / dt)):
            if rows[i]['time_s'] >= SETTINGS['jump_s'] and np.all(valid[i:i + round(SETTINGS['success_hold_s'] / dt) + 1]):
                settled_after_jump = rows[i]['time_s'] - SETTINGS['jump_s']
                break
    summary = {'adaptive': adaptive, 'scenario': scenario, 'success': success,
               'final_position_error_m': rows[-1]['position_error_m'],
               'final_orientation_error_rad': rows[-1]['orientation_error_rad'],
               'retarget_settle_time_s': settled_after_jump, 'max_contacts': contacts,
               'joint_limit_violation_samples': violations,
               'force_limit_samples': sum(r['force_limit_sample'] for r in rows),
               'command_clip_updates': policy.command_clips, 'warning_counts': warnings,
               'max_fk_disagreement_m': max(r['fk_disagreement_m'] for r in rows),
               'physics_timestep_s': dt}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--frozen-target', action='store_true')
    parser.add_argument('--scenario', choices=SCENARIOS, default='jump_and_push')
    parser.add_argument('--output', type=Path, default=Path('results/cartesian_reaching'))
    args = parser.parse_args()
    if args.viewer:
        from mujoco import viewer
        model = make_scene()
        data = mujoco.MjData(model)
        policy = CartesianReacher(model, data, not args.frozen_target, args.scenario, repeat=True)
        model.vis.global_.azimuth = 130
        model.vis.global_.elevation = -25
        model.stat.center[:] = [-0.1, 0.25, 0.4]
        model.stat.extent = 1.2
        print('GREEN: current observed target | CYAN: actual tool | AMBER: original target', flush=True)
        print(f'Scenario: {args.scenario}; target updates: {not args.frozen_target}.', flush=True)
        if 'jump' in args.scenario:
            print('Target changes at 3 s.', flush=True)
        if 'push' in args.scenario:
            print('40 N force pulse at 6 s for 0.2 s.', flush=True)
        print('Returns home at 10 s; repeats every 16 s.', flush=True)
        print('Space: pause/resume. This live session is not benchmark data.', flush=True)
        mujoco.set_mjcb_control(policy.update)
        try:
            viewer.launch(model, data)
        finally:
            mujoco.set_mjcb_control(None)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    reports, traces = [], {}
    combinations = [(scenario, adaptive) for scenario in SCENARIOS for adaptive in (False, True)] if args.benchmark else [(args.scenario, not args.frozen_target)]
    for scenario, adaptive in combinations:
        rows, report = run_trial(adaptive, scenario)
        reports.append(report)
        name = scenario + ('_adaptive' if adaptive else '_frozen')
        traces[name] = rows
        with (args.output / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(report), flush=True)
    def git(directory, *arguments):
        r = subprocess.run(['git', '-C', str(directory), *arguments], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    source_files = list(Path(__file__).parent.glob('*.py')) + list(Path('tests').glob('*.py'))
    model_files = [DEFAULT_SCENE, DEFAULT_SCENE.with_name('ur5e.xml')]
    metadata = {'settings': SETTINGS, 'trials': reports, 'seed': None, 'randomness': 'none',
                'sensing': 'exact simulated joint state and exact scheduled target; no noise or latency',
                'controller': '100 Hz resolved-rate pose feedback with command integration and upstream position servos',
                'physics': 'MuJoCo rigid-body dynamics; gravity and external force pulse; upstream actuator limits',
                'versions': {'python': platform.python_version(), 'mujoco': mujoco.__version__, 'numpy': np.__version__,
                             'matplotlib': importlib.metadata.version('matplotlib')},
                'model_revision': git(DEFAULT_SCENE.parent, 'rev-parse', 'HEAD'),
                'model_status': git(DEFAULT_SCENE.parent, 'status', '--porcelain'),
                'source_revision': git(Path.cwd(), 'rev-parse', 'HEAD'),
                'source_status': git(Path.cwd(), 'status', '--porcelain'),
                'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files + model_files},
                'limitations': ['No vision, gripper, obstacle planning or certified protection',
                                'Markers have no collision or attachment forces',
                                'Frozen mode still uses robot pose feedback; only target updating differs',
                                'Deterministic examples, not statistical success-rate estimates',
                                'Discretely sampled contact/limit checks do not prove swept-path safety']}
    (args.output / 'summary.json').write_text(json.dumps(metadata, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for axis, scenario in zip(axes.flat, SCENARIOS):
        for adaptive in (False, True):
            key = scenario + ('_adaptive' if adaptive else '_frozen')
            if key in traces:
                rows = traces[key]
                axis.plot([r['time_s'] for r in rows], [1000 * r['position_error_m'] for r in rows],
                          '-' if adaptive else '--', label='updated target' if adaptive else 'frozen target')
        axis.axhline(SETTINGS['position_tolerance_m'] * 1000, color='gray', linewidth=0.7)
        if 'jump' in scenario:
            axis.axvline(3, color='green', alpha=0.4)
        if 'push' in scenario:
            axis.axvspan(6, 6.2, color='red', alpha=0.12)
        axis.set(title=scenario, xlabel='Simulation time (s)', ylabel='Actual target error (mm)')
        axis.grid(alpha=0.25)
        if axis.lines and any(line.get_label()[0] != '_' for line in axis.lines):
            axis.legend()
    figure.suptitle('UR5e pose-feedback reaching — MuJoCo dynamics, exact observations')
    figure.tight_layout()
    figure.savefig(args.output / 'comparison.png', dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    main()
