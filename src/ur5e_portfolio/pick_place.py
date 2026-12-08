"""UR5e + external Robotiq 2F-85 contact-based manipulation experiment."""

from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess

import mujoco
import numpy as np

from .joint_tracking import DEFAULT_SCENE
from .sensing import PositionSensor, SensorConfig, noisy_config
from .simulation import ArmMapping
from .kinematics import forward_kinematics, geometric_jacobian, rotation_vector


GRIPPER_XML = Path('vendor/mujoco_menagerie/robotiq_2f85/2f85.xml')
TABLE_TOP_M = 0.18
OBJECT_HALF_SIZE_M = np.array([0.018, 0.018, 0.020])
OBJECT_MASS_KG = 0.06
PICK_XY_M = np.array([-0.133998, 0.491999])
PLACE_XY_M = PICK_XY_M + [0.12, -0.06]
SETTINGS = {'control_period_s': 0.01, 'linear_speed_limit_m_s': 0.08,
            'angular_speed_limit_rad_s': 0.3, 'joint_command_rate_limit_rad_s': 0.4,
            'position_gain_per_s': 3.0, 'orientation_gain_per_s': 3.0,
            'characteristic_length_m': 0.3, 'damping_m_per_rad': 0.02,
            'command_lead_limit_rad': 0.15, 'tcp_tolerance_m': 0.003,
            'orientation_tolerance_rad': float(np.deg2rad(2)),
            'lift_height_m': 0.10, 'verified_lift_min_m': 0.05,
            'grasp_height_offset_m': 0.012,
            'lift_hold_s': 1.0, 'placement_tolerance_m': 0.02,
            'placement_hold_s': 1.0, 'trial_timeout_s': 30.0}


def build_scene(displaced=False, timestep=0.001, scene_setup=None):
    """Rigid direct mount; keep the gripper linkage equalities, no object weld."""
    if not np.isfinite(timestep) or timestep <= 0 or not np.isclose(
            round(SETTINGS['control_period_s'] / timestep) * timestep,
            SETTINGS['control_period_s'], atol=1e-12, rtol=0):
        raise ValueError('Physics timestep must be positive and divide the controller period')
    spec = mujoco.MjSpec.from_file(str(DEFAULT_SCENE))
    arm_home = np.array(spec.key('home').qpos)
    for key in list(spec.keys):
        spec.delete(key)
    gripper = mujoco.MjSpec.from_file(str(GRIPPER_XML))
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.attach(gripper, prefix='gripper/', site=spec.site('attachment_site'))
    spec.option.timestep = timestep
    spec.worldbody.add_geom(name='work_table', type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[-0.04, 0.48, TABLE_TOP_M / 2], size=[0.25, 0.23, TABLE_TOP_M / 2],
                            rgba=[0.25, 0.30, 0.36, 1], friction=[0.6, 0.005, 0.0001])
    xy = PICK_XY_M + ([0, 0.09] if displaced else [0, 0])
    block = spec.worldbody.add_body(name='object', pos=[*xy, TABLE_TOP_M + OBJECT_HALF_SIZE_M[2] + 0.005])
    block.add_freejoint(name='object_free')
    block.add_geom(name='object_geom', type=mujoco.mjtGeom.mjGEOM_BOX, size=OBJECT_HALF_SIZE_M,
                   mass=OBJECT_MASS_KG, rgba=[1, 0.48, 0.08, 1], friction=[0.6, 0.005, 0.0001])
    spec.worldbody.add_geom(name='placement_region', type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[*PLACE_XY_M, TABLE_TOP_M + 0.0005], size=[0.035, 0.035, 0.0005],
                            rgba=[0.15, 0.8, 0.3, 0.5], contype=0, conaffinity=0)
    if scene_setup is not None:
        scene_setup(spec)
    preliminary = spec.compile()
    arm = ArmMapping.from_model(preliminary)
    qpos = preliminary.qpos0.copy()
    qpos[arm.qpos] = arm_home
    ctrl = np.zeros(preliminary.nu)
    ctrl[arm.actuators] = arm_home
    spec.add_key(name='home', qpos=qpos, ctrl=ctrl)
    return spec.compile()


def _bounded(vector, limit):
    return vector * min(1.0, limit / max(np.linalg.norm(vector), 1e-15))


class PickPlacePolicy:
    """Bounded state machine using exact simulated observations, no attachment."""

    def __init__(self, model, data, retry=True, sensor=None):
        self.arm = ArmMapping.from_model(model)
        self.arm.reset_home(model, data)
        self.command = data.qpos[self.arm.qpos].copy()
        self.sensor = sensor or PositionSensor(lambda: data.body('object').xpos.copy())
        self.observation = None
        self.sensor_unavailable_since = None
        self.home = forward_kinematics(self.command)
        self.offset = self.home[:3, :3].T @ (data.site('gripper/pinch').xpos - self.home[:3, 3])
        if not np.allclose(self.offset, [0, 0, 0.1558], atol=1e-8, rtol=0):
            raise ValueError('Unexpected gripper mounting/TCP transform')
        self.home_tcp = self.home[:3, 3] + self.home[:3, :3] @ self.offset
        self.target = self.home_tcp.copy()
        self.lower = np.maximum(model.jnt_range[self.arm.joints, 0], model.actuator_ctrlrange[self.arm.actuators, 0])
        self.upper = np.minimum(model.jnt_range[self.arm.joints, 1], model.actuator_ctrlrange[self.arm.actuators, 1])
        self.grip_actuator = model.actuator('gripper/fingers_actuator').id
        self.object_id = model.body('object').id
        self.object_geom = model.geom('object_geom').id
        self.table_geom = model.geom('work_table').id
        self.pads = {side: {model.geom(f'gripper/{side}_pad{i}').id for i in (1, 2)} for side in ('left', 'right')}
        self.state, self.state_start = 'SETTLE', 0.0
        self.last_tick = -1
        self.retry = retry
        self.attempt = 1
        self.grasp_point = np.array([*PICK_XY_M, TABLE_TOP_M + OBJECT_HALF_SIZE_M[2] + SETTINGS['grasp_height_offset_m']])
        self.placement = np.array([*PLACE_XY_M, TABLE_TOP_M + OBJECT_HALF_SIZE_M[2] + SETTINGS['grasp_height_offset_m'] + 0.005])
        self.events = []
        self.failure_reason = None
        self.hold_start = None
        self.gripper_command = 0.0
        self.lift_verified = False
        self.transport_retained = True
        self.verified_lift_duration = 0.0
        self.peak_lift_m = 0.0

    def pad_contacts(self, data):
        sides = set()
        for contact in data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.object_geom in pair and contact.dist <= 0.001:
                for side, pads in self.pads.items():
                    if pair.intersection(pads):
                        sides.add(side)
        return sides

    def object_on_table(self, data):
        return any({int(c.geom1), int(c.geom2)} == {self.object_geom, self.table_geom}
                   and c.dist <= 0.001 for c in data.contact)

    def transition(self, data, state, reason=None):
        self.events.append({'time_s': float(data.time), 'from': self.state, 'to': state,
                            'attempt': self.attempt, 'reason': reason})
        self.state, self.state_start = state, float(data.time)
        self.hold_start = None

    def fail_or_retry(self, data, reason):
        if self.retry and self.attempt < 2:
            self.attempt += 1
            self.gripper_command = 0
            self.grasp_point = np.array(self.observation.position_m)
            self.grasp_point[2] += SETTINGS['grasp_height_offset_m']
            self.target = self.grasp_point + [0, 0, 0.12]
            self.transition(data, 'RECOVER_OPEN', reason)
        else:
            self.failure_reason = reason
            self.transition(data, 'FAILED', reason)

    def _task_update(self, model, data, tcp, angle_error):
        elapsed = data.time - self.state_start
        obj = np.array(self.observation.position_m)
        lift = obj[2] - (TABLE_TOP_M + OBJECT_HALF_SIZE_M[2])
        self.peak_lift_m = max(self.peak_lift_m, lift)
        near = np.linalg.norm(self.target - tcp) < SETTINGS['tcp_tolerance_m'] and angle_error < SETTINGS['orientation_tolerance_rad']
        retained = lift >= SETTINGS['verified_lift_min_m'] and np.linalg.norm(obj - tcp) < 0.045
        if self.state not in ('SUCCESS', 'FAILED') and data.time >= SETTINGS['trial_timeout_s']:
            self.failure_reason = 'trial_timeout'
            self.transition(data, 'FAILED', self.failure_reason)
        if self.state == 'SETTLE' and elapsed >= 1:
            self.grasp_point[2] = obj[2] + SETTINGS['grasp_height_offset_m']
            self.target = self.grasp_point + [0, 0, 0.10]
            self.transition(data, 'PREGRASP')
        elif self.state == 'RECOVER_OPEN' and elapsed >= 0.8:
            self.grasp_point = obj.copy()
            self.grasp_point[2] += SETTINGS['grasp_height_offset_m']
            self.target = self.grasp_point + [0, 0, 0.10]
            self.transition(data, 'PREGRASP')
        elif self.state == 'PREGRASP' and near:
            self.target = self.grasp_point.copy()
            self.transition(data, 'APPROACH')
        elif self.state == 'APPROACH' and near:
            self.gripper_command = 255
            self.transition(data, 'CLOSE')
        elif self.state == 'CLOSE' and elapsed >= 1.2:
            self.target = self.grasp_point + [0, 0, SETTINGS['lift_height_m']]
            self.transition(data, 'LIFT')
        elif self.state == 'LIFT' and near:
            if retained:
                self.transition(data, 'VERIFY_LIFT')
            else:
                self.fail_or_retry(data, 'object_did_not_lift')
        elif self.state == 'VERIFY_LIFT':
            if not retained:
                self.fail_or_retry(data, 'object_lost_during_lift_verification')
            elif elapsed >= SETTINGS['lift_hold_s']:
                self.lift_verified = True
                self.transport_retained = True
                self.verified_lift_duration = float(elapsed)
                self.target = self.placement + [0, 0, SETTINGS['lift_height_m']]
                self.transition(data, 'TRANSFER')
        elif self.state == 'TRANSFER':
            if not retained:
                self.transport_retained = False
                self.fail_or_retry(data, 'object_lost_during_transport')
            elif near:
                self.target = self.placement.copy()
                self.transition(data, 'LOWER')
        elif self.state == 'LOWER' and near:
            self.gripper_command = 0
            self.transition(data, 'RELEASE')
        elif self.state == 'RELEASE' and elapsed >= 1.0:
            self.target = self.placement + [0, 0, 0.12]
            self.transition(data, 'RETREAT')
        elif self.state == 'RETREAT' and near:
            self.transition(data, 'VERIFY_PLACE')
        elif self.state == 'VERIFY_PLACE':
            position_ok = np.linalg.norm(obj - np.r_[PLACE_XY_M, TABLE_TOP_M + OBJECT_HALF_SIZE_M[2]]) < SETTINGS['placement_tolerance_m']
            quiet = np.linalg.norm(self.observation.velocity_m_s) < 0.02
            released = self.gripper_command == 0
            if position_ok and quiet and released:
                if self.hold_start is None:
                    self.hold_start = data.time
                if data.time - self.hold_start >= SETTINGS['placement_hold_s']:
                    self.transition(data, 'SUCCESS')
            else:
                self.hold_start = None
        # Every active skill has a deadline; retries and global time are bounded.
        if self.state not in ('SUCCESS', 'FAILED', 'SETTLE', 'VERIFY_PLACE') and data.time - self.state_start > 7.0:
            self.fail_or_retry(data, 'skill_timeout_' + self.state.lower())

    def update(self, model, data):
        tick = int((data.time + 1e-9) / SETTINGS['control_period_s'])
        if tick != self.last_tick:
            q = data.qpos[self.arm.qpos].copy()
            pose = forward_kinematics(q)
            offset_world = pose[:3, :3] @ self.offset
            tcp = pose[:3, 3] + offset_world
            error_rotation = rotation_vector(self.home[:3, :3] @ pose[:3, :3].T)
            self.observation = self.sensor.observe(float(data.time))
            fresh = self.observation is not None and self.observation.fresh(data.time, self.sensor.config.max_age_s)
            if not fresh and self.state not in ('SUCCESS', 'FAILED'):
                if self.sensor_unavailable_since is None:
                    self.sensor_unavailable_since = float(data.time)
                self.hold_start = None
                if self.state == 'VERIFY_LIFT':
                    self.state_start = float(data.time)
                # Hold measured arm configuration; do not act on stale object data.
                self.command = q.copy()
                if data.time - self.sensor_unavailable_since >= 0.5 or data.time >= SETTINGS['trial_timeout_s']:
                    self.failure_reason = 'object_sensor_unavailable'
                    self.transition(data, 'FAILED', self.failure_reason)
                self.last_tick = tick
                data.ctrl[self.arm.actuators] = self.command
                data.ctrl[self.grip_actuator] = self.gripper_command
                return
            self.sensor_unavailable_since = None
            if fresh:
                self._task_update(model, data, tcp, np.linalg.norm(error_rotation))
            j = geometric_jacobian(q)
            # A fixed TCP offset changes the linear block: omega cross offset.
            jp = j[:3] + np.cross(j[3:].T, offset_world).T
            linear = _bounded(SETTINGS['position_gain_per_s'] * (self.target - tcp), SETTINGS['linear_speed_limit_m_s'])
            angular = _bounded(SETTINGS['orientation_gain_per_s'] * error_rotation, SETTINGS['angular_speed_limit_rad_s'])
            length = SETTINGS['characteristic_length_m']
            scaled = np.vstack((jp, length * j[3:]))
            velocity = np.r_[linear, length * angular]
            qdot = scaled.T @ np.linalg.solve(scaled @ scaled.T + SETTINGS['damping_m_per_rad']**2 * np.eye(6), velocity)
            qdot *= min(1.0, SETTINGS['joint_command_rate_limit_rad_s'] / max(np.max(np.abs(qdot)), 1e-15))
            candidate = self.command + SETTINGS['control_period_s'] * qdot
            self.command = np.clip(candidate, np.maximum(self.lower, q - SETTINGS['command_lead_limit_rad']),
                                   np.minimum(self.upper, q + SETTINGS['command_lead_limit_rad']))
            self.last_tick = tick
        data.ctrl[self.arm.actuators] = self.command
        data.ctrl[self.grip_actuator] = self.gripper_command


def run_trial(displaced=False, retry=True, timestep=0.001, verbose=False, sensor_config=None):
    model = build_scene(displaced, timestep)
    data = mujoco.MjData(model)
    policy = PickPlacePolicy(model, data, retry, PositionSensor(lambda: data.body('object').xpos.copy(), sensor_config))
    rows = []
    last_state = None
    unexpected_table_contacts = 0
    numerical_failure = None
    bilateral_lift_samples = 0
    true_lift_hold_start = None
    true_lift_hold_s = 0.0
    true_transport_retained = True
    true_place_start = None
    true_place_hold_s = 0.0
    for step in range(round((SETTINGS['trial_timeout_s'] + 1) / timestep)):
        policy.update(model, data)
        mujoco.mj_forward(model, data)
        if not all(np.all(np.isfinite(a)) for a in (data.qpos, data.qvel, data.qacc)):
            numerical_failure = 'nonfinite_state'
            break
        if verbose and policy.state != last_state:
            print(f'{data.time:.2f}s: {policy.state} (attempt {policy.attempt})', flush=True)
            last_state = policy.state
        tcp = data.site('gripper/pinch').xpos.copy()
        obj = data.body('object').xpos.copy()
        sides = policy.pad_contacts(data)
        physically_retained = (obj[2] - TABLE_TOP_M - OBJECT_HALF_SIZE_M[2] >= SETTINGS['verified_lift_min_m']
                               and np.linalg.norm(obj - tcp) < 0.045)
        if policy.state == 'VERIFY_LIFT' and physically_retained:
            if true_lift_hold_start is None:
                true_lift_hold_start = data.time
            true_lift_hold_s = max(true_lift_hold_s, data.time - true_lift_hold_start)
        else:
            true_lift_hold_start = None
        if policy.state == 'TRANSFER' and not physically_retained:
            true_transport_retained = False
        pad_normal_force = {'left': 0.0, 'right': 0.0}
        max_pad_penetration = 0.0
        for contact_id, contact in enumerate(data.contact):
            pair = {int(contact.geom1), int(contact.geom2)}
            if policy.object_geom in pair:
                for side, pads in policy.pads.items():
                    if pair.intersection(pads):
                        force = np.zeros(6)
                        mujoco.mj_contactForce(model, data, contact_id, force)
                        pad_normal_force[side] += max(0.0, float(force[0]))
                        max_pad_penetration = max(max_pad_penetration, -float(contact.dist))
        if policy.state in ('VERIFY_LIFT', 'TRANSFER') and len(sides) == 2:
            bilateral_lift_samples += 1
        free_dof = model.joint('object_free').dofadr[0]
        resting = (np.linalg.norm(obj - np.r_[PLACE_XY_M, TABLE_TOP_M + OBJECT_HALF_SIZE_M[2]]) < SETTINGS['placement_tolerance_m']
                   and np.linalg.norm(data.qvel[free_dof:free_dof+3]) < 0.02
                   and policy.object_on_table(data) and not sides and policy.gripper_command == 0)
        if policy.state in ('VERIFY_PLACE', 'SUCCESS') and resting:
            if true_place_start is None:
                true_place_start = data.time
            true_place_hold_s = float(data.time - true_place_start)
        else:
            true_place_start = None
            true_place_hold_s = 0.0
        for contact in data.contact:
            names = [model.geom(g).name or '' for g in (contact.geom1, contact.geom2)]
            if 'work_table' in names and 'object_geom' not in names:
                unexpected_table_contacts += 1
        q = data.qpos[policy.arm.qpos]
        ranges = model.jnt_range[policy.arm.joints]
        actual_pose = forward_kinematics(q)
        calculated_tcp = actual_pose[:3, 3] + actual_pose[:3, :3] @ policy.offset
        row = {'time_s': float(data.time), 'state': policy.state, 'attempt': policy.attempt,
               'gripper_command_0_255': policy.gripper_command, 'bilateral_pad_contact': int(len(sides) == 2),
               'object_supported_by_table': int(policy.object_on_table(data)),
               'object_lift_m': float(obj[2] - TABLE_TOP_M - OBJECT_HALF_SIZE_M[2]),
               'tcp_target_error_m': float(np.linalg.norm(tcp - policy.target)),
               'tcp_fk_error_m': float(np.linalg.norm(tcp - calculated_tcp)),
               'joint_limit_violation': int(np.any(q < ranges[:, 0] - 1e-6) or np.any(q > ranges[:, 1] + 1e-6)),
               'contacts': int(data.ncon)}
        row.update({'left_pad_normal_force_N': pad_normal_force['left'],
                    'right_pad_normal_force_N': pad_normal_force['right'],
                    'max_pad_object_penetration_m': max_pad_penetration})
        obs = policy.observation
        row['sensor_capture_s'] = float(obs.captured_s) if obs else float('nan')
        row['sensor_age_s'] = float(data.time - obs.captured_s) if obs else float('nan')
        row['sensor_fresh'] = int(obs is not None and obs.fresh(data.time, policy.sensor.config.max_age_s))
        for j, axis in enumerate('xyz'):
            row[f'observed_object_{axis}_m'] = float(obs.position_m[j]) if obs else float('nan')
        for prefix, point in (('object', obj), ('tcp', tcp), ('target', policy.target)):
            row.update({f'{prefix}_{axis}_m': float(point[j]) for j, axis in enumerate('xyz')})
        for j in range(6):
            row[f'q{j+1}_rad'] = float(q[j])
            row[f'q{j+1}_torque_Nm'] = float(data.actuator_force[policy.arm.actuators[j]])
        rows.append(row)
        if policy.state in ('SUCCESS', 'FAILED'):
            break
        mujoco.mj_step(model, data)
    warnings = [int(w.number) for w in data.warning]
    joint_violations = sum(r['joint_limit_violation'] for r in rows)
    true_place_ok = (np.linalg.norm(data.body('object').xpos - np.r_[PLACE_XY_M, TABLE_TOP_M + OBJECT_HALF_SIZE_M[2]]) < SETTINGS['placement_tolerance_m']
                     and policy.object_on_table(data) and len(policy.pad_contacts(data)) == 0)
    verified_success = (true_place_ok and true_place_hold_s >= 0.99 and true_lift_hold_s >= 0.99 and true_transport_retained and policy.state == 'SUCCESS' and numerical_failure is None and
                        policy.lift_verified and policy.transport_retained and bilateral_lift_samples > 0
                        and unexpected_table_contacts == 0 and joint_violations == 0 and not any(warnings))
    summary = {'displaced': displaced, 'retry_enabled': retry, 'state': policy.state,
               'success': bool(verified_success),
               'failure_reason': numerical_failure or policy.failure_reason or ('ground_truth_verification_failed' if policy.state == 'SUCCESS' and not verified_success else None),
               'sensor': policy.sensor.config.metadata(), 'sensor_captures': policy.sensor.captures,
               'sensor_dropped': policy.sensor.dropped, 'true_lift_hold_s': float(true_lift_hold_s),
               'true_transport_retained': true_transport_retained, 'true_place_hold_s': true_place_hold_s,
               'attempts': policy.attempt, 'duration_s': float(data.time),
               'lift_verified': policy.lift_verified, 'lift_verification_duration_s': policy.verified_lift_duration,
               'transport_retained': policy.transport_retained, 'peak_object_lift_m': max((r['object_lift_m'] for r in rows), default=0),
               'estimated_peak_object_lift_m': policy.peak_lift_m,
               'bilateral_lift_contact_samples': bilateral_lift_samples,
               'placement_error_m': float(np.linalg.norm(data.body('object').xpos - np.r_[PLACE_XY_M, TABLE_TOP_M + OBJECT_HALF_SIZE_M[2]])),
               'unexpected_table_contacts': unexpected_table_contacts,
               'joint_limit_violation_samples': joint_violations,
               'max_tcp_fk_disagreement_m': max((r['tcp_fk_error_m'] for r in rows), default=0),
               'warning_counts': warnings,
               'max_pad_object_penetration_m': max((r['max_pad_object_penetration_m'] for r in rows), default=0),
               'gripper_ctrlrange': model.actuator_ctrlrange[policy.grip_actuator].tolist(),
               'tcp_offset_in_attachment_m': policy.offset.tolist(), 'physics_timestep_s': timestep,
               'arm_mass_kg': float(sum(model.body_mass[i] for i in range(model.nbody) if not model.body(i).name.startswith('gripper/') and model.body(i).name != 'object')),
               'gripper_mass_kg': float(sum(model.body_mass[i] for i in range(model.nbody) if model.body(i).name.startswith('gripper/'))),
               'equality_count': model.neq, 'events': policy.events}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sensor', choices=['ideal', 'noisy'], default='ideal')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--displaced', action='store_true')
    parser.add_argument('--no-retry', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('results/pick_place'))
    args = parser.parse_args()
    config = noisy_config(args.seed) if args.sensor == 'noisy' else SensorConfig(seed=args.seed)
    if args.viewer:
        from mujoco import viewer
        model = build_scene(args.displaced)
        data = mujoco.MjData(model)
        policy = PickPlacePolicy(model, data, not args.no_retry, PositionSensor(lambda: data.body('object').xpos.copy(), config))
        model.vis.global_.azimuth = 135
        model.vis.global_.elevation = -25
        model.stat.center[:] = [-0.05, 0.38, 0.30]
        model.stat.extent = 1.1
        last = [None]

        def callback(m, d):
            policy.update(m, d)
            if policy.state != last[0]:
                print(f'{d.time:.2f}s: {policy.state} (attempt {policy.attempt})', flush=True)
                last[0] = policy.state

        print('Contact-based pick-and-place. Orange block; green placement region.', flush=True)
        print('Space pauses/resumes. Close to stop. Terminal reports each skill and outcome.', flush=True)
        print('The scene holds after success/failure; it does not teleport-reset the object.', flush=True)
        mujoco.set_mjcb_control(callback)
        try:
            viewer.launch(model, data)
        finally:
            mujoco.set_mjcb_control(None)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [(False, True), (True, False), (True, True)] if args.benchmark else [(args.displaced, not args.no_retry)]
    reports, traces = [], {}
    for displaced, retry in cases:
        name = ('displaced' if displaced else 'nominal') + ('_retry' if retry else '_no_retry')
        rows, report = run_trial(displaced, retry, verbose=True, sensor_config=config)
        reports.append(report)
        traces[name] = rows
        with (args.output / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(report), flush=True)

    def git(directory, *arguments):
        r = subprocess.run(['git', '-C', str(directory), *arguments], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    m = build_scene()
    files = list(Path(__file__).parent.glob('*.py')) + list(Path('tests').glob('*.py'))
    files += [DEFAULT_SCENE, DEFAULT_SCENE.with_name('ur5e.xml'), GRIPPER_XML,
              GRIPPER_XML.with_name('LICENSE'), GRIPPER_XML.with_name('README.md')]
    summary = {'settings': SETTINGS, 'trials': reports, 'seed': args.seed, 'sensor': config.metadata(), 'randomness': 'seeded synthetic position sensing',
               'table_top_m': TABLE_TOP_M, 'object_half_size_m': OBJECT_HALF_SIZE_M.tolist(),
               'object_mass_kg': OBJECT_MASS_KG, 'object_friction': [0.6, 0.005, 0.0001],
               'pick_xy_m': PICK_XY_M.tolist(), 'placement_xy_m': PLACE_XY_M.tolist(),
               'failure_case': 'initial object shifted +90 mm in world y; first grasp uses stale nominal xy',
               'retry': 'one retry; reacquire latest fresh object observation after failed lift verification',
               'mount': 'gripper model attached rigidly at arm attachment_site; no extra adapter modeled',
               'gripper_commands': '0 open, 255 close; upstream scaled position/tendon actuator, not radians',
               'solver': {'timestep_s': m.opt.timestep, 'integrator': int(m.opt.integrator),
                          'cone': int(m.opt.cone), 'impratio': m.opt.impratio,
                          'iterations': m.opt.iterations, 'tolerance': m.opt.tolerance},
               'sensing': 'exact arm angles; object positions through configured synthetic sensor; truth restricted to provider/evaluator; no camera',
               'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                            'mujoco': mujoco.__version__, 'matplotlib': importlib.metadata.version('matplotlib')},
               'model_revision': git(DEFAULT_SCENE.parent, 'rev-parse', 'HEAD'),
               'model_status': git(DEFAULT_SCENE.parent, 'status', '--porcelain'),
               'source_revision': git(Path.cwd(), 'rev-parse', 'HEAD'),
               'source_status': git(Path.cwd(), 'status', '--porcelain'),
               'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
               'limitations': ['Simplified external gripper model and unvalidated real-world friction',
                               'Deterministic single object/shape/mass; not a statistical benchmark',
                               'No object weld/attachment; three equality constraints are internal gripper linkages',
                               'Fixed task geometry and feedback segments, not global collision-aware planning',
                               'Success is verified physical simulation behavior, not real robot validation']}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    for name, rows in traces.items():
        t = [r['time_s'] for r in rows]
        axes[0].plot(t, [1000*r['object_lift_m'] for r in rows], label=name)
        axes[1].plot(t, [1000*np.linalg.norm(np.array([r['object_x_m'], r['object_y_m']])-PLACE_XY_M) for r in rows], label=name)
        axes[2].plot(t, [r['gripper_command_0_255'] for r in rows], label=name)
        observation_error = [1000*np.linalg.norm(np.array([r[f'observed_object_{a}_m'] - r[f'object_{a}_m'] for a in 'xyz'])) for r in rows]
        axes[3].plot(t, observation_error, label=name)
        axes[4].plot(t, [1000*r['sensor_age_s'] for r in rows], label=name)
    axes[3].set_ylabel('Observation vs current truth (mm)')
    axes[4].set(xlabel='Simulation time (s)', ylabel='Observation age (ms)')
    axes[4].axhline(1000*config.max_age_s, color='gray', linestyle='--', label='Stale threshold')
    axes[0].axhline(50, color='gray', linestyle='--', label='Verified lift threshold')
    axes[0].set_ylabel('Object lift (mm)')
    axes[1].axhline(20, color='gray', linestyle='--')
    axes[1].set_ylabel('XY placement error (mm)')
    axes[2].set_ylabel('Gripper command (0–255)')
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle('Contact-based pick/place and failed-grasp retry — no object attachment')
    fig.tight_layout()
    fig.savefig(args.output / 'comparison.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
