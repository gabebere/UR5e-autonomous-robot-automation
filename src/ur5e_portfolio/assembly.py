"""Stage-one rigid-tool insertion fixture; no physical grasp is claimed."""
import argparse
import csv
import json
import hashlib
import platform
from pathlib import Path

import mujoco
import numpy as np

from .pick_place import build_scene
from .color_sorting import CartesianServo

NOMINAL = np.array([-.133998, .491999])
TOP = .24
TIP_OFFSET = .2058
MASS = .08


def assembly_scene(offset=(0., 0.), timestep=.001, blocked=False):
    offset = np.asarray(offset, dtype=float)
    if offset.shape != (2,) or not np.all(np.isfinite(offset)):
        raise ValueError('offset must contain two finite metres')
    def setup(spec):
        spec.delete(spec.body('object'))
        spec.delete(spec.geom('placement_region'))
        site = spec.site('attachment_site')
        tool = site.parent.add_body(name='assembly_tool', pos=site.pos, quat=site.quat)
        tool.add_site(name='wrist_wrench', size=[.006])
        tool.add_geom(name='peg', type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=[0, 0, .1808], size=[.006, .008, .025], mass=MASS,
                      rgba=[1., .55, .1, 1.], friction=[.4, .005, .0001])
        for kind, name in ((mujoco.mjtSensor.mjSENS_FORCE, 'wrist_force'),
                           (mujoco.mjtSensor.mjSENS_TORQUE, 'wrist_torque')):
            spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE,
                            objname='wrist_wrench')
        centre = NOMINAL + offset
        # Explicit four walls preserve an actual rectangular opening.
        for axis, half_opening in enumerate((.0065, .0085)):
            for sign in (-1, 1):
                xy = centre.copy(); xy[axis] += sign * (half_opening + .008)
                size = [.03, .03, .0125]; size[axis] = .008
                spec.worldbody.add_geom(name=f'socket_{axis}_{sign}',
                    type=mujoco.mjtGeom.mjGEOM_BOX, pos=[*xy, TOP-.0125], size=size,
                    rgba=[.2, .55, .8, 1.], friction=[.4, .005, .0001])
        if blocked:
            spec.worldbody.add_geom(name='socket_obstruction', type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[*centre, TOP-.002], size=[.0065, .0085, .002], rgba=[.8,.2,.2,1])
    return build_scene(timestep=timestep, scene_setup=setup)


class WristSensor:
    """Peg-only wrench at its mount, gravity compensated; quasi-static use.

    MuJoCo reports the parent-on-child wrench. Negation after gravity
    compensation gives external environment-on-tool load in world axes.
    Torque remains about the sensor origin, not the tip.
    """
    def __init__(self, model):
        self.force = model.sensor('wrist_force').adr[0]
        self.torque = model.sensor('wrist_torque').adr[0]
        self.site = model.site('wrist_wrench').id

    def read(self, model, data):
        r = data.site_xmat[self.site].reshape(3,3)
        gravity = MASS * model.opt.gravity
        raw_f = r @ data.sensordata[self.force:self.force+3]
        raw_t = r @ data.sensordata[self.torque:self.torque+3]
        return -(raw_f + gravity), -(raw_t + np.cross(r @ np.array([0,0,.1808]), gravity))


class InsertionPolicy:
    """Encoder/wrench-only position baseline, with a monitored load stop."""
    def __init__(self, model, data):
        self.servo = CartesianServo(model, data)
        self.servo.offset = np.array([0,0,TIP_OFFSET])
        self.sensor = WristSensor(model)
        self.state = 'APPROACH'; self.reason = None; self.last_tick = -1
        self.servo.target = np.r_[NOMINAL, TOP+.025]
        self.force = np.zeros(3); self.torque = np.zeros(3)
        self.events = []; self.peak_force = 0.; self.dwell = None
        self.raw_peak_force = 0.; self.raw_peak_torque = 0.

    def transition(self, data, state, reason=None):
        self.events.append(dict(time_s=float(data.time), state=state, reason=reason))
        self.state = state; self.reason = reason

    def update(self, model, data):
        # Monitor every physics callback; task/reference updates remain at 100 Hz.
        force, torque = self.sensor.read(model, data)
        self.raw_peak_force = max(self.raw_peak_force, float(np.linalg.norm(force)))
        self.raw_peak_torque = max(self.raw_peak_torque, float(np.linalg.norm(torque)))
        if self.state not in ('DONE','ABORT') and data.time > 1 and (
                not np.all(np.isfinite(np.r_[force,torque])) or abs(force[2])>10
                or np.linalg.norm(force[:2])>5 or np.linalg.norm(torque)>.5):
            self.servo.target = self.servo.pose(data)[0]+[0,0,.015]
            self.transition(data,'ABORT','load_limit_or_invalid_wrench')
        tick = int(round(data.time/.01))
        if tick == self.last_tick: return
        self.last_tick = tick
        self.force, self.torque = self.sensor.read(model, data)
        self.peak_force = max(self.peak_force, float(np.linalg.norm(self.force)))
        p = self.servo.pose(data)[0]
        if self.state not in ('DONE','ABORT'):
            if not np.all(np.isfinite(np.r_[self.force,self.torque,p])):
                self.servo.target = p.copy(); self.transition(data,'ABORT','invalid_measurement')
            elif data.time > 1 and (abs(self.force[2])>10 or np.linalg.norm(self.force[:2])>5
                                      or np.linalg.norm(self.torque)>.5):
                self.servo.target = p + [0,0,.015]
                self.transition(data,'ABORT','load_limit')
            elif data.time > 25:
                self.servo.target = p + [0,0,.015]; self.transition(data,'ABORT','timeout')
            elif self.state == 'APPROACH' and data.time>1 and self.servo.near(data):
                self.transition(data,'INSERT')
            elif self.state == 'INSERT':
                self.servo.target[2] = max(TOP-.015, self.servo.target[2]-.00003)
                if p[2] < TOP-.014:
                    if self.dwell is None: self.dwell = data.time
                    elif data.time-self.dwell > .5: self.transition(data,'DONE','encoder_depth')
                else: self.dwell = None
        self.servo.tick(model,data,0)


def run(offset_mm=0., output=Path('results/assembly'), blocked=False, timestep=.001):
    model=assembly_scene((offset_mm/1000,0),timestep,blocked)
    data=mujoco.MjData(model); policy=InsertionPolicy(model,data)
    rows=[]; stopped=None
    while data.time<28:
        policy.update(model,data)
        if len(rows)==0 or data.time-rows[-1][0]>=.0099:
            p=policy.servo.pose(data)[0]
            rows.append([float(data.time),*p,*policy.force,*policy.torque,policy.state])
        mujoco.mj_step(model,data)
        if policy.state in ('DONE','ABORT'):
            if stopped is None: stopped=data.time
            if data.time-stopped>.5: break
    # Independent true geometry scoring; never passed into the policy.
    pose=data.body('assembly_tool'); rotation=pose.xmat.reshape(3,3)
    tip=pose.xpos+rotation@np.array([0,0,TIP_OFFSET])
    error=tip[:2]-(NOMINAL+[offset_mm/1000,0])
    speed=float(np.linalg.norm(data.qvel[policy.servo.arm.dofs]))
    angle=float(np.arccos(np.clip(-rotation[2,2],-1,1)))
    warnings={str(i):int(w.number) for i,w in enumerate(data.warning)}
    report=dict(policy_state=policy.state,reason=policy.reason,
        success=bool(policy.state=='DONE' and np.all(np.abs(error)<.0005)
                     and tip[2]<TOP-.014 and angle<np.deg2rad(.5) and speed<.01
                     and not blocked and not any(warnings.values())), tip_m=tip.tolist(),xy_error_m=error.tolist(),
        peak_force_n=policy.peak_force,duration_s=float(data.time),offset_mm=offset_mm,
        physics_sampled_peak_force_n=policy.raw_peak_force,physics_sampled_peak_torque_nm=policy.raw_peak_torque,
        tilt_rad=angle,joint_velocity_norm_rad_s=speed,warnings=warnings,
        timestep_s=timestep,blocked=blocked,events=policy.events,
        mujoco_version=mujoco.__version__,numpy_version=np.__version__,python_version=platform.python_version(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path(__file__).with_name('color_sorting.py'),Path(__file__).with_name('pick_place.py'))},
        fixture='rigid mounted peg; no grasp')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'trace.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['time_s','x','y','z','fx','fy','fz','tx','ty','tz','state']);writer.writerows(rows)
    print(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--viewer',action='store_true');p.add_argument('--offset-mm',type=float,default=0.)
    p.add_argument('--blocked',action='store_true');p.add_argument('--output',type=Path,default=Path('results/assembly'))
    args=p.parse_args()
    if not np.isfinite(args.offset_mm) or abs(args.offset_mm)>10:p.error('offset must be finite and within 10 mm')
    if args.viewer:
        from mujoco import viewer
        model=assembly_scene((args.offset_mm/1000,0),blocked=args.blocked)
        data=mujoco.MjData(model);policy=InsertionPolicy(model,data)
        model.stat.center[:]=[*NOMINAL,.28];model.stat.extent=.6
        last=[None]
        def callback(m,d):
            policy.update(m,d)
            if last[0]!=policy.state:print(f'{d.time:.2f}s {policy.state}: {policy.reason}',flush=True);last[0]=policy.state
        mujoco.set_mjcb_control(callback)
        try:viewer.launch(model,data)
        finally:mujoco.set_mjcb_control(None)
    else:run(args.offset_mm,args.output,args.blocked)


if __name__=='__main__': main()
