"""360-degree image-guided sorting on a circular table; classical baseline."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import mujoco
import numpy as np
from .pick_place import build_scene, OBJECT_HALF_SIZE_M
from .color_sorting import CartesianServo, PadSensors, SortingPolicy, evaluate, save_frames
from .color_vision import RayCamera, detect_blocks, shade, COLORS
from .kinematics import axis_rotation, forward_kinematics, geometric_jacobian, rotation_vector

BASE_TRANSLATION=np.array([0.,0.,.18])
TABLE_RADIUS=.78
SOURCE_RADIUS=.48
GOAL_RADIUS=.65
GOAL_ANGLES=np.deg2rad([45,135,225,315])
DESTINATIONS=GOAL_RADIUS*np.c_[np.cos(GOAL_ANGLES),np.sin(GOAL_ANGLES)]
SAFE_Z=.52


def polar_angle(point):
    return float(np.arctan2(point[1],point[0]) % (2*np.pi))


def circular_scene(seed=0,blocks=8):
    if blocks not in (8,12,16):raise ValueError('Choose 8, 12 or 16 blocks')
    rng=np.random.default_rng(seed);sites=8 if blocks==16 else blocks
    bottom=np.tile(np.arange(4),sites//4);rng.shuffle(bottom)
    labels=bottom.copy()
    if blocks==16:
        top=bottom.copy()
        for _ in range(1000):
            rng.shuffle(top)
            if np.all(top!=bottom):break
        else:raise ValueError('Could not generate mixed pairs')
        labels=np.r_[bottom,top]
    layout=[]
    for i,label in enumerate(labels):
        site=i%sites;theta=2*np.pi*(site+.5)/sites
        if i>=sites:xy=np.array(layout[site]['initial_xy_m'])
        else:xy=(SOURCE_RADIUS+rng.uniform(-.003,.003))*np.array([np.cos(theta),np.sin(theta)])
        layout.append(dict(name='object' if i==0 else f'block_{i}',color=int(label),
                           initial_xy_m=xy.tolist(),initial_z_m=.245 if i>=sites else .205,
                           yaw_rad=float(theta-np.pi/2),rgba=[*shade(int(label),rng),1.]))
    def setup(spec):
        spec.delete(spec.body('object'));spec.delete(spec.geom('placement_region'))
        table=spec.geom('work_table');table.type=mujoco.mjtGeom.mjGEOM_CYLINDER
        table.pos=[0,0,.09];table.size=[TABLE_RADIUS,.09,0];table.rgba=[.22,.27,.32,1]
        spec.body('base').pos=BASE_TRANSLATION
        for i,item in enumerate(layout):
            yaw=item['yaw_rad']
            b=spec.worldbody.add_body(name=item['name'],pos=[*item['initial_xy_m'],item['initial_z_m']],
                                     quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)])
            b.add_freejoint(name=f'block_free_{i}')
            b.add_geom(name=f'block_geom_{i}',type=mujoco.mjtGeom.mjGEOM_BOX,size=OBJECT_HALF_SIZE_M,
                       mass=.06,rgba=item['rgba'],friction=[.6,.005,.0001])
        for c,xy in enumerate(DESTINATIONS):
            spec.worldbody.add_geom(name=f'goal_{c}',type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[*xy,.1804],size=[.036,.0004,0],rgba=[*shade(c,np.random.default_rng(c)),.4],
                group=5,contype=0,conaffinity=0)
    return build_scene(scene_setup=setup),layout


def annular_route(start,goal):
    """Lift, move radially out, follow a polar arc, then approach the goal.

    Angle is deliberately restricted to [0, 2pi], so crossing its seam takes the
    long arc. This avoids accumulating base/wrist turns in the current IK branch.
    Chord spacing <=0.16 rad keeps the TCP outside the central exclusion disk.
    This constrains the TCP route, not the swept volume of every arm link.
    """
    start=np.asarray(start,dtype=float);goal=np.asarray(goal,dtype=float)
    a,b=polar_angle(start),polar_angle(goal)
    radius=max(np.linalg.norm(start[:2]),np.linalg.norm(goal[:2]),.48)
    points=[np.r_[start[:2],SAFE_Z],np.array([radius*np.cos(a),radius*np.sin(a),SAFE_Z])]
    for angle in np.linspace(a,b,max(2,int(np.ceil(abs(b-a)/.16))+1))[1:]:
        points.append(np.array([radius*np.cos(angle),radius*np.sin(angle),SAFE_Z]))
    points.append(np.r_[goal[:2],SAFE_Z])
    if abs(goal[2]-SAFE_Z)>1e-8:points.append(goal.copy())
    return points


class CircularPolicy(SortingPolicy):
    def __init__(self,model,data,inventory):
        super().__init__(model,data,inventory,'fixed','local')
        self.servo=CartesianServo(model,data,BASE_TRANSLATION)
        self.reference_rotation=self.servo.rotation.copy()
        self.camera=RayCamera(model,width=480,height=480,origin=[0,0,1.5],fovy_deg=70)
        self.destinations=DESTINATIONS.copy();self.deadline_s=1800
        self.travel_z=SAFE_Z;self.route=[];self.after_route=None;self.view_tries=0
        self.servo.target=self.servo.pose(data)[0].copy()
        self.decisions=[]

    def target(self,point):
        self.servo.target=np.array(point,dtype=float)
        self.servo.rotation=axis_rotation([0,0,1],polar_angle(point)-np.pi/2)@self.reference_rotation

    def observe(self,data):
        rgb,depth=self.camera.capture(data)
        detections=detect_blocks(rgb,depth,self.camera,radial_workspace=True,max_extent=.054)
        frame=(rgb.copy(),depth.copy(),detections)
        if self.initial_frame is None:self.initial_frame=frame
        self.final_frame=frame
        self.observations.append(dict(time_s=float(data.time),detections=[dict(color=COLORS[d.color],center_m=d.center_m,pixels=d.pixels) for d in detections]))
        return detections

    def navigate(self,data,goal,after):
        self.route=annular_route(self.servo.pose(data)[0],goal)
        self.after_route=after;self.transition(data,'TRANSIT');self.target(self.route.pop(0))

    def another_view(self,data,reason):
        if self.view_tries>=3:return self.fail(data,reason)
        self.view_tries+=1;self.view_fallbacks+=1
        angle=np.deg2rad([90,210,330][self.view_tries-1])
        self.navigate(data,[.34*np.cos(angle),.34*np.sin(angle),.62],'OBSERVE')

    def task_tick(self,model,data):
        elapsed=data.time-self.started;near=self.servo.near(data)
        if data.time>self.deadline_s:return self.fail(data,'task_timeout')
        if elapsed>15 and self.state not in ('SUCCESS','FAILED'):return self.fail(data,'segment_timeout_'+self.state.lower())
        if self.state=='SETTLE' and data.time>1 and near:self.transition(data,'OBSERVE')
        elif self.state=='OBSERVE' and elapsed>.3:
            detections=self.observe(data)
            if self.pending is not None:
                color,z=self.pending
                valid=[d for d in detections if d.color==color and np.linalg.norm(np.array(d.center_m)[:2]-self.destinations[color])<.012 and abs(d.center_m[2]-z)<.008]
                if not valid:return self.another_view(data,'placement_not_visible_or_incorrect')
                self.counts[color]+=1;self.moves+=1;self.pending=None
            if self.counts.sum()==self.inventory:return self.transition(data,'SUCCESS')
            candidates=[d for d in detections if .42<np.linalg.norm(d.center_m[:2])<.55]
            if not candidates:return self.another_view(data,'no_visible_source_block')
            theta=polar_angle(self.servo.pose(data)[0])
            def cost(d):
                a=polar_angle(d.center_m);b=polar_angle(self.destinations[d.color])
                return abs(a-theta)+abs(b-a)
            d=min(candidates,key=cost)
            self.source=np.array(d.center_m);self.grasp=self.source+[0,0,.012]
            self.place=np.r_[self.destinations[d.color],.20+.04*self.counts[d.color]]
            self.pending=(d.color,float(self.place[2]));self.view_tries=0
            self.decisions.append(dict(time_s=float(data.time),color=COLORS[d.color],source_m=self.source.tolist(),destination_m=self.place.tolist()))
            self.navigate(data,np.r_[self.source[:2],SAFE_Z],'DESCEND_PICK')
        elif self.state=='TRANSIT':
            p,r,_=self.servo.pose(data)
            angle_error=np.linalg.norm(rotation_vector(self.servo.rotation@r.T))
            close=(np.linalg.norm(self.servo.target-p)<.012 and angle_error<.05) if self.route else near
            if close:
                if self.route:self.target(self.route.pop(0));self.started=float(data.time)
                else:
                    after=self.after_route
                    self.transition(data,after)
                    if after=='DESCEND_PICK':self.target(self.grasp)
                    elif after=='DESCEND_PLACE':self.target(self.place+[0,0,.015])
        elif self.state=='DESCEND_PICK' and near:
            self.grip=255;self.transition(data,'CLOSE')
        elif self.state=='CLOSE' and elapsed>1.2:
            force,gap=self.pads.read(model,data)
            if min(force.values())<.05 or gap<.025:return self.fail(data,'unconfirmed_grasp')
            self.transition(data,'LIFT');self.target(np.r_[self.source[:2],SAFE_Z])
        elif self.state=='LIFT' and near:
            force,gap=self.pads.read(model,data)
            if min(force.values())<.05 or gap<.025:return self.fail(data,'grasp_lost_on_lift')
            self.navigate(data,np.r_[self.place[:2],SAFE_Z],'DESCEND_PLACE')
        elif self.state=='DESCEND_PLACE' and near:
            self.grip=0;self.transition(data,'RELEASE')
        elif self.state=='RELEASE' and elapsed>1:
            self.transition(data,'RETREAT');self.target(np.r_[self.place[:2],SAFE_Z])
        elif self.state=='RETREAT' and near:self.transition(data,'OBSERVE')


def reachability_check(blocks=8,seed=0):
    """Numerical pose-IK check at all source and final-level destination poses.

    Independent q iterations only; never teleports the running physics robot.
    This is an endpoint check, not a collision-free-path guarantee.
    """
    model,layout=circular_scene(seed,blocks);data=mujoco.MjData(model)
    servo=CartesianServo(model,data,BASE_TRANSLATION);home=servo.command.copy();ref=servo.rotation.copy()
    home_angle=polar_angle(servo.pose(data)[0]);reports=[]
    targets=[np.r_[item['initial_xy_m'],.20+(.04 if item['initial_z_m']>.22 else 0)+.012] for item in layout]
    targets += [np.r_[xy,.20+.04*(blocks//4-1)+.015] for xy in DESTINATIONS]
    for target in targets:
        theta=polar_angle(target);q=home.copy();q[0]+=theta-home_angle
        desired=axis_rotation([0,0,1],theta-np.pi/2)@ref
        for _ in range(400):
            pose=forward_kinematics(q);off=pose[:3,:3]@servo.offset
            error=target-(BASE_TRANSLATION+pose[:3,3]+off);angle=rotation_vector(desired@pose[:3,:3].T)
            if np.linalg.norm(error)<1e-5 and np.linalg.norm(angle)<1e-4:break
            j=geometric_jacobian(q);j[:3]+=np.cross(j[3:].T,off).T;j[3:]*=.3
            step=j.T@np.linalg.solve(j@j.T+.01**2*np.eye(6),np.r_[error,.3*angle])
            step*=min(1,.15/max(np.max(np.abs(step)),1e-15));q=np.clip(q+step,servo.lower,servo.upper)
        reports.append(dict(theta_deg=float(np.rad2deg(theta)),position_error_m=float(np.linalg.norm(error)),orientation_error_rad=float(np.linalg.norm(angle)),reachable=bool(np.linalg.norm(error)<1e-4 and np.linalg.norm(angle)<1e-3)))
    return reports


def run(seed=0,blocks=8,output=Path('results/circular_sorting'),verbose=True):
    model,layout=circular_scene(seed,blocks);data=mujoco.MjData(model);policy=CircularPolicy(model,data,blocks)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    block_ids=[model.body(i['name']).id for i in layout]
    block_geoms={model.geom(f'block_geom_{i}').id for i in range(blocks)}
    table=model.geom('work_table').id;body_names=[model.body(int(i)).name or '' for i in model.geom_bodyid]
    robot=np.array([model.geom_bodyid[i]!=0 and i not in block_geoms for i in range(model.ngeom)])
    gripper=np.array([n.startswith('gripper/') for n in body_names])
    contacts=dict(robot_table=0,robot_nonselected_block=0,robot_self=0)
    rows=[];last=None;selected=None;decision_count=0;violations=0;stable_since=None;minimum_radius=1.
    for step in range(round((policy.deadline_s+5)/model.opt.timestep)):
        policy.update(model,data);mujoco.mj_forward(model,data)
        if verbose and policy.state!=last:
            print(f'{data.time:.2f}s {policy.state} {policy.counts.tolist()}',flush=True);last=policy.state
        if len(policy.decisions)>decision_count:
            nearest=min(range(blocks),key=lambda i:np.linalg.norm(data.xpos[block_ids[i]]-policy.source))
            selected=model.geom(f'block_geom_{nearest}').id;decision_count=len(policy.decisions)
        for c in data.contact:
            a,b=int(c.geom1),int(c.geom2)
            if table in (a,b) and (robot[b] if a==table else robot[a]):contacts['robot_table']+=1
            if (a in block_geoms) != (b in block_geoms):
                obj,other=(a,b) if a in block_geoms else (b,a)
                if robot[other] and (not gripper[other] or obj!=selected):contacts['robot_nonselected_block']+=1
            if robot[a] and robot[b] and not (gripper[a] and gripper[b]):contacts['robot_self']+=1
        q=data.qpos[policy.servo.arm.qpos];limits=model.jnt_range[policy.servo.arm.joints]
        violations+=int(np.any(q<limits[:,0]-1e-6) or np.any(q>limits[:,1]+1e-6))
        tcp=policy.servo.pose(data)[0];minimum_radius=min(minimum_radius,float(np.linalg.norm(tcp[:2])))
        if not np.all(np.isfinite(data.qpos)):policy.fail(data,'nonfinite_state')
        if step%10==0:
            row=dict(time_s=float(data.time),state=policy.state,moves=policy.moves)
            for a,v in zip('xyz',tcp):row[f'tcp_{a}_m']=float(v)
            for i,body in enumerate(block_ids):
                for a,v in zip('xyz',data.xpos[body]):row[f'block_{i}_{a}_m']=float(v)
            rows.append(row)
        if policy.state=='FAILED':break
        if policy.state=='SUCCESS':
            valid,_=evaluate(model,data,layout,DESTINATIONS)
            if valid:
                if stable_since is None:stable_since=data.time
                if data.time-stable_since>=2:break
            else:stable_since=None
            if data.time-policy.started>4:break
        mujoco.mj_step(model,data)
    valid,items=evaluate(model,data,layout,DESTINATIONS);warnings=[int(w.number) for w in data.warning]
    success=bool(policy.state=='SUCCESS' and valid and stable_since is not None and data.time-stable_since>=2 and not any(contacts.values()) and violations==0 and not any(warnings))
    summary=dict(success=success,failure=policy.failure or (None if success else 'physical_verification_failed'),state=policy.state,
        seed=seed,blocks=blocks,duration_s=float(data.time),moves=policy.moves,counts=policy.counts.tolist(),contacts=contacts,
        joint_limit_violation_samples=violations,warnings=warnings,minimum_tcp_radius_m=minimum_radius,
        stable_final_s=0 if stable_since is None else float(data.time-stable_since),items=items,layout=layout,
        decisions=policy.decisions,events=policy.events,observations=policy.observations,view_fallbacks=policy.view_fallbacks,
        camera=policy.camera.metadata(),destinations_xy_m=DESTINATIONS.tolist(),base_translation_m=BASE_TRANSLATION.tolist(),
        table_radius_m=TABLE_RADIUS,transit_tcp_z_m=SAFE_Z,terminal_tcp_m=tcp.tolist(),terminal_target_m=policy.servo.target.tolist(),
        versions=dict(python=platform.python_version(),numpy=np.__version__,mujoco=mujoco.__version__),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        model_revision='370c43965323c0944b433b202aac5058b5f907a9',
        limitations=['Classical baseline, not learned','Radially oriented squares; orientation is a scene assumption, not estimated',
                     'Ideal RGB-D ray image/depth; known calibration/dimensions','Annular TCP waypoints, not full-link collision-free planning',
                     'One prescribed IK angular branch; seam crossing uses long arcs','Physics checks do not validate a real robot'])
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (output/'trace.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_frames(policy,output)
    print(json.dumps({k:summary[k] for k in ('success','failure','duration_s','moves','counts','contacts')}),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed',type=float,default=1.,help='Viewer pacing multiplier only; physics timestep and control limits unchanged')
    parser.add_argument('--viewer',action='store_true');parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--blocks',type=int,choices=[8,12,16],default=8)
    parser.add_argument('--check-reachability',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('results/circular_sorting'))
    args=parser.parse_args()
    if not np.isfinite(args.speed) or args.speed<=0:parser.error('--speed must be finite and positive')
    if args.check_reachability:
        print(json.dumps(reachability_check(args.blocks,args.seed),indent=2));return
    if args.viewer:
        from mujoco import viewer
        m,layout=circular_scene(args.seed,args.blocks);d=mujoco.MjData(m);policy=CircularPolicy(m,d,args.blocks)
        m.vis.global_.realtime=args.speed
        m.stat.center[:]=[0,0,.30];m.stat.extent=1.9;m.vis.global_.azimuth=130;m.vis.global_.elevation=-40
        last=[None]
        def callback(model,data):
            policy.update(model,data)
            if policy.state!=last[0]:print(f'{data.time:.2f}s {policy.state} {policy.counts.tolist()}',flush=True);last[0]=policy.state
        print('Full circular table. Fixed colored goals at the outer ring. Space pauses.',flush=True)
        mujoco.set_mjcb_control(callback)
        try:viewer.launch(m,d)
        finally:mujoco.set_mjcb_control(None)
    else:
        report=run(args.seed,args.blocks,args.output)
        if not report['success']:raise SystemExit(1)


if __name__=='__main__':main()
