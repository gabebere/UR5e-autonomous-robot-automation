"""First color sorting milestone: image-guided, physical eight-block stacking.

Classical baseline; no trained policy or global collision planner is claimed.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import mujoco
import numpy as np
from .pick_place import build_scene, TABLE_TOP_M, OBJECT_HALF_SIZE_M, SETTINGS, _bounded
from .simulation import ArmMapping
from .kinematics import forward_kinematics, geometric_jacobian, rotation_vector
from .color_vision import COLORS, RayCamera, detect_blocks, shade

OUTPUT_XY=np.array([[-.20,.34],[-.08,.34],[.04,.34],[.16,.34]])
PARK=np.array([-.27,.26,.39])
TRAVEL_Z=.39


def sorting_scene(seed=0, arrangement="separated"):
    if arrangement not in ("separated", "mixed", "cluttered"):
        raise ValueError("Unknown starting arrangement")
    rng=np.random.default_rng(seed)
    labels=np.tile(np.arange(4),2);rng.shuffle(labels)
    if arrangement in ('mixed','cluttered'):
        loose=rng.permutation(4);lower=rng.permutation(4);upper=np.roll(lower,1)
        labels=np.r_[loose,lower,upper]
        if arrangement=='cluttered':
            labels=np.r_[loose,lower,np.roll(loose,1),upper]
    layout=[]
    for i,label in enumerate(labels):
        row=(i//4)%2 if arrangement=='cluttered' else min(i//4,1)
        xy=np.array([[-.20,-.08,.04,.16][i%4], [.49,.61][row]])
        if arrangement in ('mixed','cluttered') and i>=8:
            xy=np.array(layout[i-(8 if arrangement=='cluttered' else 4)]['initial_xy_m'])
        else:
            xy+=rng.uniform(-.004,.004,2)
        initial_z=.245 if arrangement in ('mixed','cluttered') and i>=8 else .205
        layout.append(dict(name='object' if i==0 else f'block_{i}', color=int(label),
                           initial_xy_m=xy.tolist(),initial_z_m=initial_z,rgba=[*shade(int(label),rng),1.]))
    def setup(spec):
        spec.delete(spec.body('object'));spec.delete(spec.geom('placement_region'))
        table=spec.geom('work_table');table.pos=[0,.52,.09];table.size=[.33,.24,.09]
        for i,item in enumerate(layout):
            body=spec.worldbody.add_body(name=item['name'],pos=[*item['initial_xy_m'],item['initial_z_m']])
            body.add_freejoint(name=f'block_free_{i}')
            body.add_geom(name=f'block_geom_{i}',type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=OBJECT_HALF_SIZE_M,mass=.06,rgba=item['rgba'],friction=[.6,.005,.0001])
        for color,xy in enumerate(OUTPUT_XY):
            # Goal colors are visual guides; group 5 is excluded from camera rays.
            spec.worldbody.add_geom(name=f'goal_{color}',type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[*xy,.1803],size=[.028,.028,.0003],rgba=[*(([1,.15,.15],[.15,.8,.2],[1,.8,.1],[.15,.3,1])[color]),.35],
                contype=0,conaffinity=0,group=5)
    return build_scene(scene_setup=setup),layout


class CartesianServo:
    """Same independent FK/J and 100 Hz DLS method as the pick/place baseline."""
    def __init__(self,model,data,base_translation=None):
        self.base_translation=np.zeros(3) if base_translation is None else np.asarray(base_translation,dtype=float)
        self.arm=ArmMapping.from_model(model);self.arm.reset_home(model,data)
        self.command=data.qpos[self.arm.qpos].copy()
        self.rotation=forward_kinematics(self.command)[:3,:3]
        self.offset=np.array([0,0,.1558])
        self.lower=np.maximum(model.jnt_range[self.arm.joints,0],model.actuator_ctrlrange[self.arm.actuators,0])
        self.upper=np.minimum(model.jnt_range[self.arm.joints,1],model.actuator_ctrlrange[self.arm.actuators,1])
        self.gripper=model.actuator('gripper/fingers_actuator').id
        self.target=self.pose(data)[0]

    def pose(self,data):
        pose=forward_kinematics(data.qpos[self.arm.qpos]);offset=pose[:3,:3]@self.offset
        return self.base_translation+pose[:3,3]+offset,pose[:3,:3],offset

    def near(self,data):
        p,r,_=self.pose(data)
        return np.linalg.norm(self.target-p)<.002 and np.linalg.norm(rotation_vector(self.rotation@r.T))<np.deg2rad(2)

    def tick(self,model,data,grip):
        q=data.qpos[self.arm.qpos];p,r,offset=self.pose(data)
        j=geometric_jacobian(q);jp=j[:3]+np.cross(j[3:].T,offset).T
        scaled=np.vstack((jp,.3*j[3:]))
        velocity=np.r_[_bounded(3*(self.target-p),.08),.3*_bounded(3*rotation_vector(self.rotation@r.T),.3)]
        qdot=scaled.T@np.linalg.solve(scaled@scaled.T+.02**2*np.eye(6),velocity)
        qdot*=min(1,.4/max(np.max(np.abs(qdot)),1e-15))
        self.command=np.clip(self.command+.01*qdot,np.maximum(self.lower,q-.15),np.minimum(self.upper,q+.15))
        data.ctrl[self.arm.actuators]=self.command;data.ctrl[self.gripper]=grip


class PadSensors:
    """Ideal bilateral pad-force and finger-opening observations, no object IDs."""
    def __init__(self,model):
        self.pads={side:{model.geom(f'gripper/{side}_pad{i}').id for i in (1,2)} for side in ('left','right')}

    def read(self,model,data):
        forces={side:0. for side in self.pads}
        for i,c in enumerate(data.contact):
            pair={int(c.geom1),int(c.geom2)}
            if not any(pair & pads for pads in self.pads.values()):continue
            wrench=np.zeros(6);mujoco.mj_contactForce(model,data,i,wrench)
            for side,pads in self.pads.items():
                if pair & pads:forces[side]+=max(0,float(wrench[0]))
        gap=np.linalg.norm(data.geom('gripper/left_pad1').xpos-data.geom('gripper/right_pad1').xpos)
        return forces,float(gap)


def choose_existing_anchors(detections,tcp):
    """Choose one observed floor block per color; preserve these as stack bases.

    No hidden labels/poses: z≈0.20 establishes a single block on the known table.
    Initially stacked blocks are not anchors because their hidden colors are unknown.
    """
    anchors=[]
    for color in range(4):
        candidates=[d for d in detections if d.color==color and abs(d.center_m[2]-.20)<.008]
        if not candidates:return None
        nearest=min(candidates,key=lambda d:np.linalg.norm(np.array(d.center_m)-tcp))
        anchors.append(np.array(nearest.center_m)[:2])
    return np.array(anchors)


class SortingPolicy:
    """Only camera detections, encoders and pad sensors inform task decisions."""
    def __init__(self,model,data,inventory=8,destinations="fixed",observation="park"):
        self.observation_mode=observation;self.buffer_moves=0;self.pending_kind="sort"
        self.view_fallbacks=0;self.local_view=False;self.travel_z=.43 if inventory>=16 else TRAVEL_Z
        self.deadline_s=600 if inventory>=16 else 300
        self.inventory=inventory;self.destination_mode=destinations
        self.destinations=OUTPUT_XY.copy();self.kept_in_place=0;self.anchors_chosen=False
        self.servo=CartesianServo(model,data);self.camera=RayCamera(model);self.pads=PadSensors(model)
        self.state='SETTLE';self.started=0.;self.last_tick=-1;self.grip=0
        self.counts=np.zeros(4,dtype=int);self.moves=0;self.events=[];self.failure=None
        self.pending=None;self.initial_frame=None;self.final_frame=None;self.observations=[]
        self.servo.target=PARK.copy()

    def transition(self,data,state,target=None,reason=None):
        self.events.append(dict(time_s=float(data.time),from_state=self.state,to_state=state,
                                counts=self.counts.tolist(),reason=reason))
        self.state=state;self.started=float(data.time)
        if target is not None:self.servo.target=np.array(target,dtype=float)

    def fail(self,data,reason):
        self.failure=reason;self.transition(data,'FAILED',reason=reason)

    def observe(self,data):
        rgb,depth=self.camera.capture(data);detections=detect_blocks(rgb,depth,self.camera)
        frame=(rgb.copy(),depth.copy(),detections)
        if self.initial_frame is None:self.initial_frame=frame
        self.final_frame=frame
        self.observations.append(dict(time_s=float(data.time),detections=[dict(color=COLORS[d.color],center_m=d.center_m,pixels=d.pixels) for d in detections]))
        return detections

    def fallback_view(self,data,reason):
        if self.local_view:
            self.local_view=False;self.view_fallbacks+=1
            self.transition(data,'PARK',PARK)
        else:
            self.fail(data,reason)

    def begin_pick(self,data,detection,place,kind):
        self.color=detection.color;self.source=np.array(detection.center_m)
        self.grasp=self.source+[0,0,.012];self.place=np.array(place,dtype=float)
        self.pending=(self.color,float(self.place[2]));self.pending_kind=kind
        self.transition(data,'ABOVE_PICK',np.r_[self.source[:2],self.travel_z])

    def task_tick(self,model,data):
        elapsed=data.time-self.started;near=self.servo.near(data)
        if data.time>self.deadline_s:return self.fail(data,'task_timeout')
        if elapsed>18 and self.state not in ('SUCCESS','FAILED'):return self.fail(data,'skill_timeout_'+self.state.lower())
        if self.state=='SETTLE' and data.time>1 and near:self.transition(data,'OBSERVE')
        elif self.state in ('PARK','LOOK') and near:self.transition(data,'OBSERVE')
        elif self.state=='OBSERVE' and elapsed>.3:
            detections=self.observe(data)
            if self.pending is not None:
                color,expected_z=self.pending
                valid=[d for d in detections if d.color==color and
                       np.linalg.norm(np.array(d.center_m)[:2]-self.place[:2])<.012 and abs(d.center_m[2]-expected_z)<.008]
                if not valid:return self.fallback_view(data,'placement_not_visually_verified')
                if self.pending_kind=='buffer':self.buffer_moves+=1
                else:self.counts[color]+=1
                self.moves+=1;self.pending=None
            if not self.anchors_chosen:
                if self.destination_mode=='existing':
                    # Buffer-region floor blocks are excluded from anchor selection:
                    # their role is temporary storage while source bases are exposed.
                    chosen=choose_existing_anchors([d for d in detections if d.center_m[1]>.43],self.servo.pose(data)[0])
                    if chosen is None:
                        if self.inventory<16:return self.fallback_view(data,'missing_visible_floor_anchor')
                        blockers=[d for d in detections if .43<d.center_m[1]<.55 and d.center_m[2]>.225]
                        free=[xy for xy in OUTPUT_XY if not any(np.linalg.norm(np.array(d.center_m)[:2]-xy)<.05 for d in detections)]
                        if not blockers or not free:return self.fallback_view(data,'no_visible_buffer_action')
                        d=min(blockers,key=lambda d:np.linalg.norm(np.array(d.center_m)-self.servo.pose(data)[0]))
                        xy=min(free,key=lambda xy:np.linalg.norm(xy-np.array(d.center_m)[:2]))
                        return self.begin_pick(data,d,np.r_[xy,.20],'buffer')
                    self.destinations=chosen
                    for color,xy in enumerate(chosen):model.geom_pos[model.geom(f'goal_{color}').id,:2]=xy
                    self.counts[:]=1;self.kept_in_place=4
                self.anchors_chosen=True
            if int(self.counts.sum())==self.inventory:return self.transition(data,'SUCCESS')
            candidates=[d for d in detections if d.center_m[1]>.29 and
                        not any(np.linalg.norm(np.array(d.center_m)[:2]-xy)<.025 for xy in self.destinations)]
            if not candidates:return self.fallback_view(data,'no_visible_source_block')
            tcp=self.servo.pose(data)[0]
            d=min(candidates,key=lambda d:np.linalg.norm(np.array(d.center_m)-tcp))
            self.begin_pick(data,d,np.r_[self.destinations[d.color],.20+.04*self.counts[d.color]],'sort')
        elif self.state=='ABOVE_PICK' and near:self.transition(data,'DESCEND_PICK',self.grasp)
        elif self.state=='DESCEND_PICK' and near:
            self.grip=255;self.transition(data,'CLOSE')
        elif self.state=='CLOSE' and elapsed>1.2:
            forces,gap=self.pads.read(model,data)
            if min(forces.values())<.05 or gap<.025:return self.fail(data,'empty_or_unconfirmed_grasp')
            self.transition(data,'LIFT',np.r_[self.source[:2],self.travel_z])
        elif self.state=='LIFT' and near:
            forces,gap=self.pads.read(model,data)
            if min(forces.values())<.05 or gap<.025:return self.fail(data,'grasp_lost_during_lift')
            self.transition(data,'TRANSFER',np.r_[self.place[:2],self.travel_z])
        elif self.state=='TRANSFER' and near:self.transition(data,'DESCEND_PLACE',self.place+[0,0,.015])
        elif self.state=='DESCEND_PLACE' and near:
            self.grip=0;self.transition(data,'RELEASE')
        elif self.state=='RELEASE' and elapsed>1.0:self.transition(data,'RETREAT',np.r_[self.place[:2],self.travel_z])
        elif self.state=='RETREAT' and near:
            if self.observation_mode=='local':
                self.local_view=True
                self.transition(data,'LOOK',self.place+[0,-.11,self.travel_z-self.place[2]])
            else:self.transition(data,'PARK',PARK)

    def update(self,model,data):
        tick=int((data.time+1e-9)/.01)
        if tick==self.last_tick:return
        self.last_tick=tick
        if self.state not in ('SUCCESS','FAILED'):self.task_tick(model,data)
        if self.state=='FAILED':self.servo.command=data.qpos[self.servo.arm.qpos].copy();data.ctrl[self.servo.arm.actuators]=self.servo.command
        else:self.servo.tick(model,data,self.grip)
        data.ctrl[self.servo.gripper]=self.grip


def evaluate(model,data,layout,destinations=None):
    destinations=OUTPUT_XY if destinations is None else np.asarray(destinations)
    per_color=len(layout)//4
    items=[];all_correct=True
    for i,item in enumerate(layout):
        p=data.body(item['name']).xpos.copy();color=item['color']
        level=int(np.rint((p[2]-.20)/.04))
        correct=bool(np.linalg.norm(p[:2]-destinations[color])<.010 and level in range(per_color) and abs(p[2]-(.20+.04*level))<.005)
        dof=model.joint(f'block_free_{i}').dofadr[0]
        quiet=bool(np.linalg.norm(data.qvel[dof:dof+3])<.01 and np.linalg.norm(data.qvel[dof+3:dof+6])<.1)
        items.append(dict(index=i,color=COLORS[color],position_m=p.tolist(),level=level,correct=correct,quiet=quiet))
        all_correct &= correct and quiet
    # Both levels occupied exactly once for each color.
    topology=all(sorted(i['level'] for i in items if i['color']==c)==list(range(per_color)) for c in COLORS)
    for item in items:
        own=model.geom(f"block_geom_{item['index']}").id
        supports={model.geom('work_table').id} if item['level']==0 else {
            model.geom(f"block_geom_{other['index']}").id for other in items
            if other['color']==item['color'] and other['level']==item['level']-1}
        supported=any(own in (int(c.geom1),int(c.geom2)) and
                      bool({int(c.geom1),int(c.geom2)} & supports) and c.dist<.001 for c in data.contact)
        item['supported']=bool(supported)
        all_correct &= supported
    return bool(all_correct and topology),items


def run(seed=0,output=Path('results/color_sorting'),verbose=True,arrangement='separated',destinations='fixed',observation='park'):
    model,layout=sorting_scene(seed,arrangement);data=mujoco.MjData(model)
    policy=SortingPolicy(model,data,len(layout),destinations,observation)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[];last=None;unexpected=0;unexpected_robot_block=0;limit_samples=0;stable_since=None;selected_geom=None
    last_observed_move=-1
    for step in range(round((policy.deadline_s+5)/model.opt.timestep)):
        policy.update(model,data);mujoco.mj_forward(model,data)
        if verbose and policy.state!=last:
            print(f'{data.time:.2f}s {policy.state} {policy.counts.tolist()}',flush=True);last=policy.state
        if policy.state=='ABOVE_PICK' and last_observed_move != len(policy.events):
            nearest=min(range(len(layout)),key=lambda i:np.linalg.norm(data.body(layout[i]['name']).xpos-policy.source))
            selected_geom=model.geom(f'block_geom_{nearest}').id
            last_observed_move=len(policy.events)
        for c in data.contact:
            names=[model.geom(int(g)).name for g in (c.geom1,c.geom2)]
            if 'work_table' in names and not any(n and n.startswith('block_geom_') for n in names):unexpected+=1
            block_geoms={model.geom(f'block_geom_{i}').id for i in range(len(layout))}
            pair={int(c.geom1),int(c.geom2)}
            touching=pair & block_geoms
            if touching and len(touching)==1:
                other=next(iter(pair-touching)) if len(pair-touching) else None
                if other is not None:
                    body_name=model.body(model.geom_bodyid[other]).name or ''
                    if model.geom_bodyid[other]!=0 and other not in block_geoms:
                        if not body_name.startswith('gripper/') or next(iter(touching))!=selected_geom:
                            unexpected_robot_block+=1
        q=data.qpos[policy.servo.arm.qpos];ranges=model.jnt_range[policy.servo.arm.joints]
        limit_samples+=int(np.any(q<ranges[:,0]-1e-6) or np.any(q>ranges[:,1]+1e-6))
        if step%10==0:
            row=dict(time_s=float(data.time),state=policy.state,moves=policy.moves,gripper_command=policy.grip)
            for axis,value in zip('xyz',policy.servo.pose(data)[0]):row[f'tcp_{axis}_m']=float(value)
            for i,item in enumerate(layout):
                for axis,value in zip('xyz',data.body(item['name']).xpos):row[f'block_{i}_{axis}_m']=float(value)
            rows.append(row)
        if policy.state=='FAILED':break
        if policy.state=='SUCCESS':
            valid,_=evaluate(model,data,layout,policy.destinations)
            if valid:
                if stable_since is None:stable_since=data.time
                if data.time-stable_since>=2:break
            else:stable_since=None
            if data.time-policy.started>4:break
        mujoco.mj_step(model,data)
    verified,items=evaluate(model,data,layout,policy.destinations)
    warnings=[int(w.number) for w in data.warning]
    success=bool(policy.state=='SUCCESS' and verified and stable_since is not None and data.time-stable_since>=2 and not any(warnings) and unexpected==0 and unexpected_robot_block==0 and limit_samples==0)
    summary=dict(success=success,policy_state=policy.state,failure=policy.failure or (None if success else 'physical_verification_failed'),seed=seed,
        terminal_tcp_m=policy.servo.pose(data)[0].tolist(),terminal_target_m=policy.servo.target.tolist(),terminal_q_rad=data.qpos[policy.servo.arm.qpos].tolist(),
        arrangement=arrangement,destination_mode=destinations,destinations_xy_m=policy.destinations.tolist(),
        inventory=len(layout),kept_in_place=policy.kept_in_place,buffer_moves=policy.buffer_moves,
        observation_mode=observation,view_fallbacks=policy.view_fallbacks,deadline_s=policy.deadline_s,
        duration_s=float(data.time),moves=policy.moves,counts=policy.counts.tolist(),items=items,
        unexpected_robot_table_contacts=unexpected,unexpected_robot_block_contacts=unexpected_robot_block,joint_limit_violation_samples=limit_samples,warnings=warnings,
        stable_final_s=0 if stable_since is None else float(data.time-stable_since),layout=layout,
        camera=policy.camera.metadata(),events=policy.events,observations=policy.observations,
        control=dict(method='100 Hz resolved-rate DLS, inherited model PD servos',travel_tcp_z_m=policy.travel_z),
        model_revision='370c43965323c0944b433b202aac5058b5f907a9',
        versions=dict(python=platform.python_version(),numpy=np.__version__,mujoco=mujoco.__version__),
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        limitations=['Classical baseline; no learned policy','Axis-aligned blocks, known dimensions and calibration; structured mixed stacks, not dense clutter',
            'Simplified RGB-D ray image sensor; flat albedo, ideal depth; robot collision surfaces approximate occlusion',
            'Fixed high transit waypoints; not a global collision planner','Ideal encoders and contact-based pad sensors',
            'No manipulation retries yet; failed verification terminates','One fixed task family; not hardware validation'])
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (output/'trace.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_frames(policy,output)
    print(json.dumps({k:summary[k] for k in ('success','failure','duration_s','moves','counts','unexpected_robot_table_contacts')}),flush=True)
    return summary


def save_frames(policy,output):
    from PIL import Image,ImageDraw
    for name,frame in (('initial',policy.initial_frame),('final',policy.final_frame)):
        if frame is None:continue
        rgb,depth,detections=frame
        scale=960/policy.camera.width
        image=Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).resize((960,round(policy.camera.height*scale)))
        draw=ImageDraw.Draw(image)
        for d in detections:
            p=np.array(d.center_m)+[0,0,.02];z=policy.camera.origin[2]-p[2]
            u=(p[0]-policy.camera.origin[0])*policy.camera.focal/z+(policy.camera.width-1)/2
            v=-(p[1]-policy.camera.origin[1])*policy.camera.focal/z+(policy.camera.height-1)/2
            draw.text((u*scale,v*scale),COLORS[d.color],fill='white',stroke_width=1,stroke_fill='black')
        image.save(output/f'{name}_camera.png')
        np.savez_compressed(output/f'{name}_rgbd.npz',rgb=rgb,depth_m=depth)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrangement',choices=['separated','mixed','cluttered'],default='separated')
    parser.add_argument('--observation',choices=['park','local'],default='park')
    parser.add_argument('--destinations',choices=['fixed','existing'],default='fixed')
    parser.add_argument('--viewer',action='store_true');parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--output',type=Path,default=Path('results/color_sorting'))
    args=parser.parse_args()
    if args.viewer:
        from mujoco import viewer
        model,layout=sorting_scene(args.seed,args.arrangement);data=mujoco.MjData(model);policy=SortingPolicy(model,data,len(layout),args.destinations,args.observation)
        model.stat.center[:]=[0,.42,.27];model.stat.extent=1.2;model.vis.global_.azimuth=135;model.vis.global_.elevation=-35
        last=[None]
        def callback(m,d):
            policy.update(m,d)
            if policy.state!=last[0]:print(f'{d.time:.2f}s {policy.state} {policy.counts.tolist()}',flush=True);last[0]=policy.state
        print(f'{len(layout)} blocks -> four color stacks; {args.destinations} destinations. Classical baseline. Space pauses.',flush=True)
        mujoco.set_mjcb_control(callback)
        try:viewer.launch(model,data)
        finally:mujoco.set_mjcb_control(None)
    else:run(args.seed,args.output,arrangement=args.arrangement,destinations=args.destinations,observation=args.observation)


if __name__=='__main__':main()
