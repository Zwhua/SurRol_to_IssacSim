"""Source Org3B task semantics on the validated LP1 PhysX assets and position controller."""
from pathlib import Path
import sys

from layouts import LOW, HIGH, SCALE, START, BASE
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lp1"))
from needle_pick import NeedlePick, INITIAL_ORIENTATION, EEF, HORIZON, gym, np, Rotation, wrap
from probe_contacts import ROBOT, NEEDLE, FINGERS
from source_control import TIP, RCM

JOINT="/World/LP4OrgGrasp"


class OrgGrasp:
    def __init__(self, stage, report):
        self.stage=stage
        self.report=report
        self.activated=self.exists=False

    def before(self, closed, touches, frame):
        if not closed:
            self.release("open",frame)
        elif not self.activated and all(touches):
            self.activated=True
            self.report(dict(event="activate",frame=frame,touches=touches))

    def after(self, touches, frame, eef, needle):
        if not self.activated:
            return
        if self.exists:
            if not all(touches):
                self.release("lost_bilateral",frame)
            return
        if not all(touches):
            return
        from pxr import Gf, UsdPhysics
        inv=Rotation.from_quat(eef[3:]).inv()
        pos=inv.apply(needle[:3]-eef[:3])
        rot=(inv*Rotation.from_quat(needle[3:])).as_quat()
        joint=UsdPhysics.FixedJoint.Define(self.stage, JOINT)
        joint.CreateBody0Rel().SetTargets([f"{ROBOT}/{EEF}"])
        joint.CreateBody1Rel().SetTargets([NEEDLE])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*pos))
        joint.CreateLocalRot0Attr(Gf.Quatf(float(rot[3]),Gf.Vec3f(*rot[:3])))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateCollisionEnabledAttr(True)
        joint.CreateExcludeFromArticulationAttr(True)
        self.exists=True
        self.report(dict(event="joint_authored",frame=frame,touches=touches,needle=NEEDLE,
                         local_pos_m=pos.tolist(),local_quaternion=rot.tolist(),break_force="USD default infinity"))

    def release(self, reason, frame):
        if self.exists:
            if not self.stage.RemovePrim(JOINT):
                raise RuntimeError("Org3B joint was not removed")
            self.report(dict(event="joint_removed",frame=frame,reason=reason))
        self.activated=self.exists=False


class OrgNeedlePick(NeedlePick):
    def __init__(self, report):
        super().__init__(report)
        self.grasp=OrgGrasp(self.stage,report)

    def clear(self):
        super().clear()
        assert not self.stage.GetPrimAtPath(JOINT)

    def reset(self, *, seed=None, options=None):
        from pxr import PhysicsSchemaTools
        import omni.physics.tensors as tensors
        gym.Env.reset(self,seed=seed)
        layout=options["layout"]
        self.clear()
        self.frame=0
        self.pairs={}
        self.sim.attach_stage(self.sid.ToLongInt())

        def contacts(headers,data):
            for h in headers:
                start=h.contact_data_offset
                impulses=[list(q.impulse) for q in data[start:start+h.num_contact_data]]
                if not any(sum(x*x for x in vec)>0 for vec in impulses):
                    continue
                pair=tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0,h.actor1)))
                if NEEDLE in pair or any(f in pair for f in FINGERS):
                    self.pairs.setdefault(pair,[]).extend(impulses)

        self.subscription=self.sim.subscribe_contact_report_events(contacts)
        self.advance(1)
        self.view=tensors.create_simulation_view("numpy",self.sid.ToLongInt())
        self.robot=self.view.create_articulation_view(ROBOT+"/root_joint")
        self.needle=self.view.create_rigid_body_view(NEEDLE)
        meta=self.robot.shared_metatype
        self.links=list(meta.link_names)
        self.eef=self.links.index(EEF)
        names=list(meta.dof_names)
        self.arm=[names.index(f"psm_{x}_joint") for x in ("yaw","pitch_end","main_insertion","tool_roll","tool_pitch","tool_yaw")]
        self.jaws=[names.index(f"psm_tool_gripper{i}_joint") for i in (1,2)]
        self.follow=[names.index(f"psm_pitch_{x}_joint") for x in ("back","bottom","top","front")]
        self.limits=self.robot.get_dof_limits()[0]
        self.q_target=np.zeros((1,len(names)),dtype=np.float32)
        self.q_target[0,self.arm[2]]=.1
        self.robot.set_dof_positions(self.q_target,self.ix)
        self.robot.set_dof_velocities(np.zeros_like(self.q_target),self.ix)
        self.robot.set_dof_position_targets(self.q_target,self.ix)
        for _ in range(32):
            self.servo(START,INITIAL_ORIENTATION,0.)
            self.advance(24)
        initial=np.asarray(layout["source_pose_unsettled_m"],dtype=np.float32).reshape(1,7)
        self.needle.set_transforms(initial,self.ix)
        self.needle.set_velocities(np.zeros((1,6),dtype=np.float32),self.ix)
        self.advance(60)
        self.goal=np.asarray(layout["goal_m"])
        pose,marker,angles=self.needle_state()
        self.marker_initial=marker.copy()
        yaw_now=Rotation.from_quat(self.eef_pose()[3:]).as_euler("xyz")[2]
        yaw=angles[2]
        opposite=wrap(yaw+np.pi)
        self.reference_yaw=yaw if abs(wrap(yaw-yaw_now))<abs(wrap(opposite-yaw_now)) else opposite
        self.waypoints=[np.r_[marker+[0,0,height],self.reference_yaw,jaw]
                        for height,jaw in ((.0145,.5),(.0095,.5),(.0095,-.5))]
        self.waypoints.append(np.r_[self.goal+[0,0,.0102],self.reference_yaw,-.5])
        self.episode_step=0
        self.ever_grasp=self.ever_lift=False
        transforms=self.robot.get_link_transforms()[0]
        obs=self.observe()
        return obs,dict(layout=layout["layout_id"],frame=self.frame,pre_settle_pose_m=initial[0].tolist(),
                        settled_pose_m=pose.tolist(),
                        settled_marker_m=marker.tolist(),needle_velocity=self.needle.get_velocities()[0].tolist(),
                        q_names=names,q=self.robot.get_dof_positions()[0].tolist(),
                        eef=transforms[self.eef].tolist(),tip=transforms[self.links.index(TIP)].tolist(),
                        rcm=transforms[self.links.index(RCM)].tolist(),
                        eef_error_m=float(np.linalg.norm(self.eef_pose()[:3]-START)),
                        tray_contact=any(NEEDLE in pair and any(p.startswith("/World/Tray") for p in pair) for pair in self.pairs),
                        constraint=self.grasp.exists)

    def observe(self):
        obs=super().observe()
        obs["desired_goal"]=self.goal*SCALE
        return obs

    def oracle(self, obs):
        for i,wp in enumerate(self.waypoints):
            if wp is None:
                continue
            pos=(wp[:3]*SCALE-obs["observation"][:3])/.01/SCALE
            yaw=np.clip(wp[3]-obs["observation"][5],-.4,.4)
            pos=pos/max(1,np.abs(pos).max())
            if np.linalg.norm(pos)*.01 < 1e-4 and abs(yaw)<1e-2:
                self.waypoints[i]=None
            return np.r_[pos*.4,yaw,wp[4]]
        return np.array([0.,0.,0.,0.,-.5])

    def step(self, action):
        if self.episode_step>=HORIZON:
            raise RuntimeError("reset required")
        action=np.asarray(action,dtype=float)
        if action.shape!=(5,) or not np.isfinite(action).all():
            raise ValueError("Expected finite five-dimensional action")
        a=action.clip(-1,1)
        p=self.eef_pose()
        yaw=Rotation.from_quat(p[3:]).as_euler("xyz")[2]
        xyz=np.clip(p[:3]+a[:3]*.01,LOW-[.004,.004,0],HIGH+[.004,.004,.016])
        orient=Rotation.from_euler("xyz",[-np.pi/2,0,wrap(yaw+a[3]*np.deg2rad(20))])
        closed=bool(a[4]<0)
        before=self.grasp.exists
        self.grasp.before(closed,self.touches(),self.frame)
        for _ in range(4):
            self.servo(xyz,orient,0 if closed else np.deg2rad(20))
            self.advance(12)
        pose,marker,angles=self.needle_state()
        contacts=self.touches()
        self.grasp.after(contacts,self.frame,self.eef_pose(),pose)
        lift=float(marker[2]-self.marker_initial[2])
        self.ever_grasp |= self.grasp.exists
        self.ever_lift |= lift>.005
        self.episode_step+=1
        obs=self.observe()
        reward=float(self.compute_reward(obs["achieved_goal"],obs["desired_goal"]))
        trunc=self.episode_step==HORIZON
        eef=self.eef_pose()
        err=float(np.linalg.norm(eef[:3]-marker-[0,0,.0095]))
        yaw_err=abs((obs["observation"][5]-angles[2]+np.pi/2)%np.pi-np.pi/2)
        info=dict(frame=self.frame,is_success=reward==0,jaw_closed=closed,
            left_contact=contacts[0],right_contact=contacts[1],same_object_contact=all(contacts),
            grasp_activated=self.grasp.activated,grasp_constraint_exists=self.grasp.exists,
            ever_grasp=self.ever_grasp,ever_lift=self.ever_lift,lift_m=lift,
            constraint_released=before and not self.grasp.exists,needle_pose=pose.tolist(),
            marker_m=marker.tolist(),eef_m=eef[:3].tolist(),tip_m=self.robot.get_link_transforms()[0,self.links.index(TIP),:3].tolist(),
            grasp_error_m=err,yaw_error_deg=float(np.rad2deg(yaw_err)),approach=err<=.008,
            aligned=bool(err<=.004 and yaw_err<=np.deg2rad(15)),contact_pairs=[
                dict(actors=pair,impulses=v) for pair,v in self.pairs.items()],
            stable_step=bool(reward==0 and self.grasp.exists and closed and any(contacts)),
            command_xyz_m=xyz.tolist())
        if trunc:
            info["terminal_observation"]=obs
        return obs,reward,False,trunc,info
