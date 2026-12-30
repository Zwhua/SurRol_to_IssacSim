"""Read-only grasp state, contact telemetry and external task metrics."""
from hashlib import sha256
import json

from common import bullet, gym, np, reset
from surrol.utils.pybullet_utils import get_link_pose

ENV='NeedlePickRL-v0'


class Episodes:
    """Recreate an episode if the source reset would retain a latched _activated."""
    def __init__(self, rendered=False):
        self.rendered=rendered
        self.env=None
        self.recreated=0

    def start(self, seed):
        if self.env is None or self.env.unwrapped._activated >= 0:
            if self.env is not None:
                self.env.close()
                self.recreated+=1
            self.env=gym.make(ENV,render_mode='rgb_array' if self.rendered else None)
        obs=reset(self.env,seed)
        assert self.env.unwrapped._activated==-1 and self.env.unwrapped._contact_constraint is None
        return self.env,obs

    def close(self):
        if self.env is not None:self.env.close()


def layout(env,obs):
    u=env.unwrapped
    pos,quat=bullet.getBasePositionAndOrientation(u.obj_id)
    state={k:np.asarray(v).tolist() for k,v in obs.items()}
    state.update(needle_position=list(pos),needle_quaternion=list(quat))
    state['signature']=sha256(json.dumps({k:np.round(v,8).tolist() for k,v in state.items()},
                                         sort_keys=True).encode()).hexdigest()
    return state


def sample(env,obs,action,step,reward,hit,previous):
    u=env.unwrapped
    world=obs['observation']
    waypoint=obs['achieved_goal']
    scale=1000/u.SCALING
    grasp=waypoint+np.array([0,0,.0095*u.SCALING])
    goal_mm=float(np.linalg.norm(waypoint-obs['desired_goal'])*scale)
    grasp_mm=float(np.linalg.norm(world[:3]-grasp)*scale)
    yaw=float(abs((world[5]-world[18]+np.pi/2)%np.pi-np.pi/2)*180/np.pi)
    psm=u.psm1
    contacts=bullet.getContactPoints(bodyA=psm.body,bodyB=u.obj_id)
    sides=[[p for p in contacts if p[3]==finger] for finger in (6,7)]
    cid=u._contact_constraint
    if cid is not None:
        data=bullet.getConstraintInfo(cid)
        assert data[:5]==(psm.body,psm.EEF_LINK_INDEX,u.obj_id,-1,bullet.JOINT_FIXED)
    base,quat=bullet.getBasePositionAndOrientation(u.obj_id)
    tip=get_link_pose(psm.body,psm.TIP_LINK_INDEX)[0]
    lift=float((waypoint[2]-u._waypoint_z_init)*scale)
    close=bool(action is not None and action[4]<0)
    bilateral=bool(sides[0] and sides[1])
    return dict(step=step,action=None if action is None else action.tolist(),reward=reward,
                success=bool(hit),goal_mm=goal_mm,grasp_mm=grasp_mm,yaw_error_deg=yaw,
                eef_world=world[:3].tolist(),tip_world=list(tip),needle_world=list(base),
                needle_quaternion=list(quat),waypoint_world=waypoint.tolist(),
                lift_mm=lift,jaw_rad=float(world[6]),close=close,activated=int(u._activated),
                finger_counts=[len(p) for p in sides],
                finger_force=[float(sum(p[9] for p in side)) for side in sides],
                bilateral=bilateral,constraint=cid,
                created=cid is not None and cid!=previous,removed=previous is not None and cid!=previous,
                approach=grasp_mm<=8,aligned=grasp_mm<=4 and yaw<=15,
                close_contact=close and bilateral,grasped=cid is not None,
                lifted=lift>5,
                stable_step=bool(hit and cid is not None and close and (sides[0] or sides[1])))


STAGES=('approach','aligned','close_contact','grasped','lifted','success','grasp_then_goal','stable')


def episode_summary(rows):
    p={key:any(r[key] for r in rows) for key in STAGES[:6]}
    grab,first={},{}
    for key in STAGES[:6]:
        first[key]=next((r['step'] for r in rows if r[key]),None)
    p['grasp_then_goal']=any(r['success'] and r['grasped'] for r in rows)
    p['stable']=all(r['stable_step'] for r in rows[-5:])
    first['grasp_then_goal']=next((r['step'] for r in rows if r['success'] and r['grasped']),None)
    return dict(stages=p,first=first,final_native=rows[-1]['success'],
                native_without_grasp=sum(r['success'] and not r['grasped'] for r in rows),
                stable_grasp_only=all(r['grasped'] and r['close'] and any(r['finger_counts']) for r in rows[-5:]),
                final_mm=rows[-1]['goal_mm'],nearest_mm=min(r['goal_mm'] for r in rows),
                closest_grasp_mm=min(r['grasp_mm'] for r in rows),
                max_lift_mm=max(r['lift_mm'] for r in rows),
                closed_steps=sum(r['close'] for r in rows),
                constraints_created=sum(r['created'] for r in rows),
                constraints_removed=sum(r['removed'] for r in rows),
                episode_return=sum(r['reward'] for r in rows))
