"""Fixed-layout NeedlePickRL-v0 on native Isaac CPU PhysX."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local"))
import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from physics_only import DT, open_app
from needle_reach import LOW, HIGH, SCALE
from source_control import EEF
from grasp import Grasp
from probe_contacts import build_scene, NEEDLE, ROBOT, FINGERS

GOAL = np.array([0.55, 0, 0.7152])
START = np.array([0.50, 0.05, 0.7202])
NEEDLE_START = [0.55, 0, 0.6872]
INITIAL_ORIENTATION = Rotation.from_quat([0.5, 0.5, -0.5, -0.5])
HORIZON = 50


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class NeedlePick(gym.Env):
    def __init__(self, report):
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdUtils

        self.stage, _ = build_scene()
        self.cache = UsdUtils.StageCache.Get()
        self.sid = self.cache.Insert(self.stage)
        self.sim = get_physx_simulation_interface()
        self.action_space = gym.spaces.Box(-1, 1, (5,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({k: gym.spaces.Box(-np.inf, np.inf, (n,), dtype=np.float64)
            for k, n in (("observation", 19), ("desired_goal", 3), ("achieved_goal", 3))})
        self.grasp = Grasp(self.stage, NEEDLE, f"{ROBOT}/{EEF}", report)
        self.report = report
        self.ix = np.array([0], dtype=np.uint32)
        self.view = None
        self.total_physical_steps = 0

    def reset(self, *, seed=None, options=None):
        from pxr import PhysicsSchemaTools
        import omni.physics.tensors as tensors

        super().reset(seed=seed)
        self.clear()
        self.frame = 0
        self.pairs = {}
        self.sim.attach_stage(self.sid.ToLongInt())
        def contacts(headers, data):
            for h in headers:
                start = h.contact_data_offset
                impulses = [list(p.impulse) for p in data[start:start+h.num_contact_data]]
                if not any(sum(v*v for v in vec) > 0 for vec in impulses):
                    continue
                actors = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0,h.actor1)))
                if NEEDLE in actors or any(f in actors for f in FINGERS):
                    self.pairs.setdefault(actors, []).extend(impulses)
        self.subscription = self.sim.subscribe_contact_report_events(contacts)
        self.advance(1)
        self.view = tensors.create_simulation_view("numpy", self.sid.ToLongInt())
        self.robot = self.view.create_articulation_view(ROBOT+"/root_joint")
        self.needle = self.view.create_rigid_body_view(NEEDLE)
        meta = self.robot.shared_metatype
        self.eef = list(meta.link_names).index(EEF)
        names = list(meta.dof_names)
        self.arm = [names.index(f"psm_{x}_joint") for x in
                    ("yaw","pitch_end","main_insertion","tool_roll","tool_pitch","tool_yaw")]
        self.jaws = [names.index(f"psm_tool_gripper{i}_joint") for i in (1,2)]
        self.follow = [names.index(f"psm_pitch_{x}_joint") for x in ("back","bottom","top","front")]
        self.limits = self.robot.get_dof_limits()[0]
        self.q_target = np.zeros((1,len(names)),dtype=np.float32)
        self.q_target[0,self.arm[2]] = 0.10
        self.robot.set_dof_positions(self.q_target,self.ix)
        self.robot.set_dof_velocities(np.zeros_like(self.q_target),self.ix)
        self.robot.set_dof_position_targets(self.q_target,self.ix)
        for _ in range(32):
            self.servo(START, INITIAL_ORIENTATION, 0)
            self.advance(24)
        error = np.linalg.norm(self.eef_pose()[:3]-START)
        if error > 0.001:
            raise RuntimeError(f"PSM reset position error {error} m")
        initial = np.r_[NEEDLE_START, Rotation.from_euler("z",18,degrees=True).as_quat()]
        self.needle.set_transforms(initial[None].astype(np.float32),self.ix)
        self.needle.set_velocities(np.zeros((1,6),dtype=np.float32),self.ix)
        self.advance(60)
        _, xyz, angle = self.needle_state()
        self.marker_initial = xyz.copy()
        self.reference_grasp = xyz + [0,0,0.0095]
        current_yaw = Rotation.from_quat(self.eef_pose()[3:]).as_euler("xyz")[2]
        yaw = min((angle[2], wrap(angle[2]+np.pi)), key=lambda x: abs(wrap(x-current_yaw)))
        self.reference_yaw = yaw
        self.waypoints = [
            np.r_[xyz+[0,0,0.0145],yaw,0.5],
            np.r_[self.reference_grasp,yaw,0.5],
            np.r_[self.reference_grasp,yaw,-0.5],
            np.r_[GOAL+[0,0,0.0102],yaw,-0.5],
        ]
        self.episode_step = 0
        return self.observe(), dict(frame=self.frame, marker_initial=xyz.tolist(), initial_eef_error_m=float(error))

    def advance(self, count):
        for _ in range(count):
            self.pairs.clear()
            self.sim.simulate(DT, self.frame*DT)
            self.sim.fetch_results()
            self.frame += 1
            self.total_physical_steps += 1

    def eef_pose(self):
        return self.robot.get_link_transforms()[0,self.eef].copy()

    def needle_state(self):
        pose = self.needle.get_transforms()[0].copy()
        rot = Rotation.from_quat(pose[3:])
        return pose, pose[:3]+rot.apply([-0.02,0,0]), rot.as_euler("xyz")

    def touches(self):
        return [tuple(sorted((NEEDLE, p))) in self.pairs for p in FINGERS]

    def servo(self, xyz, rotation, jaw):
        pose = self.eef_pose()
        error = np.r_[xyz-pose[:3], (rotation*Rotation.from_quat(pose[3:]).inv()).as_rotvec()]
        jac = self.robot.get_jacobians()[0,self.eef-1][:,self.arm]
        change = np.linalg.lstsq(jac,error,rcond=1e-5)[0]
        actual = self.robot.get_dof_positions()[0,self.arm]
        delta = self.q_target[0,self.arm] - actual
        # Integrate the measured pose error and limit any existing target lag.
        self.q_target[0,self.arm] = actual + np.clip(delta, -0.02, 0.02) + np.clip(change,-0.12,0.12)
        self.q_target[0,self.follow] = self.q_target[0,self.arm[1]]*np.array([1,-1,-1,1])
        self.q_target[0,self.jaws] = [-jaw,jaw]
        np.clip(self.q_target,*self.limits.T,out=self.q_target)
        self.robot.set_dof_position_targets(self.q_target,self.ix)

    def observe(self):
        p = self.eef_pose()
        q = self.robot.get_dof_positions()[0]
        pose, marker, angles = self.needle_state()
        # PyBullet getBasePositionAndOrientation reports the inertial frame (COM).
        root = pose[:3]+Rotation.from_quat(pose[3:]).apply([-0.0127,0,0])
        obs = np.r_[p[:3]*SCALE,Rotation.from_quat(p[3:]).as_euler("xyz"),q[self.jaws[1]]-q[self.jaws[0]],
                    root*SCALE,(root-p[:3])*SCALE,marker*SCALE,angles]
        result = dict(observation=obs, achieved_goal=marker*SCALE, desired_goal=GOAL*SCALE)
        if not all(np.isfinite(x).all() for x in result.values()):
            raise ValueError("Nonfinite observation")
        return result

    @staticmethod
    def compute_reward(a,g,info=None):
        return (np.linalg.norm(a-g,axis=-1) < 0.005*SCALE).astype(np.float32)-1

    def oracle(self, obs):
        for i, wp in enumerate(self.waypoints):
            if wp is None:
                continue
            d = (wp[:3]-obs["observation"][:3]/SCALE)/0.01
            dyaw = np.clip(wp[3]-obs["observation"][5],-0.4,0.4)
            d = d/max(1,np.abs(d).max())
            if np.linalg.norm(d)*0.01 < 1e-4 and abs(dyaw)<1e-2:
                self.waypoints[i] = None
            return np.r_[d*0.4,dyaw,wp[4]]
        return np.array([0,0,0,0,-0.5])

    def step(self, action):
        if self.episode_step >= HORIZON:
            raise RuntimeError("reset required")
        a = np.asarray(action)
        if a.shape != (5,) or not np.isfinite(a).all():
            raise ValueError("Expected finite 5D action")
        a = np.clip(a,-1,1)
        p = self.eef_pose()
        yaw = Rotation.from_quat(p[3:]).as_euler("xyz")[2]
        xyz = np.clip(p[:3]+a[:3]*0.01,LOW-[0.004,0.004,0],HIGH+[0.004,0.004,0.016])
        orn = Rotation.from_euler("xyz",[-np.pi/2,0,wrap(yaw+a[3]*np.pi/6)])
        closed = bool(a[4]<0)
        self.grasp.start_step(closed,all(self.touches()),self.frame)
        for _ in range(4):
            self.servo(xyz,orn,0 if closed else np.deg2rad(20))
            self.advance(12)
        pose, marker, angles = self.needle_state()
        lift = float(marker[2]-self.marker_initial[2])
        touch = self.touches()
        self.grasp.finish_step(self.frame,lift,self.eef_pose(),pose,touch)
        self.episode_step += 1
        obs = self.observe()
        reward = float(self.compute_reward(obs["achieved_goal"],obs["desired_goal"]))
        truncated = self.episode_step == HORIZON
        yaw_actual = obs["observation"][5]
        err = np.linalg.norm(self.eef_pose()[:3]-self.reference_grasp)
        yaw_error = min(abs(wrap(yaw_actual - self.reference_yaw + k)) for k in (0,np.pi))
        info = dict(frame=self.frame, is_success=reward==0, closed=closed, contacts=touch,
                    grasp_activated=self.grasp.activated, grasp_constraint_exists=self.grasp.exists,
                    lift_m=lift, needle_lifted=lift>0.005, approach=bool(err<=0.008),
                    aligned=bool(err<=0.004 and yaw_error<=np.deg2rad(15)), grasp_error_m=float(err),
                    yaw_error_rad=float(yaw_error), needle_pose=pose.tolist(),
                    contact_pairs=[dict(actors=list(pair),impulses=values) for pair, values in self.pairs.items()])
        info["stable"] = info["is_success"] and self.grasp.exists and closed and any(touch)
        if truncated:
            info["terminal_observation"] = {k:v.copy() for k,v in obs.items()}
        return obs,reward,False,truncated,info

    def clear(self):
        if self.view is not None:
            self.grasp.release("reset",self.frame)
            del self.robot, self.needle, self.subscription
            self.view = None
            self.sim.detach_stage()
        assert not self.stage.GetPrimAtPath("/World/LP1NeedleGrasp")

    def close(self):
        self.clear()
        self.cache.Erase(self.sid)

