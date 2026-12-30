"""Single-environment NeedleReach using Isaac Sim 5.1's native CPU PhysX interface."""
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from physics_only import DT, PROJECT, create_stage
from source_control import EEF, TIP, add_source_robot

ASSETS = PROJECT.parent.parent / "毕业设计/SurRoL_code/Benchmark/state_based/surrol/assets"
LOW = np.array([0.50, -0.05, 0.6852])
HIGH = np.array([0.60, 0.05, 0.7552])
SCALE = 5.0


def add_task_geometry(stage):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    tray = ET.parse(ASSETS / "tray/tray_pad.urdf").getroot()
    offsets = {node.find("child").get("link"): np.fromstring(node.find("origin").get("xyz"), sep=" ")
               for node in tray.findall("joint")}
    for link in tray.findall("link"):
        collision = link.find("collision")
        origin = collision.find("origin")
        name = link.get("name")
        location = np.array([0.55, 0, 0.6751]) + offsets.get(name, 0) + np.fromstring(origin.get("xyz"), sep=" ")
        shape = UsdGeom.Cube.Define(stage, "/World/Tray/" + name)
        shape.CreateSizeAttr(1)
        shape.AddTranslateOp().Set(Gf.Vec3d(*location))
        shape.AddRotateXYZOp().Set(Gf.Vec3f(*np.rad2deg(np.fromstring(origin.get("rpy"), sep=" "))))
        size = np.fromstring(collision.find("geometry/box").get("size"), sep=" ")
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    needle = UsdGeom.Xform.Define(stage, "/World/Needle")
    needle.AddTranslateOp().Set(Gf.Vec3d(0.55, 0, 0.69))
    UsdPhysics.RigidBodyAPI.Apply(needle.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(needle.GetPrim())
    mass.CreateMassAttr(0.31)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(-0.0127, 0, 0))
    vertices = []
    groups = {}
    for line in (ASSETS / "needle/meshes/needle_40mm_vhacd.obj").read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "o":
            faces = groups.setdefault(words[1], [])
        elif words[0] == "v":
            vertices.append(tuple(map(float, words[1:4])))
        elif words[0] == "f":
            faces.append([int(w.split("/")[0])-1 for w in words[1:]])
    for name, faces in groups.items():
        used = sorted({i for face in faces for i in face})
        ids = {idx: i for i, idx in enumerate(used)}
        mesh = UsdGeom.Mesh.Define(stage, "/World/Needle/" + name)
        mesh.CreatePointsAttr([Gf.Vec3f(*vertices[i]) for i in used])
        mesh.CreateFaceVertexCountsAttr(list(map(len, faces)))
        mesh.CreateFaceVertexIndicesAttr([ids[i] for face in faces for i in face])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim()).CreateContactOffsetAttr(0.0005)
    marker = UsdGeom.Xform.Define(stage, "/World/Needle/waypoint_1")
    marker.AddTranslateOp().Set(Gf.Vec3d(-0.02, 0, 0))
    return UsdGeom.Xform.Define(stage, "/World/Goal").AddTranslateOp()


class NeedleReach(gym.Env):
    def __init__(self):
        from omni.physx import get_physx_simulation_interface
        import omni.physics.tensors as tensors
        from pxr import UsdUtils

        self.action_space = gym.spaces.Box(-1, 1, shape=(5,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({key: gym.spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float64)
            for key, n in (("observation", 7), ("achieved_goal", 3), ("desired_goal", 3))})
        self.stage = create_stage()
        add_source_robot(self.stage)
        self.marker = add_task_geometry(self.stage)
        self.cache = UsdUtils.StageCache.Get()
        self.sid = self.cache.Insert(self.stage)
        self.sim = get_physx_simulation_interface()
        self.sim.attach_stage(self.sid.ToLongInt())
        self.physical_steps = 0
        self.advance(1)
        self.view = tensors.create_simulation_view("numpy", self.sid.ToLongInt())
        self.robot = self.view.create_articulation_view("/World/Mount/PSM/root_joint")
        self.needle = self.view.create_rigid_body_view("/World/Needle")
        self.names = list(self.robot.shared_metatype.dof_names)
        links = list(self.robot.shared_metatype.link_names)
        self.eef = links.index(EEF)
        self.tip = links.index(TIP)
        self.arm = [self.names.index("psm_" + n + "_joint") for n in
                    ("yaw","pitch_end","main_insertion","tool_roll","tool_pitch","tool_yaw")]
        self.jaws = [self.names.index("psm_tool_gripper"+str(i)+"_joint") for i in (1,2)]
        self.follow = [self.names.index("psm_pitch_"+n+"_joint") for n in ("back","bottom","top","front")]
        self.ix = np.array([0], dtype=np.uint32)
        self.limits = self.robot.get_dof_limits()[0]
        self.initial_rotation = Rotation.from_quat([0.5, 0.5, -0.5, -0.5])
        self.episode_step = 50

    def advance(self, count):
        for _ in range(count):
            self.sim.simulate(DT, self.physical_steps * DT)
            self.sim.fetch_results()
            self.physical_steps += 1

    def command(self, xyz, rotation):
        links = self.robot.get_link_transforms()[0]
        pose = links[self.eef]
        q = self.robot.get_dof_positions().copy()
        error = np.r_[xyz - pose[:3], (rotation * Rotation.from_quat(pose[3:]).inv()).as_rotvec()]
        jac = self.robot.get_jacobians()[0, self.eef-1][:, self.arm]
        increment = np.linalg.lstsq(jac, error, rcond=1e-5)[0]
        q[0,self.arm] += np.clip(increment, -0.2, 0.2)
        q[0,self.follow] = q[0,self.arm[1]] * np.array([1,-1,-1,1])
        q[0,self.jaws] = 0
        self.robot.set_dof_position_targets(np.clip(q, *self.limits.T), self.ix)

    def reset(self, *, seed=None, options=None):
        from pxr import Gf
        super().reset(seed=seed)
        initial = np.zeros((1,len(self.names)), dtype=np.float32)
        initial[0,self.arm[2]] = 0.10
        self.robot.set_dof_positions(initial, self.ix)
        self.robot.set_dof_velocities(np.zeros_like(initial), self.ix)
        self.robot.set_dof_position_targets(initial, self.ix)
        target = np.array([LOW[0],HIGH[1],HIGH[2]])
        for _ in range(24):
            self.command(target, self.initial_rotation)
            self.advance(24)
        reset_error = np.linalg.norm(self.robot.get_link_transforms()[0,self.eef,:3]-target)
        if reset_error > 0.001:
            raise RuntimeError(f"reset EEF error {reset_error} m")
        yaw = (self.np_random.random()-0.5)*np.pi
        xy = [0.55,0] + (self.np_random.random(2)-0.5)*0.02
        pose = np.r_[xy, LOW[2]+0.002, Rotation.from_euler("z",yaw).as_quat()]
        pose=np.asarray(options["layout"]["source_pose_unsettled_m"])
        self.needle.set_transforms(pose[None,:].astype(np.float32), self.ix)
        self.needle.set_velocities(np.zeros((1,6),dtype=np.float32), self.ix)
        self.advance(60)
        pose = self.needle.get_transforms()[0]
        self.goal = pose[:3] + Rotation.from_quat(pose[3:]).apply([-0.02,0,0]) + [0,0,0.005]
        self.goal=np.asarray(options["layout"]["goal_m"])
        self.marker.Set(Gf.Vec3d(*self.goal))
        self.episode_step = 0
        return self.observe(), {"reset_error_m":float(reset_error)}

    def observe(self):
        poses = self.robot.get_link_transforms()[0]
        q = self.robot.get_dof_positions()[0]
        eef = poses[self.eef]
        obs = dict(observation=np.r_[eef[:3]*SCALE, Rotation.from_quat(eef[3:]).as_euler("xyz"),
                                     q[self.jaws[1]]-q[self.jaws[0]]].astype(float),
                   achieved_goal=poses[self.tip,:3].astype(float)*SCALE, desired_goal=self.goal*SCALE)
        if not all(np.isfinite(v).all() for v in obs.values()):
            raise ValueError("Nonfinite task state")
        return obs

    @staticmethod
    def compute_reward(achieved_goal, desired_goal, info=None):
        return (np.linalg.norm(achieved_goal-desired_goal, axis=-1) < SCALE*0.005).astype(np.float32)-1

    def step(self, action):
        if self.episode_step >= 50:
            raise RuntimeError("reset required")
        a = np.asarray(action)
        if a.shape != (5,) or not np.isfinite(a).all():
            raise ValueError("Expected finite 5-D action")
        a = np.clip(a,-1,1)
        pose = self.robot.get_link_transforms()[0,self.eef]
        xyz = np.clip(pose[:3]+a[:3]*0.01, LOW-[0.004,0.004,0], HIGH+[0.004,0.004,0.016])
        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
        self.command(xyz, Rotation.from_euler("xyz",[-np.pi/2,0,yaw]))
        self.advance(48)
        self.episode_step += 1
        obs = self.observe()
        reward = self.compute_reward(obs["achieved_goal"], obs["desired_goal"])
        truncated = self.episode_step == 50
        info = {"is_success": bool(reward==0)}
        if truncated:
            info["terminal_observation"] = {k:v.copy() for k,v in obs.items()}
        return obs, float(reward), False, truncated, info

    def close(self):
        del self.robot, self.needle, self.view
        self.sim.detach_stage()
        self.cache.Erase(self.sid)

