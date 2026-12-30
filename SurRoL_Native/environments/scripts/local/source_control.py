"""Check the imported source robot against FK computed from its read-only URDF."""
import csv
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from physics_only import DT, PROJECT, create_stage, open_app

BASE = [0.05, 0.24, 0.8524]
EEF = "psm_tool_yaw_link"
TIP = "psm_tool_tip_link"
RCM = "psm_remote_center_link"
URDF = PROJECT.parent / "assets/psm/psm.urdf"


def add_source_robot(stage):
    import numpy as np
    from pxr import Gf, UsdGeom, UsdPhysics

    mount = UsdGeom.Xform.Define(stage, "/World/Mount")
    mount.AddTranslateOp().Set(Gf.Vec3d(*BASE))
    mount.AddRotateZOp().Set(-110)
    prim = stage.DefinePrim("/World/Mount/PSM")
    prim.GetReferences().AddReference(os.environ["SURROL_SOURCE_USD"].replace(chr(92), "/"), "/psm/root_joint")
    source_limits = {j.get("name"): j.find("limit") for j in ET.parse(URDF).getroot().findall("joint")}

    for p in stage.Traverse():
        if not (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)):
            continue
        # The imported USD contains dangling mimic references. The controller
        # drives both jaws and all four following joints explicitly.
        from pxr import PhysxSchema
        for api in p.GetAppliedSchemas():
            if api.startswith("PhysxMimicJointAPI:"):
                assert p.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, api.split(":",1)[1])
        linear = p.IsA(UsdPhysics.PrismaticJoint)
        joint = UsdPhysics.PrismaticJoint(p) if linear else UsdPhysics.RevoluteJoint(p)
        limits = source_limits[str(p.GetName())]
        factor = 1 if linear else 180 / np.pi
        joint.CreateLowerLimitAttr().Set(float(limits.get("lower")) * factor)
        joint.CreateUpperLimitAttr().Set(float(limits.get("upper")) * factor)

        drive = UsdPhysics.DriveAPI.Apply(p, "linear" if linear else "angular")
        scale = 1 if linear else np.pi / 180
        drive.CreateTypeAttr().Set("acceleration")
        drive.CreateStiffnessAttr().Set(float(24000 * scale))
        drive.CreateDampingAttr().Set(float(310 * scale))
        drive.CreateMaxForceAttr().Set(200)

def validate(out):
    import numpy as np
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, UsdGeom, UsdPhysics, UsdUtils
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def matrix(xyz, rotation):
        result = np.eye(4)
        result[:3, 3] = xyz
        result[:3, :3] = rotation.as_matrix()
        return result

    def vector(element, attr, fallback):
        return np.fromstring(element.get(attr, fallback) if element is not None else fallback, sep=" ")

    joints = []
    for index, joint in enumerate(ET.parse(URDF).getroot().findall("joint")):
        origin = joint.find("origin")
        rpy = vector(origin, "rpy", "0 0 0")
        transform = matrix(vector(origin, "xyz", "0 0 0"), Rotation.from_euler("xyz", rpy))
        joints.append((joint.get("name"), joint.get("type"), joint.find("parent").get("link"),
                       joint.find("child").get("link"), transform, vector(joint.find("axis"), "xyz", "1 0 0")))
    arm = [j[0] for j in joints[:6]]
    base = matrix(BASE, Rotation.from_euler("z", -110, degrees=True))

    def fk(angles):
        frames = {"psm_base_link": base}
        pending = joints.copy()
        while pending:
            count = len(pending)
            for item in pending.copy():
                name, kind, parent, child, origin, axis = item
                if parent not in frames:
                    continue
                q = angles.get(name, 0)
                motion = np.eye(4)
                if kind == "prismatic":
                    motion[:3, 3] = axis * q
                elif kind != "fixed":
                    motion[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
                frames[child] = frames[parent] @ origin @ motion
                pending.remove(item)
            if len(pending) == count:
                raise ValueError("Disconnected source joints")
        return frames

    stage = create_stage()
    add_source_robot(stage)
    cache = UsdUtils.StageCache.Get()
    sid = cache.Insert(stage)
    sim = get_physx_simulation_interface()
    sim.attach_stage(sid.ToLongInt())
    step = 0

    def advance(n):
        nonlocal step
        for _ in range(n):
            sim.simulate(DT, step * DT)
            sim.fetch_results()
            step += 1

    try:
        advance(1)
        view = tensors.create_simulation_view("numpy", sid.ToLongInt())
        robot = view.create_articulation_view("/World/Mount/PSM/root_joint")
        if robot.count != 1:
            roots = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
            raise RuntimeError(f"articulation count {robot.count}, USD roots {roots}")
        names = list(robot.shared_metatype.dof_names)
        links = list(robot.shared_metatype.link_names)
        limits = robot.get_dof_limits()[0]
        with (out / "joint_mapping.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source_joint", "source_child", "joint_type", "isaac_dof", "isaac_link", "lower", "upper"])
            for name, kind, _, child, *_ in joints:
                idx = names.index(name) if name in names else None
                writer.writerow([name, child, kind, idx, links.index(child) if child in links else None,
                                 *(limits[idx] if idx is not None else ("",""))])
        results = []
        target_orientation = Rotation.from_euler("xyz", [-90, 0, 90], degrees=True)
        previous = [0, 0, 0.1, 0, 0, 0]
        arm_bounds = limits[[names.index(n) for n in arm]].T
        samples = [("home", np.zeros(3))]
        for i, label in enumerate("xyz"):
            for sign in (-1, 1):
                samples.append((label + str(sign), sign * np.eye(3)[i] * 0.005))
        origin = np.array([0.55, 0, 0.73])
        for scenario, delta in samples:
            target = origin + delta

            def residual(q):
                pose = fk(dict(zip(arm, q)))[EEF]
                rotation = Rotation.from_matrix(pose[:3,:3])
                return np.r_[pose[:3,3] - target, (target_orientation.inv() * rotation).as_rotvec() * 0.05]

            solved = least_squares(residual, previous, bounds=arm_bounds, max_nfev=150)
            previous = solved.x
            values = dict(zip(arm, previous))
            for n, sign in zip(("back","bottom","top","front"), (1,-1,-1,1)):
                values[f"psm_pitch_{n}_joint"] = sign * previous[1]
            q = np.array([[values.get(n, 0) for n in names]], dtype=np.float32)
            ix = np.array([0], dtype=np.uint32)
            if scenario == "home":
                robot.set_dof_positions(q, ix)
                robot.set_dof_velocities(np.zeros_like(q), ix)
            robot.set_dof_position_targets(q, ix)
            advance(240)
            measured = robot.get_dof_positions()[0]
            poses = robot.get_link_transforms()[0]
            if not (np.isfinite(measured).all() and np.isfinite(poses).all()):
                raise ValueError("Nonfinite PSM state")
            frames = fk(dict(zip(names, measured)))
            errors = {}
            for link in (EEF, TIP, RCM):
                pose = poses[links.index(link)]
                errors[link] = dict(position_mm=float(1000*np.linalg.norm(pose[:3]-frames[link][:3,3])),
                                    rotation_deg=float(np.rad2deg((Rotation.from_quat(pose[3:]).inv() *
                                        Rotation.from_matrix(frames[link][:3,:3])).magnitude())))
            eef = poses[links.index(EEF), :3]
            results.append(dict(scenario=scenario, target=target.tolist(), measured_eef=eef.tolist(),
                                target_error_mm=float(1000*np.linalg.norm(target-eef)), frames=errors,
                                q_target=q[0].tolist(), q_measured=measured.tolist()))
        (out / "source_control.json").write_text(json.dumps(dict(names=names, links=links, steps=step, samples=results), indent=2))
        jaw_indices = [names.index("psm_tool_gripper%d_joint" % i) for i in (1, 2)]
        jaw_results = []
        for angle in (-0.35, 0.0, -0.35, 0.0):
            command = q.copy()
            command[0, jaw_indices] = [angle, -angle]
            robot.set_dof_position_targets(command, ix)
            advance(120)
            actual = robot.get_dof_positions()[0, jaw_indices].tolist()
            jaw_results.append(dict(target=[angle, -angle], actual=actual))
        (out / "source_jaws.json").write_text(json.dumps(jaw_results, indent=2))
        if max(abs(a-t) for case in jaw_results for a,t in zip(case["actual"],case["target"])) > 0.03:
            raise RuntimeError("Source jaw tracking exceeds 0.03 rad")

        del robot, view
        if any(r["target_error_mm"] > 1 or any(v["position_mm"] > 1 or v["rotation_deg"] > 1
               for v in r["frames"].values()) for r in results):
            raise RuntimeError("Source EEF/TIP/RCM or Cartesian tracking exceeds I0 tolerances")
    finally:
        sim.detach_stage()
        cache.Erase(sid)


if __name__ == "__main__":
    app = open_app()
    try:
        validate(Path(sys.argv[1]))
    finally:
        app.close()








