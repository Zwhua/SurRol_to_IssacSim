"""Single stationary PSM, ORBIT drive parameters, native PhysX tensor observations."""

import argparse
import csv
import importlib
import json
import math
import numpy as np
from pathlib import Path
from isaacsim import SimulationApp
from scene_tools import (
    CFG,
    advance,
    begin,
    camera,
    capture,
    check_backend,
    output,
    world,
)


def configure(stage, asset):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    mount = UsdGeom.Xform.Define(stage, "/World/Mount")
    mount.AddTranslateOp().Set(Gf.Vec3d(*CFG["base_xyz_m"]))
    prim = stage.DefinePrim("/World/Mount/PSM")
    prim.GetReferences().AddReference(str(asset.resolve()))
    root = PhysxSchema.PhysxArticulationAPI.Apply(prim)
    root.CreateEnabledSelfCollisionsAttr(False)
    root.CreateSolverPositionIterationCountAttr(4)
    root.CreateSolverVelocityIterationCountAttr(0)
    seen = set()
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            rb.CreateDisableGravityAttr(False)
            rb.CreateMaxDepenetrationVelocityAttr(5.0)
        name = p.GetName()
        if name not in CFG["joint_pos"]:
            continue
        linear = p.IsA(UsdPhysics.PrismaticJoint)
        group = CFG["jaw" if "gripper" in name else "arm"]
        # USD angular drive target is degrees, gains are torque per degree.
        units = 1 if linear else 180 / math.pi
        drive = UsdPhysics.DriveAPI.Apply(p, "linear" if linear else "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(CFG["joint_pos"][name] * units)
        drive.CreateTargetVelocityAttr(0)
        drive.CreateStiffnessAttr(group["stiffness"] / units)
        drive.CreateDampingAttr(group["damping"] / units)
        drive.CreateMaxForceAttr(group["effort"])
        PhysxSchema.PhysxJointAPI.Apply(p).CreateMaxJointVelocityAttr(
            group["velocity"] * units
        )
        seen.add(name)
    if seen != set(CFG["joint_pos"]):
        raise ValueError(f"ORBIT drives missing: {set(CFG['joint_pos']) - seen}")


def state(robot):
    values = [
        robot.get_dof_positions(),
        robot.get_dof_velocities(),
        robot.get_root_transforms(),
        robot.get_link_transforms(),
    ]
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("nonfinite PSM state")
    return [v[0].copy() for v in values]


def main(app, asset):
    import omni.physics.tensors as tensors
    from pxr import UsdGeom

    # Resolve dependencies again using the active Kit resolver.
    folder = output() / "kit-asset"
    folder.mkdir()
    if importlib.import_module("04_verify_assets").verify(asset, folder):
        raise ValueError("asset closure unresolved in Kit")
    stage = world()
    configure(stage, asset)
    # Frame full robot bounds, which differ from the source URDF workspace.
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = cache.ComputeWorldBound(
        stage.GetPrimAtPath("/World/Mount/PSM")
    ).ComputeAlignedRange()
    center = np.array(bounds.GetMidpoint())
    radius = np.linalg.norm(bounds.GetSize())
    annot, rp = camera(tuple(center + radius * np.array([1, -1, 0.65])), tuple(center))
    stage.GetRootLayer().Export(str(output() / "psm_scene.usd"))
    manager = begin(app)
    view = tensors.create_simulation_view("numpy")
    robot = view.create_articulation_view("/World/Mount/PSM")
    meta = robot.shared_metatype
    names = list(meta.dof_names)
    if robot.count != 1 or set(names) != set(CFG["joint_pos"]):
        raise ValueError(names)
    initial = np.array([[CFG["joint_pos"][n] for n in names]], dtype=np.float32)
    index = np.array([0], dtype=np.uint32)
    base = robot.get_root_transforms().copy()
    if not np.allclose(
        base[0, :3], CFG["base_xyz_m"], atol=CFG["reset_abs_tol"], rtol=0
    ) or not np.allclose(
        abs(base[0, 3:]), [0, 0, 0, 1], atol=CFG["reset_abs_tol"], rtol=0
    ):
        raise ValueError(f"base placement {base}")

    def reset():
        robot.set_root_transforms(base, index)
        robot.set_root_velocities(np.zeros((1, 6), dtype=np.float32), index)
        robot.set_dof_positions(initial, index)
        robot.set_dof_velocities(np.zeros_like(initial), index)
        robot.set_dof_position_targets(initial, index)

    reset()
    initial_q, initial_v, _, _ = state(robot)
    limits = robot.get_dof_limits()[0]
    with (output() / "psm_joint_inventory.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            ["name", "type", "lower", "upper", "initial", "velocity", "drive_group"]
        )
        for i, n in enumerate(names):
            w.writerow(
                [
                    n,
                    meta.dof_types[i],
                    *limits[i],
                    initial_q[i],
                    initial_v[i],
                    "jaw" if "gripper" in n else "arm",
                ]
            )
    with (output() / "psm_rigid_body_inventory.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["link", "mass", "inertia"])
        for link_name, mass, inertia in zip(
            meta.link_names, robot.get_masses()[0], robot.get_inertias()[0], strict=True
        ):
            w.writerow([link_name, mass, inertia.tolist()])
    drift = np.zeros(len(names))
    with (output() / "psm_state_trace.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["physics_step", "time_s", "q", "qd", "base_xyzw", "links_xyzw"])
        for _ in range(CFG["steps"]):
            step, t = advance(manager)
            q, v, b, links = state(robot)
            w.writerow([step, t, *[x.tolist() for x in (q, v, b, links)]])
            drift = np.maximum(drift, abs(q - initial[0]))
            if np.any(
                drift
                > [CFG["drift_m" if "insertion" in n else "drift_rad"] for n in names]
            ):
                raise ValueError(f"excess joint drift {drift}")
    with (output() / "psm_reset_results.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "reset",
                "pre_q_qd_base_links",
                "post_q_qd_base_links",
                "q_error",
                "v_error",
                "base_error",
                "next_physics_step",
                "next_state",
            ]
        )
        for i in range(CFG["resets"]):
            pre = [v.tolist() for v in state(robot)]
            reset()
            post = state(robot)
            errors = [
                np.max(abs(post[0] - initial[0])),
                np.max(abs(post[1])),
                np.max(abs(post[2] - base[0])),
            ]
            step, _ = advance(manager)
            resumed = state(robot)
            w.writerow(
                [
                    i + 1,
                    pre,
                    [v.tolist() for v in post],
                    *errors,
                    step,
                    [v.tolist() for v in resumed],
                ]
            )
            if max(errors) > CFG["reset_abs_tol"]:
                raise ValueError(errors)
    capture(annot, "psm_scene.png")
    result = dict(
        backend=check_backend(manager),
        steps=CFG["steps"],
        resets=CFG["resets"],
        dof_names=names,
        links=list(meta.link_names),
        max_drift=drift.tolist(),
        nonfinite=0,
    )
    (output() / "psm_smoke_summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", type=Path)
    args = parser.parse_args()
    app = SimulationApp({"headless": True})
    try:
        main(app, args.asset)
    finally:
        app.close()
