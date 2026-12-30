import csv
import json
import numpy as np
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


def main(app):
    import omni.physics.tensors as tensors
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    stage = world()
    box = UsdGeom.Cube.Define(stage, "/World/Box")
    box.CreateSizeAttr(0.1)
    box.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.6))
    UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    PhysxSchema.PhysxContactReportAPI.Apply(box.GetPrim()).CreateThresholdAttr(0.0)
    UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(1.0)
    annot, rp = camera((1.2, 1, 0.9), (0, 0, 0.22))
    manager = begin(app)
    view = tensors.create_simulation_view("numpy")
    body = view.create_rigid_body_view("/World/Box")
    contacts = view.create_rigid_contact_view(
        "/World/Box", filter_patterns=["/World/Ground"]
    )
    history = []
    with (output() / "physics_trace.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow("step time x y z vx vy vz wx wy wz ground_force_N".split())
        for _ in range(CFG["steps"]):
            step, time = advance(manager)
            pos = body.get_transforms()[0, :3].copy()
            vel = body.get_velocities()[0].copy()
            force = float(
                np.linalg.norm(contacts.get_contact_force_matrix(dt=CFG["dt"]))
            )
            row = [step, time, *pos, *vel, force]
            writer.writerow(row)
            if not np.isfinite(row).all():
                raise ValueError("nonfinite cube state")
            history.append(row)
    a = np.array(history)
    tail = a[-30:]
    checks = dict(
        falling=bool(a[:, 7].min() < -0.5 and a[0, 4] - tail[-1, 4] > 0.4),
        supported=bool((a[:, 11] > 1).any()),
        settled=bool(
            np.max(np.abs(tail[:, 4] - 0.05)) < 0.005
            and np.abs(tail[:, 5:11]).max() < 0.05
        ),
    )
    result = dict(backend=check_backend(manager), steps=len(a), checks=checks)
    (output() / "physics_summary.json").write_text(json.dumps(result, indent=2))
    if not all(checks.values()):
        raise RuntimeError(result)
    capture(annot, "empty_scene.png")


if __name__ == "__main__":
    app = SimulationApp({"headless": True})
    try:
        main(app)
    finally:
        app.close()
