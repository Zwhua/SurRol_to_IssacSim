"""Helpers used only inside the headless Isaac Sim 6.2 process."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "configs/i1/psm_smoke.yaml").read_text())


def output():
    return Path(os.environ["I1_RUN"]).resolve()


def world():
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
    from isaacsim.core.simulation_manager import PhysxScene

    context = omni.usd.get_context()
    if context.get_stage() is None:
        context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    scene = PhysxScene("/World/PhysicsScene")
    scene.set_dt(CFG["dt"])
    physics = UsdPhysics.Scene.Get(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1.0)
    ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    ground.AddScaleOp().Set(Gf.Vec3f(3, 3, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    light = UsdLux.DomeLight.Define(stage, "/World/Dome")
    light.CreateIntensityAttr(1000)
    return stage


def begin(app):
    import omni.timeline
    from isaacsim.core.simulation_manager import SimulationManager as manager

    manager.setup_simulation(dt=CFG["dt"], device="cuda:0")
    omni.timeline.get_timeline_interface().play()
    app.update()
    manager.step()
    check_backend(manager)
    return manager


def check_backend(manager):
    scenes = manager.get_physics_scenes()
    info = dict(
        engine=manager.get_active_physics_engine(),
        device=str(manager.get_device()),
        scenes=[
            dict(
                type=type(s).__name__,
                gpu=s.get_enabled_gpu_dynamics(),
                solver=s.get_solver_type(),
                broadphase=s.get_broadphase_type(),
            )
            for s in scenes
        ],
    )
    print(json.dumps(info), flush=True)
    if (
        info["engine"] != "physx"
        or not info["device"].startswith("cuda")
        or not scenes
        or not all(s["gpu"] for s in info["scenes"])
    ):
        raise RuntimeError(f"PhysX GPU runtime not confirmed: {info}")
    return info


def advance(manager):
    before = manager.get_num_physics_steps()
    manager.step(steps=1, update_fabric=True)
    after = manager.get_num_physics_steps()
    if after != before + 1:
        raise RuntimeError(f"physics counter {before} -> {after}")
    return after, manager.get_simulation_time()


def camera(eye, target):
    import omni.replicator.core as rep

    cam = rep.create.camera(position=eye, look_at=target, clipping_range=(0.005, 20))
    rp = rep.create.render_product(cam, (800, 600))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach(rp)
    return annot, rp


def capture(annot, name):
    import omni.replicator.core as rep
    import numpy as np
    from PIL import Image

    rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=True)
    frame = np.asarray(annot.get_data())
    if frame.shape[:2] != (600, 800) or frame[:, :, :3].max() == frame[:, :, :3].min():
        raise ValueError("empty or constant camera frame")
    Image.fromarray(frame[:, :, :3]).save(output() / name)
