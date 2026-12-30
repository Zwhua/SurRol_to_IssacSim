"""Windows native, renderer-free Isaac Kit / PhysX smoke test."""
import csv
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

DT = 1 / 240
PROJECT = Path(__file__).resolve().parents[2]


def create_stage():
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx.CreateEnableGPUDynamicsAttr(False)
    physx.CreateBroadphaseTypeAttr("MBP")
    physx.CreateTimeStepsPerSecondAttr(240)
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1)
    ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    ground.AddScaleOp().Set(Gf.Vec3f(3, 3, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    return stage


def open_app(extra_args=()):
    from isaacsim import SimulationApp

    return SimulationApp(
        {"headless": True, "disable_viewport_updates": True, "create_new_stage": False,
         "width": 480, "height": 360, "limit_cpu_threads": 4, "multi_gpu": False,
         "fast_shutdown": False, "extra_args": [
             "--ext-folder", str(Path(os.environ["ISAAC_PATH"]) / "extscache"), *extra_args,

         ]},
        experience=os.environ["SURROL_LOCAL_KIT"],
    )


def main(out):
    launched = perf_counter()
    app = open_app()
    startup = perf_counter() - launched
    try:
        from omni.physx import get_physx_simulation_interface
        import omni.physics.tensors as tensors
        from pxr import Gf, UsdGeom, UsdPhysics, UsdUtils
        import numpy as np

        sim = get_physx_simulation_interface()
        resets = []
        with (out / "physics_trace.csv").open("x", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(("reset", "step", "simulation_time_s", "z_m", "vz_m_s"))
            for reset in range(1, 4):
                stage = create_stage()
                cube = UsdGeom.Cube.Define(stage, "/World/Box")
                cube.CreateSizeAttr(0.1)
                cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.6))
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
                UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(1)
                cache = UsdUtils.StageCache.Get()
                stage_id = cache.Insert(stage)
                sim.attach_stage(stage_id.ToLongInt())
                try:
                    sim.simulate(DT, 0)
                    sim.fetch_results()
                    view = tensors.create_simulation_view("numpy", stage_id.ToLongInt())
                    body = view.create_rigid_body_view("/World/Box")
                    trace = []
                    began = perf_counter()
                    for step in range(2, 302):
                        sim.simulate(DT, (step - 1) * DT)
                        sim.fetch_results()
                        pose = body.get_transforms()[0]
                        velocity = body.get_velocities()[0]
                        if not (np.isfinite(pose).all() and np.isfinite(velocity).all()):
                            raise ValueError(f"Nonfinite body state at step {step}")
                        trace.append((float(pose[2]), float(velocity[2])))
                        rows.writerow((reset, step, step * DT, *trace[-1]))
                    elapsed = perf_counter() - began
                    checks = dict(reset=reset, elapsed_s=elapsed,
                                  starts_at_reset_pose=0.59 < trace[0][0] < 0.6,
                                  falling=min(vz for _, vz in trace) < -0.5,
                                  supported=all(abs(z - 0.05) < 0.005 and abs(vz) < 0.05
                                                for z, vz in trace[-30:]))
                    if not all(checks[k] for k in ("starts_at_reset_pose", "falling", "supported")):
                        raise RuntimeError(checks)
                    resets.append(checks)
                    del body, view
                finally:
                    sim.detach_stage()
                    cache.Erase(stage_id)

        elapsed = sum(record["elapsed_s"] for record in resets)
        summary = dict(python=platform.python_version(), startup_s=startup,
                       backend="PhysX", device="cpu", gpu_dynamics=False, broadphase="MBP",
                       physics_dt=DT, measured_physical_steps=900, setup_physical_steps=3,
                       step_loop_s=elapsed, physics_steps_per_s=900 / elapsed, resets=resets)
        (out / "physics_summary.json").write_text(json.dumps(summary, indent=2))
    finally:
        app.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))




