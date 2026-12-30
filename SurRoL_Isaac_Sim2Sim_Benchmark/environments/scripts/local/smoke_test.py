import csv
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

def run(out):
    from isaacsim import SimulationApp

    started = time.perf_counter()
    app = SimulationApp(
        {"headless": True, "disable_viewport_updates": True,
         "width": 480, "height": 360, "multi_gpu": False,
         "anti_aliasing": 0, "denoiser": False, "fast_shutdown": False, "limit_cpu_threads": 4,
         "extra_args": sys.argv[2:]},
        experience=str(Path(os.environ["EXP_PATH"]) / "isaacsim.exp.base.python.kit"),
    )
    startup = time.perf_counter() - started
    try:
        import omni.usd
        from pxr import PhysxSchema, UsdPhysics
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid
        import numpy as np

        dt = 1 / 240
        world = World(physics_dt=dt, rendering_dt=1/60, stage_units_in_meters=1, device="cpu")
        stage = omni.usd.get_context().get_stage()
        scene = next(UsdPhysics.Scene(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
        physics = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        physics.CreateEnableGPUDynamicsAttr(False).Set(False)
        physics.CreateBroadphaseTypeAttr("MBP").Set("MBP")
        world.scene.add_default_ground_plane()
        box = world.scene.add(DynamicCuboid(
            prim_path="/World/Box", name="cube", size=0.1, mass=1.0,
            position=np.array([0., 0., 0.6])))
        checks = []
        elapsed = 0.0
        with (out / "physics_trace.csv").open("x", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(("reset", "step", "physics_index", "z_m", "vz_m_s"))
            for reset in range(3):
                world.reset()
                initial_index = world.current_time_step_index
                position, _ = box.get_world_pose()
                assert abs(position[2] - 0.6) < 1e-4, position
                trace = []
                began = time.perf_counter()
                for step in range(1, 301):
                    world.step(render=False)
                    position, orientation = box.get_world_pose()
                    velocity = box.get_linear_velocity()
                    angular_velocity = box.get_angular_velocity()
                    index = world.current_time_step_index
                    assert index == initial_index + step, (index, initial_index, step)
                    assert all(math.isfinite(x) for x in (*position, *orientation, *velocity, *angular_velocity))
                    trace.append((float(position[2]), float(velocity[2])))
                    rows.writerow((reset + 1, step, index, *trace[-1]))
                elapsed += time.perf_counter() - began
                falling = min(vz for _, vz in trace) < -0.5
                supported = all(abs(z - 0.05) < 0.005 and abs(vz) < 0.05 for z, vz in trace[-30:])
                checks.append({"reset": reset+1, "falling": falling, "supported_by_ground": supported})
                assert falling and supported, checks[-1]

        summary = dict(python=platform.python_version(), startup_s=startup,
                       backend="PhysX", device=world.device, gpu_dynamics=physics.GetEnableGPUDynamicsAttr().Get(),
                       broadphase=physics.GetBroadphaseTypeAttr().Get(), physics_dt=world.get_physics_dt(),
                       physical_steps=900, step_loop_s=elapsed, physics_steps_per_s=900/elapsed, resets=checks)
        (out / "physics_summary.json").write_text(json.dumps(summary, indent=2))
    finally:
        app.close()

if __name__ == "__main__":
    run(Path(sys.argv[1]))



