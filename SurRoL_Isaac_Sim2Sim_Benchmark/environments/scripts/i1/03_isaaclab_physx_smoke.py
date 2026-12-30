import argparse
import json
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
from scene_tools import CFG, check_backend, output


def main():
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args()
    cfg = SimulationCfg(
        dt=CFG["dt"], device="cuda:0", physics=PhysxCfg(), log_dir=str(output())
    )
    with launch_simulation(cfg, args):
        from isaacsim.core.simulation_manager import SimulationManager

        sim = SimulationContext(cfg)
        sim.reset()
        manager = sim.physics_manager
        name = type(manager).__module__ + "." + type(manager).__name__
        if not name.startswith("isaaclab_physx.") or sim.physics_sim_view is None:
            raise RuntimeError(name)
        info = check_backend(SimulationManager)
        from omni.physx import get_physx_interface

        intervals = []
        subscription = get_physx_interface().subscribe_physics_step_events(
            intervals.append
        )
        for _ in range(CFG["steps"]):
            sim.step(render=False)
        steps = len(intervals)
        del subscription
        result = dict(
            manager=name,
            view=type(sim.physics_sim_view).__name__,
            dt=cfg.dt,
            device=sim.device,
            physics_steps=steps,
            elapsed_s=sum(intervals),
            **{"runtime": info},
        )
        (output() / "lab-runtime.json").write_text(
            json.dumps(result, indent=2, default=str)
        )
        if steps != CFG["steps"] or abs(sum(intervals) - steps * cfg.dt) > 1e-4:
            raise RuntimeError(result)
        sim.stop()


if __name__ == "__main__":
    main()
