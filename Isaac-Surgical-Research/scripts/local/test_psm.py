"""Drive the I0 ORBIT reference PSM with native PhysX position targets."""
import csv
import importlib
import json
import os
from pathlib import Path
import sys

from physics_only import DT, create_stage, open_app

ROOT = Path(__file__).resolve().parents[2]


def main(out):
    app = open_app()
    try:
        import numpy as np
        import omni.physics.tensors as tensors
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdUtils

        sys.path.insert(0, str(ROOT / "scripts/i1"))
        reference = importlib.import_module("05_psm_smoke")
        stage = create_stage()
        reference.configure(stage, Path(os.environ["SURROL_LOCAL_PSM"]))
        cache = UsdUtils.StageCache.Get()
        stage_id = cache.Insert(stage)
        sim = get_physx_simulation_interface()
        sim.attach_stage(stage_id.ToLongInt())
        try:
            step = 0

            def advance(count=1):
                nonlocal step
                for _ in range(count):
                    sim.simulate(DT, step * DT)
                    sim.fetch_results()
                    step += 1

            advance()
            view = tensors.create_simulation_view("numpy", stage_id.ToLongInt())
            robot = view.create_articulation_view("/World/Mount/PSM")
            if robot.count != 1:
                raise RuntimeError(f"Expected one PSM, got {robot.count}")
            names = list(robot.shared_metatype.dof_names)
            links = list(robot.shared_metatype.link_names)
            limits = robot.get_dof_limits()[0].copy()
            config = reference.CFG
            if set(names) != set(config["joint_pos"]):
                raise RuntimeError(names)
            home = np.array([[config["joint_pos"][name] for name in names]], dtype=np.float32)
            indices = np.array([0], dtype=np.uint32)

            def reset():
                robot.set_dof_positions(home, indices)
                robot.set_dof_velocities(np.zeros_like(home), indices)
                robot.set_dof_position_targets(home, indices)
                q, v, _, _ = reference.state(robot)
                if not np.allclose(q, home[0], atol=1e-6) or np.max(abs(v)) > 1e-6:
                    raise RuntimeError("PSM reset did not restore positions and velocities")
                advance(120)
                return reference.state(robot)

            records = []
            with (out / "psm_trace.csv").open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["scenario", "physics_step", "q", "qd", "root_xyzw", "links_xyzw"])
                for index, name in enumerate(names):
                    for direction in (-1, 1):
                        before, _, _, links_before = reset()
                        goal = home.copy()
                        amount = 0.010 if "insertion" in name else 0.05
                        goal[0, index] = np.clip(home[0, index] + amount * direction, *limits[index])
                        robot.set_dof_position_targets(goal, indices)
                        for _ in range(60):
                            advance(4)
                            state = reference.state(robot)
                            writer.writerow([f"{name}:{direction}", step, *[v.tolist() for v in state]])
                        q, _, _, poses = state
                        delta = float(q[index] - before[index])
                        records.append(dict(joint=name, direction=direction, delta=delta,
                                            command=float(goal[0, index]),
                                            max_link_delta_m=float(np.linalg.norm(
                                                poses[:, :3] - links_before[:, :3], axis=1
                                            ).max()),
                                            passed=delta * direction > amount * 0.25))
                jaw_indices = [names.index(f"psm_tool_gripper{i}_joint") for i in (1, 2)]
                jaws = []
                reset()
                for label, first, second in (("open", -0.3, 0.3), ("close", 0.0, 0.0)):
                    target = home.copy()
                    target[0, jaw_indices] = [first, second]
                    robot.set_dof_position_targets(target, indices)
                    for _ in range(90):
                        advance(4)
                        state = reference.state(robot)
                        writer.writerow([label, step, *[v.tolist() for v in state]])
                    jaws.append(state[0][jaw_indices].tolist())
            result = dict(asset="ORBIT-Surgical psm_col.usd", device="cpu", physics_steps=step,
                          dof_names=names, link_names=links, joint_limits=limits.tolist(),
                          home=home.tolist(), commands=records, jaw_states=jaws,
                          jaw_pass=abs(jaws[0][0] - jaws[0][1]) - abs(jaws[1][0] - jaws[1][1]) > 0.15)
            (out / "psm_summary.json").write_text(json.dumps(result, indent=2))
            if not all(r["passed"] for r in records) or not result["jaw_pass"]:
                raise RuntimeError("See psm_summary.json for failed control checks")
            del robot, view
        finally:
            sim.detach_stage()
            cache.Erase(stage_id)
    finally:
        app.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))


