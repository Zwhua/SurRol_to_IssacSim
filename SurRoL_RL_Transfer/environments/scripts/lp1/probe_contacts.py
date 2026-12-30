"""LP1 diagnostic using native PhysX report events and the original mesh assets."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local"))
from physics_only import DT, create_stage, open_app
from needle_reach import add_task_geometry
from source_control import EEF, add_source_robot

NEEDLE = "/World/Needle"
ROBOT = "/World/Mount/PSM"
FINGERS = tuple(f"{ROBOT}/psm_tool_gripper{i}_link" for i in (1, 2))


def can_activate(pairs, closed):
    return closed and all(tuple(sorted((NEEDLE, path))) in pairs for path in FINGERS)

def grip_diagnostic(robot, needle, tick, emit, events, grasp_state=None, statistics=None, initial_frame=61):
    """Test physical closure and before-constraint lift at the settled source layout."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    ix = np.array([0], dtype=np.uint32)
    names = list(robot.shared_metatype.dof_names)
    link_names = list(robot.shared_metatype.link_names)
    eef = link_names.index(EEF)
    arm = [names.index("psm_" + x + "_joint") for x in
           ("yaw", "pitch_end", "main_insertion", "tool_roll", "tool_pitch", "tool_yaw")]
    jaws = [names.index("psm_tool_gripper%d_joint" % i) for i in (1, 2)]
    follows = [names.index("psm_pitch_" + x + "_joint") for x in ("back", "bottom", "top", "front")]
    limits = robot.get_dof_limits()[0]
    needle_pose = needle.get_transforms()[0].copy()
    marker0 = needle_pose[:3] + Rotation.from_quat(needle_pose[3:]).apply([-0.02, 0, 0])
    yaw = Rotation.from_quat(needle_pose[3:]).as_euler("xyz")[2]
    desired = Rotation.from_euler("xyz", [-np.pi/2, 0, yaw])
    pose_height = 0.0095
    above = marker0 + [0, 0, pose_height + 0.015]
    grasp = marker0 + [0, 0, pose_height]
    sequence = [("approach_open", above, np.deg2rad(20), 240),
                ("descend_open", grasp, np.deg2rad(20), 192),
                ("close", grasp, 0.0, 144)]
    sequence.extend(("lift", grasp + [0, 0, amount], 0.0, 48) for amount in (0.002, 0.004, 0.006, 0.008, 0.012))

    if os.environ.get("SURROL_LP1_PROBE") != "probe_constraint_reset":
        sequence.extend([("transport", grasp + [0.004, 0, 0.016], 0.0, 96),
                     ("open", grasp + [0.004, 0, 0.016], np.deg2rad(20), 96),
                     ("retreat", above + [0.006, 0, 0.009], np.deg2rad(20), 96)])
    if os.environ.get("SURROL_LP1_PROBE") == "probe_constraint_loss":
        sequence = sequence[:8] + [
            ("retain_left", grasp + [0, 0, 0.012], 0.0, 144),
            ("lose_both", grasp + [0, 0, 0.012], 0.0, 144),
        ]
    touch = [False, False]
    frame = initial_frame

    for phase, xyz, jaw, frames in sequence:
        for step in range(frames):
            if grasp_state and step % 48 == 0:
                grasp_state.start_step(jaw == 0, all(touch), frame)
            if step % 12 == 0:
                pose = robot.get_link_transforms()[0, eef]
                q = robot.get_dof_positions().copy()
                jacobian = robot.get_jacobians()[0, eef-1][:, arm]
                error = np.r_[xyz - pose[:3], (desired * Rotation.from_quat(pose[3:]).inv()).as_rotvec()]
                dq = np.linalg.lstsq(jacobian, error, rcond=1e-5)[0]
                q[0, arm] += np.clip(dq, -0.1, 0.1)
                q[0, follows] = q[0, arm[1]] * np.array([1, -1, -1, 1])
                jaw_targets = [-jaw, jaw]
                if phase == "retain_left":
                    jaw_targets = [0, np.deg2rad(30)]
                if phase == "lose_both":
                    jaw_targets = np.deg2rad([-30,30])
                q[0, jaws] = jaw_targets
                robot.set_dof_position_targets(np.clip(q, *limits.T), ix)
            events.clear()
            tick()
            pose = robot.get_link_transforms()[0, eef]
            needle_pose = needle.get_transforms()[0].copy()
            frame += 1
            marker = needle_pose[:3] + Rotation.from_quat(needle_pose[3:]).apply([-0.02, 0, 0])
            pairs = [sorted((event["actors"][0], event["actors"][1])) for event in events
                     if any(np.linalg.norm(point["impulse"]) > 0 for point in event["points"])]
            touch = [sorted((NEEDLE, path)) in pairs for path in FINGERS]
            if grasp_state and (step+1)%48==0:
                grasp_state.finish_step(frame, float(marker[2]-marker0[2]), pose, needle_pose, touch)
            emit(dict(native_scene=statistics() if grasp_state else None, grasp_activated=bool(grasp_state and grasp_state.activated), joint_authored=bool(grasp_state and grasp_state.exists), test_phase=phase, target_eef=xyz.tolist(), eef=pose.tolist(),
                      jaw_targets=list(jaw_targets), jaw_positions=robot.get_dof_positions()[0,jaws].tolist(),
                      needle=needle_pose.tolist(), marker=marker.tolist(), lift_m=float(marker[2]-marker0[2]),
                      needle_contacts=touch, contact_pairs=pairs, control_boundary=(step+1)%48==0))

def build_scene():
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
    records = []

    stage = create_stage()
    add_source_robot(stage)
    # Flattened USD retained an unresolved mimic opinion. Source Bullet independently drives both jaws.
    joint = stage.GetPrimAtPath(ROBOT + "/joints/psm_tool_gripper1_joint")
    for schema in joint.GetAppliedSchemas():
        if schema.startswith("PhysxMimicJointAPI:"):
            joint.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, schema.split(":", 1)[1])
    # Author physics materials on the imported jaw box prims, including formerly instanced children.
    for path in FINGERS:
        jaw_prim = stage.GetPrimAtPath(path)
        while True:
            instances = [p for p in Usd.PrimRange(jaw_prim) if p.IsInstance()]
            if not instances:
                break
            for instance in instances:
                instance.SetInstanceable(False)

    add_task_geometry(stage)
    needle_prim = stage.GetPrimAtPath(NEEDLE)
    bounds = UsdGeom.Xformable(needle_prim)
    bounds.GetOrderedXformOps()[0].Set(Gf.Vec3d(0.55, 0, 0.6872))
    bounds.AddRotateZOp().Set(18)

    reports = (NEEDLE, *FINGERS)
    for path in reports:
        prim = stage.GetPrimAtPath(path)
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"Expected contact-report rigid body: {path}")
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    for label, coefficient in (("NeedleTray", 1.0), ("Jaw", 0.5)):
        material = UsdShade.Material.Define(stage, "/World/Materials/" + label)
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(coefficient)
        physics.CreateDynamicFrictionAttr(coefficient)
        physics.CreateRestitutionAttr(0.0)
        physx_mat = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        physx_mat.CreateFrictionCombineModeAttr("multiply")
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            selected = path.startswith((NEEDLE + "/", "/World/Tray/")) if label == "NeedleTray" else path.startswith(FINGERS)
            if selected and prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
                collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                collision.CreateContactOffsetAttr(0.0005)
                collision.CreateRestOffsetAttr(0.0)
                records.append(dict(collider=path, material=label, friction=coefficient,
                                    contact_offset_m=0.0005, rest_offset_m=0.0, restitution=0.0))
    return stage, records

def probe(out, fingers=False):
    import numpy as np
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils
    from scipy.spatial.transform import Rotation

    stage, records = build_scene()
    counts = []
    scene_api = PhysxSchema.PhysxSceneAPI.Get(stage, "/World/PhysicsScene")
    cache = UsdUtils.StageCache.Get()
    sid = cache.Insert(stage)
    sim = get_physx_simulation_interface()
    with (out / "contact.jsonl").open("x", buffering=1) as report, (out / "trajectory.jsonl").open("x", buffering=1) as trace:
        for repeat in range(3):
            frame = 0
            phase = "settle"
            event_count = 0
            events = []
            def on_contacts(headers, contacts):
                nonlocal event_count
                for h in headers:
                    actors = [str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0, h.actor1)]
                    shapes = [str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.collider0, h.collider1)]
                    data = contacts[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]
                    event_count += 1
                    row = dict(repeat=repeat, phase=phase, physical_frame=frame, control_step=frame//48,
                               actors=actors, shape_paths=shapes, event=str(h.type),
                               points=[dict(impulse=list(c.impulse), position=list(c.position),
                                            separation=float(c.separation)) for c in data])
                    events.append(row)
                    report.write(json.dumps(row) + "\n")

            sim.attach_stage(sid.ToLongInt())
            subscription = sim.subscribe_contact_report_events(on_contacts)
            try:
                def tick():
                    nonlocal frame
                    frame += 1
                    sim.simulate(DT, (frame - 1) * DT)
                    sim.fetch_results()

                tick()
                view = tensors.create_simulation_view("numpy", sid.ToLongInt())
                needle = view.create_rigid_body_view(NEEDLE)
                ix = np.array([0], dtype=np.uint32)
                initial = np.r_[[0.55, 0, 0.6872], Rotation.from_euler("z", 18, degrees=True).as_quat()]
                needle.set_transforms(initial[None].astype(np.float32), ix)
                needle.set_velocities(np.zeros((1, 6), dtype=np.float32), ix)
                authored = needle.get_transforms()[0].copy()
                settled = []
                for _ in range(60):
                    tick()
                    pose = needle.get_transforms()[0].copy()
                    velocity = needle.get_velocities()[0].copy()
                    marker = pose[:3] + Rotation.from_quat(pose[3:]).apply([-0.02, 0, 0])
                    trace.write(json.dumps(dict(repeat=repeat, frame=frame, root=pose.tolist(),
                                               marker=marker.tolist(), velocity=velocity.tolist()), allow_nan=False) + "\n")
                    settled.append((pose, velocity))
                p, v = settled[-1]
                counts.append(dict(repeat=repeat, contact_headers=event_count, initial=authored.tolist(),
                                   settled=p.tolist(), velocity=v.tolist(),
                                   min_z_m=float(min(item[0][2] for item in settled)),
                                   min_vz_m_s=float(min(item[1][2] for item in settled)),
                                   max_tail_speed_m_s=float(max(np.linalg.norm(item[1][:3]) for item in settled[-10:]))))
                if repeat == 0:
                    runtime = dict(mass=needle.get_masses().tolist(), com=needle.get_coms().tolist(),
                                   inertia=needle.get_inertias().tolist(), colliders=records,
                                   scene_gpu_dynamics=scene_api.GetEnableGPUDynamicsAttr().Get())
                    (out / "runtime_assets.json").write_text(json.dumps(runtime, indent=2))
                if fingers:
                    phase = "finger_diagnostic"
                    robot = view.create_articulation_view(ROBOT + "/root_joint")
                    def emit(row):
                        trace.write(json.dumps(dict(repeat=repeat, frame=frame, **row), allow_nan=False) + "\n")
                    from omni.physx import get_physx_statistics_interface
                    from omni.physx.bindings._physx import PhysicsSceneStats
                    statistics = get_physx_statistics_interface()
                    scene_path = PhysicsSchemaTools.sdfPathToInt("/World/PhysicsScene")
                    def runtime_stats():
                        result = PhysicsSceneStats()
                        if not statistics.get_physx_scene_statistics(sid.ToLongInt(), scene_path, result):
                            raise RuntimeError("PhysX statistics unavailable")
                        return {name: getattr(result,name) for name in dir(result) if name.startswith("nb_")}
                    grasp = None
                    if os.environ.get("SURROL_LP1_PROBE") in ("probe_constraint", "probe_constraint_reset", "probe_constraint_loss", "probe_constraint_regrasp"):
                        from grasp import Grasp, check_boundary
                        check_boundary()
                        def emit_grasp(row):
                            with (out / "grasp_events.jsonl").open("a") as log:
                                log.write(json.dumps(dict(repeat=repeat, **row)) + "\n")
                        grasp = Grasp(stage, NEEDLE, f"{ROBOT}/{EEF}", emit_grasp)
                    grip_diagnostic(robot, needle, tick, emit, events, grasp, runtime_stats)
                    if os.environ.get("SURROL_LP1_PROBE") == "probe_constraint_regrasp":
                        for _ in range(60):
                            tick()
                        grip_diagnostic(robot, needle, tick, emit, events, grasp, runtime_stats, frame)
                    if grasp:
                        grasp.release("reset", frame)
                        assert not stage.GetPrimAtPath("/World/LP1NeedleGrasp")
                    del robot
                del needle, view
            finally:
                del subscription
                sim.detach_stage()
    cache.Erase(sid)
    (out / "settling.json").write_text(json.dumps(counts, indent=2))
    if any(row["contact_headers"] == 0 or row["min_vz_m_s"] >= 0 or row["max_tail_speed_m_s"] > 0.01 for row in counts):
        raise RuntimeError("Settling gate failed; see per-step evidence")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    fingers = os.environ.get("SURROL_LP1_PROBE") in ("probe_fingers", "probe_constraint", "probe_constraint_reset", "probe_constraint_loss", "probe_constraint_regrasp")
    del sys.argv[1:]
    app = open_app()
    try:
        probe(out, fingers)
    finally:
        app.close()










