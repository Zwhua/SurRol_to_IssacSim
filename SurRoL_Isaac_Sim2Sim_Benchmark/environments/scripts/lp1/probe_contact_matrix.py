"""Isolated native PhysX contact cases for the NeedlePick identity filter."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local"))
from physics_only import DT, create_stage, open_app
from probe_contacts import NEEDLE, FINGERS, can_activate

CASES = {
    "none": (None, None, True, False),
    "left_only": (NEEDLE, None, True, False),
    "right_only": (None, NEEDLE, True, False),
    "same_needle": (NEEDLE, NEEDLE, True, True),
    "both_tray": ("/World/Tray", "/World/Tray", True, False),
    "different_actors": (NEEDLE, "/World/Other", True, False),
    "needle_tray_only": (None, None, True, False),
    "open_jaws_contact": (NEEDLE, NEEDLE, False, False),
}


def run(out):
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, UsdGeom, UsdPhysics, UsdUtils
    sim = get_physx_simulation_interface()
    cache = UsdUtils.StageCache.Get()
    results = []

    def box(stage, path, x, z, width, dynamic):
        p = UsdGeom.Cube.Define(stage, path)
        p.CreateSizeAttr(1)
        p.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, z))
        p.AddScaleOp().Set(Gf.Vec3f(width, 0.005, 0.005))
        UsdPhysics.CollisionAPI.Apply(p.GetPrim())
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(p.GetPrim())
            PhysxSchema.PhysxContactReportAPI.Apply(p.GetPrim()).CreateThresholdAttr(0.0)

    with (out/"cases.jsonl").open("x", buffering=1) as stream:
        for case, (left, right, closed, expected) in CASES.items():
            for repeat in range(3):
                stage = create_stage()
                box(stage, FINGERS[0], -0.004, 0.21, 0.003, True)
                box(stage, FINGERS[1], 0.004, 0.21, 0.003, True)
                if left is not None and left == right:
                    box(stage, left, 0.0, 0.20, 0.013, False)
                else:
                    for x, actor in ((-0.004,left),(0.004,right)):
                        if actor:
                            box(stage, actor, x, 0.20, 0.004, False)
                if case == "needle_tray_only":
                    box(stage, "/World/Tray", 0.03, 0.20, 0.015, False)
                    box(stage, NEEDLE, 0.03, 0.21, 0.003, True)
                sid = cache.Insert(stage)
                sim.attach_stage(sid.ToLongInt())
                pairs = set()
                activated = False
                observed = set()

                def callback(headers, data):
                    for h in headers:
                        start = h.contact_data_offset
                        points = data[start:start+h.num_contact_data]
                        if not any(sum(v*v for v in p.impulse) > 0 for p in points):
                            continue
                        actors = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0,h.actor1)))
                        pairs.add(actors)
                        stream.write(json.dumps(dict(case=case, repeat=repeat, frame=frame+1,
                            actors=actors, normal_impulse_vectors=[list(p.impulse) for p in points])) + "\n")

                subscription = sim.subscribe_contact_report_events(callback)
                try:
                    for frame in range(36):
                        pairs.clear()
                        sim.simulate(DT, frame*DT)
                        sim.fetch_results()
                        observed.update(pairs)
                        activated |= can_activate(pairs, closed)
                finally:
                    del subscription
                    sim.detach_stage()
                    cache.Erase(sid)
                expected_pairs = {tuple(sorted((f,a))) for f,a in zip(FINGERS,(left,right)) if a}
                if case == "needle_tray_only":
                    expected_pairs.add(tuple(sorted((NEEDLE,"/World/Tray"))))
                pair_check = expected_pairs <= observed
                results.append(dict(case=case, repeat=repeat, actual=activated, expected=expected,
                                    expected_pairs_observed=pair_check, observed=sorted(observed)))
    (out / "matrix_summary.json").write_text(json.dumps(results, indent=2))
    assert all(r["actual"] == r["expected"] and r["expected_pairs_observed"] for r in results)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    del sys.argv[1:]
    app = open_app()
    try:
        run(out)
    finally:
        app.close()

