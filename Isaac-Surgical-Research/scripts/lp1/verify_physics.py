"""Check the physical results from first-party Isaac traces."""
import json
from pathlib import Path

r=Path(__file__).resolve().parents[2]/"runs/lp1"
def stream(run,name):
    return [json.loads(line) for line in (r/run/name).read_text().splitlines()]

native=stream("constraint-native-01","trajectory.jsonl")
events=stream("constraint-native-01","grasp_events.jsonl")
loss=stream("constraint-loss-01","trajectory.jsonl")
reset=stream("constraint-reset-01","grasp_events.jsonl")
again=stream("constraint-regrasp-01","grasp_events.jsonl")
matrix=json.loads((r/"contact-matrix-01/matrix_summary.json").read_text())
assert len(matrix)==24 and all(x["actual"]==x["expected"] and x["expected_pairs_observed"] for x in matrix)
summary=[]
for repetition in range(3):
    native_frames={x["frame"]:x for x in native if x["repeat"]==repetition and "native_scene" in x}
    trial=[x for x in events if x["repeat"]==repetition]
    created=next(x for x in trial if x["event"]=="joint_authored")
    released=next(x for x in trial if x["event"]=="joint_removed")
    active=lambda frame: native_frames[frame]["native_scene"]["nb_active_constraints"]
    c=created["frame"]
    d=released["frame"]
    assert created["lift_m"]>0.005 and active(c)==0 and active(c+1)==1
    before=[x for x in native_frames.values() if x["control_boundary"] and x["grasp_activated"]
            and x["frame"]<c and 0<x["lift_m"]<=0.005]
    assert before and all(not x["joint_authored"] for x in before)
    assert released["reason"]=="open" and active(d)==1 and active(d+1)==0
    one=[x for x in loss if x["repeat"]==repetition and x.get("test_phase")=="retain_left"
         and x["control_boundary"] and x["needle_contacts"]==[True,False]]
    assert len(one)==3 and all(x["native_scene"]["nb_active_constraints"]==1 for x in one)
    losses=[x for x in loss if x["repeat"]==repetition and x.get("test_phase")=="lose_both"
            and x["control_boundary"] and not any(x["needle_contacts"])]
    assert any(x["native_scene"]["nb_active_constraints"]==0 for x in losses)
    assert any(x["repeat"]==repetition and x.get("reason")=="reset" for x in reset)
    assert sum(x["repeat"]==repetition and x["event"]=="joint_authored" for x in again)==2
    summary.append(dict(repetition=repetition,created=c,first_active=c+1,release=d,first_inactive=d+1,
                        lift_at_creation_m=created["lift_m"],single_finger_boundaries=len(one),
                        below_lift_boundaries=len(before),continuous_grasps=2))
(r/"native_grasp_verified.json").write_text(json.dumps(summary,indent=2))

