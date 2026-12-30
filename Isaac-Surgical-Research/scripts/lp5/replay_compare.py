"""Summarize real source, target, and open-loop contact timelines."""
from collections import Counter,defaultdict
from scipy.spatial.transform import Rotation
from common5 import *

def read_group(path,kind):
    out=defaultdict(list)
    if not path.is_file():return out
    for r in rows(path):
        if r["key"].startswith(kind+":"):
            out[r["key"].split(":",1)[1]].append(r)
    return out

def metrics(seq):
    initial=seq[0]["reset"]
    tail=seq[1:]
    relative=[]
    track=[]
    for r in tail:
        xyz=np.asarray(r["eef_m"])
        rotation=Rotation.from_euler("xyz",r["observation"]["observation"][3:6])
        relative.append(rotation.inv().apply(np.asarray(r["needle_pose"][:3])-xyz).tolist())
        track.append(float(np.linalg.norm(xyz-r["command_xyz_m"])*1000))
    first=lambda k:next((r["step"] for r in tail if r[k]),None)
    return dict(initial_tip_m=initial["tip"],initial_eef_m=initial["eef"],initial_needle_pose_m=initial["settled_pose_m"],
                relative_needle_m=relative,actual_jaw_rad=[r["observation"]["observation"][6] for r in tail],
                tracking_mm_median=float(np.median(track)),tracking_mm_max=max(track),
                first_close=first("jaw_closed"),first_grasp=first("grasp_constraint_exists"),first_lift=first("ever_lift"),
                first_goal=first("is_success"),bilateral=sum(r["same_object_contact"] for r in tail),
                contacts=[dict(step=r["step"],actors=[p["actors"] for p in r["contact_pairs"]]) for r in tail if r["contact_pairs"]])

def main():
    source={r["seed"]:r for r in read(REPO/"3C-RandomLayout-Extension/evaluation/seed_73501_030000.json")["rows"]}
    isaac=read_group(OLD/"policies/steps.jsonl","historical_trained")
    replays={}
    reasons=defaultdict(Counter)
    folders=[(OLD/"policies","historical_trained")]+[(d,"openloop") for d in sorted(OUT.glob("phase1-*")) if d.is_dir()]
    for folder,kind in folders:
        if kind=="openloop":replays.update(read_group(folder/"steps.jsonl",kind))
        event_file=folder/"grasp-events.jsonl"
        if event_file.is_file():
            for event in rows(event_file):
                if event["key"].startswith(kind+":") and event["event"]=="joint_removed":
                    reasons[event["key"]][event["reason"]]+=1
    output=[]
    for case in read(OUT/"cross-engine.json")["rows"]:
        key=case["layout"]
        b=source[case["seed"]]
        layout=b["layout"]
        center=np.array(layout["needle_position"])/5
        root=center+Rotation.from_quat(layout["needle_quaternion"]).apply([.0127,0,0])
        item=dict(layout=key,group=case["group"],source=dict(needle_com_m=center.tolist(),inferred_needle_root_m=root.tolist(),
            first=b["first"],bilateral=sum(r["bilateral"] for r in b["trace"]),releases=b["constraints_removed"],
            first_post_action_tip_m=(np.array(b["trace"][0]["tip_world"])/5).tolist(),max_lift_mm=b["max_lift_mm"]),
            isaac=metrics(isaac[key]),isaac_releases=dict(reasons["historical_trained:"+key]))
        replay=replays.get(key)
        if replay and len(replay)==51:
            assert np.array_equal([r["action"] for r in replay[1:]],case["bullet_actions"])
            item["openloop"]=metrics(replay)
            item["openloop_releases"]=dict(reasons["openloop:"+key])
        output.append(item)
    save(OUT/"contact-and-replay.json",output)

if __name__=="__main__":main()
