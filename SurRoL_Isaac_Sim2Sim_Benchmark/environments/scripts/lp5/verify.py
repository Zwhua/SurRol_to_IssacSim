"""Check native logs and guard historical artifacts and policy data partitions."""
from common5 import *
from collections import defaultdict

prior=read(OUT/"freeze.json")
mismatches=[k for k,v in prior.items() if not (REPO/k).is_file() or sha(REPO/k)!=v]
assert not mismatches,mismatches
save(OUT/"protection-verified.json",dict(count=len(prior),mismatches=mismatches))
split=read(OUT/"split-audit.json")["rows"]
by_seed={r["seed"]:r["role"] for r in split}
by_signature={r["geometry_signature"]:r["seed"] for r in split}
new={}
step_count=0
episodes=0
for d in sorted(OUT.iterdir()):
    if not (d/"episodes.jsonl").is_file():continue
    raw=defaultdict(list)
    for r in rows(d/"steps.jsonl"):raw[r["key"]].append(r)
    for r in rows(d/"episodes.jsonl"):
        chunk=raw[r["policy"]+":"+r["layout"]]
        assert [v["step"] for v in chunk]==list(range(51))
        assert all(v["frame"]==chunk[0]["reset"]["frame"]+48*v["step"] for v in chunk[1:])
        assert all(v["truncated"]==(v["step"]==50) and not v["terminated"] for v in chunk[1:])
        assert all(v["reward"]==(0 if np.linalg.norm(np.subtract(v["observation"]["achieved_goal"],v["observation"]["desired_goal"]))<.025 else -1) for v in chunk[1:])
        assert r["full"]==(chunk[-1]["ever_grasp"] and chunk[-1]["ever_lift"] and all(v["stable_step"] for v in chunk[-5:]))
        if r["policy"]!="correction":assert not any(v.get("teacher_control") for v in chunk)
        key=r["seed"]
        if key not in by_seed:
            obs=chunk[0]["observation"]
            reset=chunk[0]["reset"]
            sig=hashlib.sha256(np.round(np.r_[reset["pre_settle_pose_m"],np.asarray(obs["desired_goal"])/5],6).tobytes()).hexdigest()
            assert sig not in by_signature or by_signature[sig]==key
            by_signature[sig]=key
            record=dict(seed=key,layout=r["layout"],signature=sig,physical_pose=reset["pre_settle_pose_m"],
                        settled_pose=reset["settled_pose_m"],initial_q=reset["q"],goal_m=(np.asarray(obs["desired_goal"])/5).tolist(),
                        partition="exploratory-sealed" if d.name.startswith("sealed") else r["policy"])
            if key not in new:new[key]=record
            else:assert record["signature"]==new[key]["signature"]
        step_count+=50
        episodes+=1
save(OUT/"verified.json",dict(episodes=episodes,steps=step_count,unique_new_layouts=list(new.values())))
print(episodes,"episodes;",step_count,"native control steps; protected",len(prior))
