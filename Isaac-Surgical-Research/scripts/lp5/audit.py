"""Freeze historical files and audit matched layouts and actual teacher labels."""
from collections import Counter
from common5 import *
import zipfile

models={
"M0":OLD/"portable/trained.npz","BC":OLD/"bc/bc_continuous.npz","BC-classifier":OLD/"bc/bc_classifier.npz",
"BC-corrected":OLD/"bc/correction.npz","HER":OLD/"rl/actor.npz",
"T0":ROOT/"runs/lp1/frozen-policies/ddpgbc_72411.npz","T1":ROOT/"runs/lp2/t1-bc.npz",
"C4-hold":ROOT/"runs/lp2/c4_hold.npz","Reach":ROOT/"runs/local/rl-extended-01/step_005000.pt"}
def forward(bundle,x):
    norm=np.clip((np.asarray(x,dtype=np.float32)-bundle["mean"])/bundle["std"],-bundle["limit"],bundle["limit"]).astype(np.float32)
    z=norm
    for i in (0,2,4,6):
        z=z @ bundle[f"weight{i}"].T+bundle[f"bias{i}"]
        if i!=6: z=np.maximum(z,0)
    return norm,np.tanh(z)

def main():
    freeze=OUT/"freeze.json"
    sources={}
    for n in range(1,5):
        for part in ("scripts","runs","configs","reports","figures","videos"):
            d=ROOT/part/f"lp{n}"
            sources.update({str(p.relative_to(REPO)):p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts})
    upstream=REPO/"3D-Final-Evaluation/MODEL_FREEZE_MANIFEST.json"
    sources[str(upstream.relative_to(REPO))]=upstream
    for m in read(upstream)["models"].values():
        path=(upstream.parent/m["path"]).resolve()
        assert sha(path)==m["sha256"]
        sources[str(path.relative_to(REPO))]=path
    for p in models.values():
        sources[str(p.relative_to(REPO))]=p
    actual={name:sha(path) for name,path in sorted(sources.items())}
    if freeze.exists():
        assert read(freeze)==actual,"Frozen input changed"
    else:
        save(freeze,actual)
    model_data={}
    for name,path in models.items():
        item=dict(path=str(path.relative_to(REPO)),sha256=sha(path))
        if path.suffix==".npz":
            with np.load(path) as bundle:
                item.update(shapes={k:list(bundle[k].shape) for k in bundle.files},
                    normalizer={k:bundle[k].tolist() for k in ("mean","std","limit")})
        model_data[name]=item
    save(OUT/"models.json",model_data)
    source=read(OLD/"source-layouts.json")
    split=read(ROOT/"reports/lp4/LP4_DATA_SPLIT.json")
    demo=traces(OLD/"demonstrations/steps.jsonl")
    corr=traces(OLD/"correction/steps.jsonl")
    dev=traces(OLD/"policies/steps.jsonl")
    # This source contains several policies per layout, so preserve the historical run explicitly.
    history_trace={}
    for r in rows(OLD/"policies/steps.jsonl"):
        if r["key"].startswith("historical_trained:"):
            history_trace.setdefault(r["key"].split(":")[1],[]).append(r)
    actual_dev={r["layout"]:r for r in rows(OLD/"policies/episodes.jsonl") if r["policy"]=="historical_trained"}
    bullet={r["seed"]:r for r in read(REPO/"3C-RandomLayout-Extension/evaluation/seed_73501_030000.json")["rows"]}
    groups=Counter()
    pairs=[]
    with np.load(models["M0"]) as model:
        for layout in source:
            key=layout["layout_id"]
            b=bullet[layout["seed"]]
            i=history_trace[key]
            inv=i[0]["observation"]
            src=b["layout"]
            assert src["signature"]==layout["source_settled_observation"]["signature"] and len(b["trace"])==50 and len(i)==51
            label=f"G{int(b['stages']['stable'])}{int(actual_dev[key]['full'])}"
            groups[label]+=1
            norm,acts=forward(model,[features(src),features(inv)])
            actions=np.array([r["action"] for r in b["trace"]])
            native=np.array([r["action"] for r in i[1:]])
            ee=np.array([r["eef_world"] for r in b["trace"]])/5
            marker=np.array([r["waypoint_world"] for r in b["trace"]])/5
            delta=np.max(abs(actions-native),axis=1)
            em=np.linalg.norm(ee-[r["eef_m"] for r in i[1:]],axis=1)*1000
            mm=np.linalg.norm(marker-[r["marker_m"] for r in i[1:]],axis=1)*1000
            first=lambda arr,th: next((s+1 for s,v in enumerate(arr) if v>th),None)
            pairs.append(dict(layout=key,seed=layout["seed"],group=label,source_initial=src,isaac_initial=inv,
                initial_marker_mm=200*float(np.linalg.norm(np.subtract(src["achieved_goal"],inv["achieved_goal"]))),
                normalized=norm.tolist(),first_actor_action=acts.tolist(),
                first_action_step=first(delta,CFG["divergence"]["action_linf"]),
                first_eef_step=first(em,CFG["divergence"]["eef_mm"]),
                first_marker_step=first(mm,CFG["divergence"]["marker_mm"]),
                bullet_first=b["first"],isaac_first={k:actual_dev[key][k] for k in ("first_grasp","first_goal")},
                bullet_actions=actions.tolist()))
    assert dict(groups)=={"G11":9,"G10":5,"G01":4,"G00":12}
    save(OUT/"cross-engine.json",dict(groups=dict(groups),rows=pairs))
    entries=[]
    for role,data in (("demo",demo),("correction",corr),("development",history_trace)):
        for key,rr in data.items():
            initial=rr[0]
            pose=np.asarray(initial["reset"]["pre_settle_pose_m"])
            goal=np.asarray(initial["observation"]["desired_goal"])/5
            sig=hashlib.sha256(np.round(np.r_[pose,goal],6).tobytes()).hexdigest()
            entries.append(dict(layout_id=key,seed=int(key.split("-")[-1]),role=("train" if key in split["train"] else "validation") if role=="demo" else role,
                geometry_signature=sig,needle_pose=pose.tolist(),goal_m=goal.tolist(),psm_q=initial["reset"]["q"],source=role))
    assert len({r["seed"] for r in entries})==len({r["geometry_signature"] for r in entries})==len(entries)
    save(OUT/"split-audit.json",dict(rows=entries,overlap=0,original_sealed="not opened"))
    labels=Counter()
    for episode in corr.values():
        for prev,r in zip(episode,episode[1:]):
            label="teacher_executed" if r["teacher_control"] else "actor_visited"
            labels[label]+=1
            for key in ("approach","aligned","jaw_closed","same_object_contact","ever_lift","stable_step"):
                labels[f"{label}/{key}"]+=bool(prev.get(key))
    save(OUT/"lp4-correction-audit.json",dict(layouts=len(corr),counts=dict(labels),training_mix="64 original + 64 correction per batch"))
    print("LP5 frozen inputs",len(actual),"matched groups",dict(groups),"separate layouts",len(entries))

if __name__=="__main__":
    main()
