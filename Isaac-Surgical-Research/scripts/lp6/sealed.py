"""Enroll original sealed layouts and execute one resumable native batch."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from freeze_history import ROOT, REPO, OUT, sha, dump

SOURCE = REPO / "3D-Final-Evaluation"
PLAN = OUT / "sealed-plan.json"
LOCK = OUT / "sealed-execution-freeze.json"
MODELS = dict(M0=ROOT/"runs/lp4/portable/trained.npz", M1=ROOT/"runs/lp5/models/M1.npz")
EPISODES = OUT/"org-episodes"

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def prepare():
    base = read(OUT/"historical-freeze.json")
    paths = [Path(__file__).resolve(), ROOT/"scripts/lp6/run_sealed.ps1", ROOT/"configs/lp6/core-protocol.json", *MODELS.values()]
    lock = dict(historical=sha(OUT/"historical-freeze.json"),
                files={str(p.relative_to(ROOT)):sha(p) for p in paths})
    if LOCK.exists():
        assert read(LOCK)==lock
    else:
        assert not PLAN.exists()
        for p in paths[2:]:
            assert base["sha256"][str(p.relative_to(REPO))]==sha(p)
        dump(LOCK,lock)
    if PLAN.exists():
        return
    manifest=SOURCE/"TEST_LAYOUT_MANIFEST.json"
    source_models=read(SOURCE/"MODEL_FREEZE_MANIFEST.json")
    assert sha(manifest)==source_models["layout_manifest_sha256"]
    data=read(manifest)
    seeds=data["seeds"]
    assert len(seeds)==len(set(seeds))==len(data["layouts"])==100
    development=read(REPO/"3C-RandomLayout-Extension/configs/development_layouts.json")
    sealed_signatures={row["signature"] for row in data["layouts"].values()}
    assert len(sealed_signatures)==100
    for group in development.values():
        assert set(map(str,seeds)).isdisjoint(group)
        assert sealed_signatures.isdisjoint(row["signature"] for row in group.values())
    target_old=read(ROOT/"runs/lp5/split-audit.json")["rows"]
    assert set(seeds).isdisjoint(row["seed"] for row in target_old)
    sys.path.insert(0,str(ROOT/"scripts/lp4"))
    from layouts import sample
    def geometry(seed):
        pos,yaw,goal=sample(seed)
        return pos+[0.,0.,math.sin(yaw/2),math.cos(yaw/2)]+goal
    target_geometries={tuple(round(float(v),6) for v in geometry(x["seed"])) for x in target_old}
    geometries={tuple(round(float(v),6) for v in geometry(seed)) for seed in seeds}
    assert len(geometries)==100 and geometries.isdisjoint(target_geometries)
    entries=[]
    for seed in seeds[:30]:
        pos,yaw,goal=sample(seed)
        archived=data["layouts"][str(seed)]
        entries.append(dict(seed=seed,layout_id=f"org3b-{seed}",
           source_pose_unsettled_m=pos+[0.,0.,math.sin(yaw/2),math.cos(yaw/2)],goal_m=goal,
           category="negative-outer" if yaw < -math.pi/6 else "positive-outer" if yaw > math.pi/6 else "central",
           source_layout=archived))
    dump(PLAN,dict(layouts=entries,policy_order=list(MODELS),original_count=100,layout_sha=sha(manifest),
         execution_sha=sha(LOCK),target_split_n=len(target_old),
         source_disjoint_counts={key:len(group) for key,group in development.items()}))
    print("Registered first 30 original layouts")

def batch(folder):
    sys.path.insert(0,str(ROOT/"scripts/lp4"))
    from evaluate import OrgNeedlePick, actor_at, available_mib, episode, kit_memory, open_app, write
    lock=read(LOCK)
    assert all(sha(ROOT/f)==digest for f,digest in lock["files"].items())
    plan=read(PLAN)
    assert sha(LOCK)==plan["execution_sha"]
    EPISODES.mkdir(exist_ok=True)
    pending=[]
    for layout in plan["layouts"]:
        team=[(layout,p) for p in plan["policy_order"] if not result_path(layout,p).exists()]
        if team:
            pending.append(team)
        if len(pending)==5:
            break
    if not pending:
        return
    app=open_app()
    try:
        with (folder/"resources.jsonl").open("a",buffering=1) as resources, (folder/"completed.jsonl").open("a",buffering=1) as completed:
            events=[]
            env=OrgNeedlePick(events.append)
            low=0
            started=time.perf_counter()
            try:
                for layout, policy in [job for team in pending for job in team]:
                    free=available_mib()
                    write(resources,dict(seed=layout["seed"],policy=policy,free_mib=free,
                         warning=free<1536,elapsed_s=time.perf_counter()-started,**kit_memory()))
                    low=low+1 if free<1024 else 0
                    if low>=2:
                        raise SystemExit(75)
                    key=f"{policy}:{layout['layout_id']}"
                    events.clear()
                    actor=actor_at(MODELS[policy])
                    obs,reset=env.reset(seed=layout["seed"],options={"layout":layout})
                    step_path=folder/f"{policy}-{layout['seed']}.jsonl"
                    with step_path.open("x",buffering=1) as trace:
                        write(trace,dict(key=key,step=0,observation=obs,reset=reset))
                        result=episode(env,obs,actor,layout,key,trace)
                    del actor
                    with step_path.open() as trace:
                        first=next((r["step"] for r in (json.loads(line) for line in trace) if r.get("jaw_closed")),None)
                    dest=result_path(layout,policy)
                    staged=dest.with_suffix(".pending")
                    with staged.open("w") as stream:
                        write(stream,dict(policy=policy, first_close=first, average_reward=result["return_sum"]/50,
                             steps=str(step_path.relative_to(ROOT)),events=events,**result))
                    staged.replace(dest)
                    write(completed,dict(policy=policy,seed=layout["seed"]))
                    env.clear()
            finally:
                env.close()
    finally:
        app.close()

def result_path(layout,policy):
    return EPISODES/f"{policy}-{layout['seed']}.json"

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",nargs="?",type=Path)
    arg=parser.parse_args()
    batch(arg.folder) if arg.folder else prepare()
