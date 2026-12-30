"""Frozen Isaac Reach and fixed Pick perturbation evaluation."""
import json
import sys
from pathlib import Path
from freeze_history import ROOT, REPO, OUT, sha, dump
from sealed import read

PROTOCOL=OUT/"secondary-plan.json"
PICK={"Oracle":None,"72411":"runs/lp1/frozen-policies/ddpgbc_72411.npz",
      "72412":"runs/lp1/frozen-policies/ddpgbc_72412.npz","T1":"runs/lp2/t1-bc.npz","C4-hold":"runs/lp2/c4_hold.npz"}
REACH={"Oracle":None,"71254":"runs/lp6/reach-71254.npz","Isaac5000":"runs/lp6/reach-5000.npz"}

def prepare():
    import numpy as np
    from common import torch
    original=read(REPO/"1B-Final/evaluation/selection.json")["models"]["71254"]["selected"]
    files={}
    for name,path in (("71254",REPO/"1B-Final"/original["path"]),("5000",ROOT/"runs/local/rl-extended-01/step_005000.pt")):
        state=torch.load(str(path),map_location="cpu",weights_only=True)
        arrays={k:np.concatenate([state["normalizers"][part][k].numpy() for part in ("observation","goal")]) for k in ("mean","std")}
        arrays["limit"]=np.array(json.loads(state["config_json"])["agent"]["norm_clip"])
        for i in (0,2,4,6):
            for stat in ("weight","bias"):
                arrays[f"{stat}{i}"]=state["model"][f"actor.trunk.mlp.{i}.{stat}"].numpy()
        if "probe" in state and "probe_action" in state:
            raw=np.concatenate([state["probe"][key].numpy() for key in ("observation","desired_goal")])
            v=np.clip((raw-arrays["mean"])/arrays["std"],-arrays["limit"],arrays["limit"]).astype(np.float32)
            for i in (0,2,4,6):
                v=arrays[f"weight{i}"]@v+arrays[f"bias{i}"]
                if i!=6:v=np.maximum(v,0)
            assert np.max(abs(np.tanh(v)-state["probe_action"].numpy()))<=1e-5
        destination=OUT/f"reach-{name}.npz"
        np.savez(destination,**arrays)
        files[str(path.relative_to(REPO))]=sha(path)
    for path in list(PICK.values())+list(REACH.values())+["scripts/lp6/secondary.py","scripts/lp6/run_secondary.ps1"]:
        if path:
            files[str((ROOT/path).relative_to(REPO))]=sha(ROOT/path)
    dump(PROTOCOL,dict(sha=files,reach_seeds=list(range(752001,752011)),fixed_seeds=list(range(752101,752121)),
         reach_models=list(REACH),fixed_models=list(PICK),fixed_perturbation="LP2 two legal actuator steps",horizon=50))

def batch(folder):
    plan=read(PROTOCOL)
    assert all(sha(REPO/p)==v for p,v in plan["sha"].items())
    sys.path[:0]=[str(ROOT/"scripts"/x) for x in ("lp4","local")]
    from evaluate import available_mib,actor_at,kit_memory,np,write
    pending=[]
    for task in ("reach","fixed"):
        for seed in plan[task+"_seeds"]:
            for name in plan[task+"_models"]:
                result=OUT/"secondary-episodes"/f"{task}-{seed}-{name}.json"
                if not result.exists():
                    pending.append((task,seed,name,result))
        if pending:
            break
    if not pending:
        return
    task=pending[0][0]
    if task=="reach":
        from needle_reach import NeedleReach
        from physics_only import open_app
        factory=NeedleReach
        models=REACH
    else:
        from evaluate_lp2 import NeedlePick,open_app
        factory=lambda: NeedlePick(lambda row: None)
        models=PICK
    app=open_app()
    try:
        env=factory()
        try:
            low=0
            for task,seed,name,destination in pending[:10]:
                free=available_mib()
                with (folder/"resources.jsonl").open("a") as resource:
                    write(resource,dict(task=task,seed=seed,policy=name,free_mib=free,warning=free<1536,**kit_memory()))
                low=low+1 if free<1024 else 0
                if low>=2:
                    raise SystemExit(75)
                obs,meta=env.reset(seed=seed)
                if task=="fixed":
                    a=np.r_[np.random.RandomState(seed).uniform(-1,1,4)*np.array([.4,.4,.22,.15]),.5]
                    for _ in range(2):
                        obs,_,_,_,_=env.step(a)
                    env.episode_step=0
                    meta["prelude_actions"]=[a.tolist()]*2
                actor=actor_at(ROOT/models[name]) if models[name] else None
                trace=folder/f"{task}-{seed}-{name}.jsonl"
                steps=[]
                with trace.open("x",buffering=1) as stream:
                    write(stream,dict(step=0,observation=obs,reset=meta))
                    for step in range(1,51):
                        if actor:
                            a=actor(obs)
                            if name=="C4-hold":
                                a[4]=-.5 if a[4]<0 else .5
                        elif task=="fixed":
                            a=env.oracle(obs)
                        else:
                            d=(obs["desired_goal"]-obs["achieved_goal"])/.01
                            if np.linalg.norm(d)<1.5:d.fill(0)
                            a=np.r_[.3*d/max(1,np.abs(d).max()),0,0]
                        obs,reward,term,trunc,info=env.step(a)
                        assert not term and trunc==(step==50)
                        row=dict(step=step,observation=obs,action=a,reward=float(reward),**info)
                        write(stream,row)
                        steps.append(row)
                rewards=[r["reward"] for r in steps]
                result=dict(task=task,seed=seed,policy=name,ever=0 in rewards,final=rewards[-1]==0,
                    hold5=all(r==0 for r in rewards[-5:]),final_mm=float(200*np.linalg.norm(obs["desired_goal"]-obs["achieved_goal"])),
                    return_sum=sum(rewards),first_goal=next((i for i,r in enumerate(rewards,1) if r==0),None),
                    goal_m=obs["desired_goal"]/5,steps=trace.relative_to(ROOT).as_posix())
                if task=="fixed":
                    result["full"]=all(r["stable"] for r in steps[-5:])
                    env.clear()
                destination.parent.mkdir(exist_ok=True)
                temporary=destination.with_suffix(".pending")
                with temporary.open("w") as stream:
                    write(stream,result)
                temporary.replace(destination)
        finally:
            env.close()
    finally:
        app.close()

if __name__=="__main__":
    batch(Path(sys.argv[1])) if len(sys.argv)>1 else prepare()
