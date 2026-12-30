"""Audit native traces, contact lifecycle, and LP4 artifact hashes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from analyze import OUT, ROOT, raw, read, save
import numpy as np

rechecked={}
noted=[]
for folder in (OUT/"pilot",OUT/"development",*sorted(OUT.glob("development-resume-*")),OUT/"mechanism",OUT/"mechanism-loss",OUT/"mechanism-other",
              OUT/"policies",OUT/"demonstrations",OUT/"bc-evaluation",OUT/"correction",OUT/"correction-evaluation",OUT/"rl-evaluation"):
    episodes=raw(folder/"episodes.jsonl")
    if not episodes:
        continue
    steps={}
    for r in raw(folder/"steps.jsonl"):
        steps.setdefault(r["key"],[]).append(r)
    frame_counts=Counter()
    for result in episodes:
        key=f"{result['policy']}:{result['layout']}"
        rr=steps[key]
        assert [r["step"] for r in rr]==list(range(51)) and not rr[0]["reset"]["constraint"]
        init=rr[0]["reset"]["frame"]
        for i,r in enumerate(rr[1:],1):
            assert r["frame"]==init+48*i and r["truncated"]==(i==50) and not r["terminated"]
            obs=r["observation"]
            assert len(obs["observation"])==19 and len(obs["desired_goal"])==len(obs["achieved_goal"])==3
            assert len(r["action"])==5 and max(map(abs,r["action"]))<=1.000001
            marker,goal=(np.asarray(obs[k]) for k in ("achieved_goal","desired_goal"))
            assert r["reward"]==(0 if np.linalg.norm(marker-goal)<.025 else -1)
            if r["grasp_constraint_exists"]:
                assert r["left_contact"] and r["right_contact"] and r["jaw_closed"]
            if i==50:
                assert r["terminal_observation"]==obs
        assert result["full"]==(all(r["stable_step"] for r in rr[-5:]) and rr[-1]["ever_grasp"] and rr[-1]["ever_lift"])
        for event in raw(folder/"grasp-events.jsonl"):
            if event["key"]!=key:
                continue
            frame_counts[event["event"]]+=1
            if event["event"]=="joint_authored":
                assert event["touches"]==[True,True] and event["needle"]=="/World/Needle"
                frame=next(r for r in rr[1:] if r["frame"]==event["frame"])
                if frame["lift_m"]<=.005:
                    frame_counts["created_before_lift_threshold"]+=1
            elif event["event"]=="joint_removed":
                frame_counts["release_"+event["reason"]]+=1
                if event["reason"]=="lost_bilateral":
                    frame=next(r for r in rr[1:] if r["frame"]==event["frame"])
                    assert frame["jaw_closed"] and not frame["same_object_contact"] and not frame["grasp_constraint_exists"]
                    if frame["left_contact"]!=frame["right_contact"]:
                        frame_counts["release_with_exactly_one_finger"]+=1
    rechecked[folder.name]=dict(episodes=len(episodes),steps=50*len(episodes),events=frame_counts)
rl=read(OUT/"rl/integrity.json",{})
if rl:
    traj={}
    for row in raw(OUT/"rl/steps.jsonl"):
        traj.setdefault(row["seed"],[]).append(row)
    assert len(traj)==rl["episodes"]==20
    assert sum(len(rows)-1 for rows in traj.values())==rl["env_steps"]==1000
    for rows in traj.values():
        assert [r["step"] for r in rows]==list(range(51))
        assert all(r["frame"]==rows[0]["reset"]["frame"]+48*r["step"] for r in rows[1:])
        for r in rows[1:]:
            assert r["reward"]==(0 if np.linalg.norm(np.subtract(r["observation"]["achieved_goal"],
                                                         r["observation"]["desired_goal"]))<.025 else -1)
    updates=raw(OUT/"rl/learner-updates.jsonl")
    assert rl["optimizer_steps"]==dict(actor=64,critic=64)==updates[-1]["counters"]
    assert len(updates)==64 and sum(row["sampler"]["relabeled"] for row in updates)>0
    rechecked["rl"]=dict(episodes=20,steps=1000,optimizer_steps=rl["optimizer_steps"],
                         her_relabeled=sum(row["sampler"]["relabeled"] for row in updates))
catalog={}
for name in ("reports","runs","scripts","configs","figures","videos"):
    for p in sorted((ROOT/name/"lp4").rglob("*")):
        if not p.is_file() or p.name in ("delivery-sha256.json","raw-verification.json") or "__pycache__" in p.parts:
            continue
        with p.open("rb") as stream:
            catalog[p.relative_to(ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=sha256(stream.read()).hexdigest())
save(OUT/"raw-verification.json",rechecked)
save(OUT/"delivery-sha256.json",catalog)
print(f"{len(catalog)} files, {sum(r['steps'] for r in rechecked.values())} verified raw steps")
