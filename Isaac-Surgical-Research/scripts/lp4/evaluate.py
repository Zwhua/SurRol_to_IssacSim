"""Evaluate source oracle and random controls on explicit source development layouts."""
import ctypes
import json
from pathlib import Path
import sys
import time

from layouts import CFG, OUT, ROOT
from org_task import OrgNeedlePick, np, Rotation
from needle_pick import open_app
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lp2"))
from evaluate_lp2 import actor_at, available_mib, run as fixed_run


def kit_memory():
    class Counters(ctypes.Structure):
        _fields_=[("cb",ctypes.c_ulong),("faults",ctypes.c_ulong)]+[
            (name,ctypes.c_size_t) for name in ("peak_working_set","working_set","peak_paged","paged",
                                                "peak_nonpaged","nonpaged","pagefile","peak_pagefile","private")]
    result=Counters()
    result.cb=ctypes.sizeof(result)
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    handle=ctypes.windll.kernel32.GetCurrentProcess()
    function=ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes=(ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong)
    if not function(handle,ctypes.byref(result),result.cb):
        return {}
    return dict(kit_working_set_mib=result.working_set/1048576,kit_private_mib=result.private/1048576)


def write(stream,row):
    stream.write(json.dumps(row,default=lambda v:v.tolist(),allow_nan=False)+"\n")


def episode(env,obs,policy,layout,tag,trace):
    rng=np.random.RandomState(layout["seed"]+9800)
    rows=[]
    for step in range(1,51):
        action=env.oracle(obs) if policy=="oracle" else rng.uniform(-1,1,5) if policy=="random" else policy(obs)
        teacher=None
        if isinstance(action,tuple):
            action,teacher,control=action
        nxt,r,term,trunc,info=env.step(action)
        assert term is False and trunc==(step==50) and r in (-1,0)
        assert np.isclose(env.compute_reward(nxt["achieved_goal"],nxt["desired_goal"]),r)
        row=dict(key=tag,step=step,action=action,observation=nxt,reward=r,terminated=term,truncated=trunc,**info)
        if teacher is not None:
            row.update(teacher_action=teacher,teacher_control=control)
        if trunc:
            row["complete_success"]=env.ever_grasp and env.ever_lift and all(r["stable_step"] for r in rows[-4:]+[row])
        write(trace,row)
        obs=nxt
        rows.append(row)
    flags={k:any(r[k] for r in rows) for k in ("approach","aligned","jaw_closed","same_object_contact","ever_grasp","ever_lift","is_success")}
    hold5=all(r["stable_step"] for r in rows[-5:])
    return dict(**flags,layout=layout["layout_id"],category=layout["category"],seed=layout["seed"],
                hold5=hold5,final=rows[-1]["is_success"],full=hold5 and flags["ever_grasp"] and flags["ever_lift"],
                ever_single=any(r["left_contact"]!=r["right_contact"] for r in rows),
                releases=sum(r["constraint_released"] for r in rows),
                first_grasp=next((r["step"] for r in rows if r["grasp_constraint_exists"]),None),
                first_goal=next((r["step"] for r in rows if r["is_success"]),None),
                final_mm=float(200*np.linalg.norm(obs["achieved_goal"]-obs["desired_goal"])),
                return_sum=sum(r["reward"] for r in rows))


def run(out, mode):
    resume=mode.endswith("-resume")
    mode=mode[:-len("-resume")] if resume else mode
    layouts=json.loads((OUT/"source-layouts.json").read_text())
    repeats=[r for r in layouts if r["seed"] in CFG["repeat_seeds"]]
    if mode=="pilot":
        jobs=[("oracle",r) for r in repeats]
    elif mode=="development":
        jobs=[(key,r) for key in ("oracle","random") for r in layouts]
        jobs.extend(("oracle_repeat",r) for r in repeats)
    elif mode=="mechanism-other":
        jobs=[("closed_on_tray",r) for r in repeats]
    elif mode=="mechanism-loss":
        jobs=[("one_finger_after_grasp",r) for r in repeats]
    elif mode=="mechanism":
        jobs=[("open_after_grasp",r) for r in repeats]
    elif mode=="demonstrations":
        gate=json.loads((ROOT/"reports/lp4/LP4_ORACLE_GATE.json").read_text())
        if not gate["release"]:
            raise RuntimeError("Oracle release gate")
        layouts=json.loads((OUT/"demo-layouts.json").read_text())
        jobs=[("demo",r) for r in layouts]
    elif mode=="rl-evaluation":
        jobs=[("ddpg_her",r) for r in repeats]
    elif mode in ("correction","correction-evaluation"):
        plan=json.loads((OUT/"correction-plan.json").read_text())
        if mode=="correction":
            jobs=[("correction_teacher",r) for r in plan["layouts"]]
        else:
            jobs=[("bc_corrected",r) for r in layouts]
    elif mode=="bc-evaluation":
        jobs=[(kind,r) for kind in ("bc_continuous","bc_classifier") for r in layouts]
    elif mode=="policies":
        gate=json.loads((ROOT/"reports/lp4/LP4_ORACLE_GATE.json").read_text())
        if not gate["release"]:
            raise RuntimeError("Oracle release gate")
        names=sorted((OUT/"portable").glob("*.npz"))
        jobs=[(f"historical_{name.stem}",r) for name in names for r in layouts]
        jobs.extend((f"fixed_{tag}",r) for tag in ("T0","T1","C4-hold") for r in repeats)
    else:
        raise ValueError(mode)
    prior=[]
    if resume:
        for folder in [OUT/mode,*sorted(OUT.glob(f"{mode}-resume-*"))]:
            path=folder/"episodes.jsonl"
            if path.is_file() and folder != out:
                with path.open() as stream:
                    prior.extend(map(json.loads,stream))
        done={(r["policy"],r["layout"]) for r in prior}
        jobs=[(kind,r) for kind,r in jobs if (kind,r["layout_id"]) not in done]
    completed_demos=sum(r["full"] for r in prior) if mode=="demonstrations" else 0
    if mode=="demonstrations" and completed_demos>=30:
        jobs=[]
    low=0
    start=time.perf_counter()
    current={}
    outputs=[]
    loaded_name=None
    loaded_model=None
    with (out/"steps.jsonl").open("x",buffering=1) as trace, (out/"resources.jsonl").open("x",buffering=1) as resources, (
            out/"grasp-events.jsonl").open("x",buffering=1) as events, (out/"episodes.jsonl").open("x",buffering=1) as episodes:
        env=OrgNeedlePick(lambda evt:write(events,{**current,**evt}))
        servo_original=env.servo
        try:
            for kind,layout in jobs:
                key=f"{kind}:{layout['layout_id']}"
                mem=available_mib()
                low=low+1 if mem<1024 else 0
                write(resources,dict(key=key,free_mib=mem,warning=mem<1536,
                    elapsed_s=time.perf_counter()-start,cpu_s=time.process_time(),physics_steps=env.total_physical_steps,**kit_memory()))
                if low>=2:
                    raise MemoryError("Two consecutive episode starts below 1 GiB")
                current.update(key=key,seed=layout["seed"])
                env.servo=servo_original
                obs, reset=env.reset(seed=layout["seed"],options={"layout":layout})
                write(trace,dict(key=key,step=0,observation=obs,reset=reset))
                policy="oracle" if kind in ("oracle_repeat","demo") else kind
                if kind.startswith("historical_"):
                    path=OUT/"portable"/(kind[len("historical_"):]+".npz")
                elif kind=="ddpg_her":
                    path=OUT/"rl"/"actor.npz"
                elif kind=="bc_corrected":
                    path=OUT/"bc"/"correction.npz"
                elif kind.startswith("bc_"):
                    path=OUT/"bc"/f"{kind}.npz"
                elif kind.startswith("fixed_"):
                    path={"fixed_T0":ROOT/"runs/lp1/frozen-policies/ddpgbc_72411.npz",
                          "fixed_T1":ROOT/"runs/lp2/t1-bc.npz",
                          "fixed_C4-hold":ROOT/"runs/lp2/c4_hold.npz"}[kind]
                else:
                    path=None
                if path is not None:
                    if kind!=loaded_name:
                        loaded_name,loaded_model=kind,actor_at(path)
                    policy=loaded_model
                    if kind in ("fixed_C4-hold","bc_classifier") or (kind=="bc_corrected" and plan["base_policy"]=="bc_classifier"):
                        def policy(obs):
                            action=loaded_model(obs)
                            action[4]=-.5 if action[4]<0 else .5
                            return action
                if kind=="correction_teacher":
                    if kind!=loaded_name:
                        loaded_name=kind
                        loaded_model=actor_at(OUT/"bc"/(plan["base_policy"]+".npz"))
                    def policy(obs):
                        teacher=env.oracle(obs)
                        take=env.episode_step>=plan["takeover_after"]
                        if take:
                            return teacher,teacher,True
                        value=loaded_model(obs)
                        if plan["base_policy"]=="bc_classifier":
                            value[4]=-.5 if value[4]<0 else .5
                        return value,teacher,False
                if kind=="one_finger_after_grasp":
                    def decontact(xyz,rot,jaw):
                        servo_original(xyz,rot,jaw)
                        if env.ever_grasp:
                            # Isolated diagnostics only: keep the commanded jaw
                            # closed while opening one real joint through its drive.
                            env.q_target[0,env.jaws[0]]=-np.deg2rad(20)
                            env.robot.set_dof_position_targets(np.clip(env.q_target,*env.limits.T),env.ix)
                    env.servo=decontact
                    def policy(obs):
                        return np.array([0.,0.,0.,0.,-.5]) if env.ever_grasp else env.oracle(obs)
                if kind=="closed_on_tray":
                    def policy(obs):
                        return np.array([0.,0.,-1.,0.,-.5 if env.episode_step>=8 else .5])
                if kind=="open_after_grasp":
                    def policy(obs):
                        if env.ever_grasp and env.grasp.exists:
                            return np.array([0.,0.,0.,0.,.5])
                        if env.ever_grasp:
                            return np.array([0.,0.,0.,0.,.5])
                        return env.oracle(obs)
                result=episode(env,obs,policy,layout,key,trace)
                outputs.append(dict(policy=kind,**result))
                write(episodes,outputs[-1])
                env.clear()
                if mode=="demonstrations" and completed_demos+sum(r["full"] for r in outputs)>=30:
                    break
            (out/"summary.json").write_text(json.dumps(dict(episodes=len(outputs),physics_steps=env.total_physical_steps,
                elapsed_s=time.perf_counter()-start),indent=2))
        finally:
            env.close()


if __name__=="__main__":
    destination,mode=sys.argv[1:]
    del sys.argv[1:]
    app=open_app()
    try:
        if mode=="fixed":
            fixed_run(Path(destination),"T0", actor_at(ROOT/"runs/lp1/frozen-policies/ddpgbc_72411.npz"),3)
        else:
            run(Path(destination),mode)
    finally:
        app.close()
