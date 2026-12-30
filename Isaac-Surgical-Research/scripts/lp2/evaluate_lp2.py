"""Sequential fixed-layout evaluation and labeled intervention in native Isaac Kit."""
import ctypes
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lp1"))
from needle_pick import NeedlePick,np,open_app


def available_mib():
    mem=(ctypes.c_uint64*8)()
    mem[0]=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        raise OSError("GlobalMemoryStatusEx")
    return mem[2]/1048576


def actor_at(path):
    with np.load(path) as source:
        actor={k:source[k] for k in source.files}
    def act(obs):
        vec=np.r_[obs["observation"],obs["desired_goal"]]
        v=np.clip((vec-actor["mean"])/actor["std"],-actor["limit"],actor["limit"]).astype(np.float32)
        for i in (0,2,4,6):
            v=actor[f"weight{i}"]@v+actor[f"bias{i}"]
            if i!=6:
                v=np.maximum(v,0)
        return np.tanh(v)
    return act


def run(out, mode, actor, count):
    summaries=[]
    perturbed=mode.endswith("_perturbed")
    free_low=0
    clock=time.perf_counter()
    with (out/"steps.jsonl").open("x",buffering=1) as trace,(out/"grasp_events.jsonl").open("x",buffering=1) as events:
        def write(stream,row):
            stream.write(json.dumps(row,default=lambda v:v.tolist(),allow_nan=False)+"\n")
        env=NeedlePick(lambda row:write(events,dict(seed=seed,**row)))
        try:
            for index in range(count):
                seed=(622601 if mode=="oracle_hold_recovery" else 622501 if mode=="oracle_switch_recovery" else 622401 if perturbed else 621101)+index
                mem=available_mib()
                free_low=free_low+1 if mem<1024 else 0
                row=dict(seed=seed,free_mib=mem,warning=mem<1536,cpu_s=time.process_time(),
                         wall_s=time.perf_counter()-clock,physics_steps=env.total_physical_steps)
                with (out/"resources.jsonl").open("a") as stream:
                    write(stream,row)
                if free_low>=2:
                    raise MemoryError("Two consecutive episode boundaries below one GiB")
                obs,reset=env.reset(seed=seed)
                if perturbed:
                    rng=np.random.RandomState(seed)
                    # Legal actuator perturbation before evaluating Oracle, physically advanced with no teleport.
                    perturb=rng.uniform(-1,1,size=4)*np.array([.4,.4,.22,.15])
                    action=np.r_[perturb,.5]
                    for _ in range(2):
                        obs,_,_,_,_=env.step(action)
                    env.episode_step=0
                    reset["prelude_actions"]=[action.tolist()]*2
                write(trace,dict(seed=seed,step=0,observation=obs,reset=reset))
                steps=[]
                intervention_step=None
                perturbed_for_switch=False
                hold_handoff=False
                for step in range(1,51):
                    teacher_active=False
                    if mode=="oracle_hold_recovery":
                        takeover_step=34+index%6*2
                        distance=np.linalg.norm(obs["achieved_goal"]-obs["desired_goal"])/5
                        if step>=takeover_step and env.grasp.exists and distance<0.010 and not hold_handoff:
                            env.waypoints[:3]=[None,None,None]
                            hold_handoff=True
                        teacher_active=hold_handoff
                    perturbation=False
                    if mode=="oracle_switch_recovery" and not perturbed_for_switch and env.waypoints[1] is None and env.waypoints[2] is not None:
                        # Preserve the historical Oracle phase transition. Perturb through physical control once before closure.
                        sign=-1 if index%2 else 1
                        amount=(0.035,0.055,0.075,0.095)[index%4]
                        base=np.array([sign*0.02,sign*0.015,amount,0,.5])
                        perturbation=True
                        perturbed_for_switch=True
                    else:
                        base=env.oracle(obs) if (teacher_active or mode in ("oracle_perturbed","oracle_switch_recovery")) else actor(obs)
                    action=base.copy()
                    if mode in ("c4_classifier","c4_hold","oracle_hold_recovery"):
                        action[4]=-.5 if base[4]<0 else .5
                    intervene=False
                    if mode.startswith("hybrid"):
                        eef=obs["observation"][:3]/5
                        dist=np.linalg.norm(eef-env.reference_grasp)
                        yaw=obs["observation"][5]-env.reference_yaw
                        aligned=min(abs((yaw+i+np.pi)%(2*np.pi)-np.pi) for i in (0,np.pi))<=np.pi/12
                        if intervention_step is None and dist<=.001 and aligned:
                            intervention_step=step
                        if intervention_step is not None and step-intervention_step < (1 if mode=="hybrid_once" else 8):
                            intervene=True
                            action[4]=-.5
                    obs,r,t,tr,info=env.step(action)
                    assert not t and tr==(step==50)
                    row=dict(seed=seed,step=step,observation=obs,action=action.tolist(),raw_action=base.tolist(),
                             modified_jaw=intervene,teacher_action=(teacher_active or mode in ("oracle_perturbed","oracle_switch_recovery")),perturbation_action=perturbation,reward=r,terminated=t,truncated=tr,**info)
                    write(trace,row)
                    steps.append(row)
                keys=("approach","aligned","closed","grasp_constraint_exists","needle_lifted","is_success")
                distances=[200*np.linalg.norm(r["observation"]["achieved_goal"]-r["observation"]["desired_goal"]) for r in steps]
                summaries.append(dict(seed=seed,policy=mode,intervention_step=intervention_step,
                    full=all(r["stable"] for r in steps[-5:]),final=steps[-1]["is_success"],
                    hold5=all(r["is_success"] for r in steps[-5:]),ever_both=any(all(r["contacts"]) for r in steps),
                    final_mm=float(distances[-1]),return_sum=sum(r["reward"] for r in steps),
                    first_goal=next((r["step"] for r in steps if r["is_success"]),None),
                    first_constraint=next((r["step"] for r in steps if r["grasp_constraint_exists"]),None),
                    **{"ever_"+key:any(r[key] for r in steps) for key in keys}))
                (out/"episodes.json").write_text(json.dumps(summaries,indent=2))
                env.clear()
            (out/"summary.json").write_text(json.dumps(dict(episodes=count,physical_steps=env.total_physical_steps,
                elapsed_s=time.perf_counter()-clock,mode=mode),indent=2))
        finally:
            env.close()


if __name__=="__main__":
    dst,mode,model,count=sys.argv[1:]
    del sys.argv[1:]
    app=open_app()
    try:
        run(Path(dst),mode, None if model=="none" else actor_at(model), int(count))
    finally:
        app.close()






