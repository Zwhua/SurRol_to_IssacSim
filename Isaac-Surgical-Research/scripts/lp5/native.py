"""Run frozen actors and bounded data collection on the LP4 PhysX task."""
import sys
import time
from common5 import *
from evaluate import OrgNeedlePick, actor_at, available_mib, episode, kit_memory, open_app, write

def jobs(mode):
    dev=read(OLD/"source-layouts.json")
    if mode=="phase1":
        return ([("M0",r) for r in dev[::7]][:3]+[("M1",r) for r in dev]+
            [("openloop",r) for r in dev if r["seed"] in {a["seed"] for a in read(OUT/"cross-engine.json")["rows"] if a["group"] in ("G10","G01")}]+
            [(name,training_layout(seed)) for name,lower,upper in (("correction",*CFG["correction_seeds"]),("anchor",741510,741522),("demo",*CFG["demo_seeds"])) for seed in range(lower,upper)])
    if mode=="phase2":
        return [(name,r) for name in read(OUT/"phase2-models.json") for r in dev]
    if mode=="sealed":
        frozen=read(OUT/"sealed-freeze.json")
        for file,digest in frozen["sha256"].items():
            assert sha(ROOT/file)==digest
        return [(name,r) for name in frozen["policies"] for r in read(OUT/"exploratory-sealed-layouts.json")]
    raise ValueError(mode)

def run(out,mode):
    ordered=jobs(mode)
    prior=[]
    for d in OUT.glob(mode+"-*"):
        if d!=out and (d/"episodes.jsonl").exists():
            prior.extend(rows(d/"episodes.jsonl"))
    completed={(r["policy"],r["layout"]) for r in prior}
    demo_count=sum(r["full"] for r in prior if r["policy"]=="demo")
    actor0=actor_at(OLD/"portable/trained.npz")
    cross={r["layout"]:r for r in read(OUT/"cross-engine.json")["rows"]}
    app=open_app()
    try:
        with (out/"steps.jsonl").open("x",buffering=1) as trace,(out/"episodes.jsonl").open("x",buffering=1) as ep,(
                out/"grasp-events.jsonl").open("x",buffering=1) as events,(out/"resources.jsonl").open("x",buffering=1) as res:
            ctx={}
            env=OrgNeedlePick(lambda row:write(events,{**ctx,**row}))
            low=0
            start=time.perf_counter()
            n=0
            last=None
            loaded=None
            try:
                for name,layout in ordered:
                    if (name,layout["layout_id"]) in completed or name=="demo" and demo_count>=30:
                        continue
                    key=name+":"+layout["layout_id"]
                    mem=available_mib()
                    write(res,dict(key=key,free_mib=mem,warning=mem<1536,elapsed_s=time.perf_counter()-start,
                                  cpu_s=time.process_time(),physics_steps=env.total_physical_steps,**kit_memory()))
                    low=low+1 if mem<1024 else 0
                    if low>=2:
                        raise MemoryError("Two episode boundaries below 1 GiB")
                    ctx.update(key=key,seed=layout["seed"])
                    obs,meta=env.reset(seed=layout["seed"],options={"layout":layout})
                    write(trace,dict(key=key,step=0,observation=obs,reset=meta))
                    if name in ("M0","anchor"):
                        policy=actor0
                    elif name in ("demo","Oracle"):
                        policy="oracle"
                    elif name=="openloop":
                        policy=lambda obs:np.array(cross[layout["layout_id"]]["bullet_actions"][env.episode_step])
                    elif name=="correction":
                        takeover=False
                        def policy(obs):
                            nonlocal takeover
                            if env.episode_step>=12 and not env.grasp.exists:
                                takeover=True
                            teacher=env.oracle(obs)
                            return (teacher if takeover else actor0(obs),teacher,takeover)
                    else:
                        if last!=name:
                            action=actor_at(OUT/"models"/(name+".npz"))
                            if name=="M5":
                                movement=actor_at(OLD/"bc/bc_continuous.npz")
                                def loaded(obs):
                                    u=movement(obs)
                                    u[4]=-.5 if action(obs)[4]<0 else .5
                                    return u
                            else:
                                loaded=action
                            last=name
                        policy=loaded
                    result=episode(env,obs,policy,layout,key,trace)
                    write(ep,dict(policy=name,**result))
                    demo_count+=bool(name=="demo" and result["full"])
                    n+=1
                    env.clear()
                save(out/"summary.json",dict(episodes=n,physical_steps=env.total_physical_steps,elapsed_s=time.perf_counter()-start))
            finally:
                env.close()
    finally:
        app.close()

if __name__=="__main__":
    path,mode=sys.argv[1:]
    del sys.argv[1:]
    run(Path(path),mode)
