"""Run one native Org3B environment and one WSL learner over the JSON bridge."""
import json
import subprocess
import sys
from pathlib import Path
import time

from evaluate import available_mib, kit_memory, write
from layouts import OUT, ROOT, sample, np
from org_task import OrgNeedlePick
from needle_pick import open_app


def run(out):
    if not json.loads((ROOT/"reports/lp4/LP4_ORACLE_GATE.json").read_text())["release"]:
        raise RuntimeError("Oracle gate")
    begun=time.perf_counter()
    with (out/"learner.log").open("x") as log,(out/"steps.jsonl").open("x",buffering=1) as trace, (
            out/"resources.jsonl").open("x",buffering=1) as memory, (out/"grasp-events.jsonl").open("x",buffering=1) as events:
        seed=None
        env=OrgNeedlePick(lambda evt:write(events,dict(seed=seed,**evt)))
        cmd=["wsl.exe","-d","Ubuntu","--cd","/home/zwh/work/SurRoL-SR-VPPV/Isaac-Surgical-Research","--exec",
             "env","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=2","PYTHONDONTWRITEBYTECODE=1",
             "/home/zwh/miniconda3/envs/SurRoL/bin/python","-u","scripts/lp4/rl_worker.py",out.name]
        proc=None
        low=0
        count=0
        try:
            proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding="utf-8")
            for line in proc.stdout:
                if not line.startswith("@@"):
                    log.write(line)
                    continue
                kind,data=json.loads(line[2:])
                if kind=="reset":
                    seed=data
                    free=available_mib()
                    low=low+1 if free<1024 else 0
                    write(memory,dict(seed=seed,free_mib=free,warning=free<1536,elapsed_s=time.perf_counter()-begun,
                                      physics_steps=env.total_physical_steps,cpu_s=time.process_time(),**kit_memory()))
                    if low>=2:
                        raise MemoryError("Two low-memory episode boundaries")
                    xyz,yaw,goal=sample(seed)
                    pose=xyz+[0.,0.,float(np.sin(yaw/2)),float(np.cos(yaw/2))]
                    layout=dict(layout_id=f"org3b-rl-{seed}",source_pose_unsettled_m=pose,goal_m=goal)
                    obs,meta=env.reset(seed=seed,options={"layout":layout})
                    write(trace,dict(step=0,seed=seed,observation=obs,reset=meta))
                    result=obs
                elif kind=="step":
                    obs,r,t,tr,info=env.step(data)
                    count+=1
                    write(trace,dict(step=env.episode_step,seed=seed,observation=obs,action=data,reward=r,
                                     terminated=t,truncated=tr,**info))
                    result=[obs,r,t,tr]
                    if tr:
                        env.clear()
                elif kind=="done":
                    result=True
                else:
                    raise ValueError(kind)
                write(proc.stdin,result)
                proc.stdin.flush()
            if proc.wait()!=0 or count!=1000 or not (out/"integrity.json").exists():
                raise RuntimeError("Learner exited without full expected evidence")
            (out/"summary.json").write_text(json.dumps(dict(steps=count,physical_steps=env.total_physical_steps,
                elapsed_s=time.perf_counter()-begun)))
        finally:
            if proc is not None:
                proc.stdin.close()
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
            env.close()

if __name__=="__main__":
    destination=Path(sys.argv[1])
    del sys.argv[1:]
    app=open_app()
    try:
        run(destination)
    finally:
        app.close()
