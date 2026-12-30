"""Windows Kit process for LP2's WSL learner."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lp1"))
from needle_pick import NeedlePick, np, open_app


def run(out,args):
    clock=time.perf_counter()
    def log_event(row):
        with (out/"grasp_events.jsonl").open("a") as stream:
            stream.write(json.dumps(row)+"\n")
    env=NeedlePick(log_event)
    cmd=["wsl.exe","-d","Ubuntu","--cd","/home/zwh/work/SurRoL-SR-VPPV/Isaac-Surgical-Research","--exec",
         "env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","PYTHONDONTWRITEBYTECODE=1",
         "/home/zwh/miniconda3/envs/SurRoL/bin/python","-u","scripts/lp2/ddpgbc_worker.py",out.name,*args]
    try:
        with (out/"learner.log").open("w") as log,(out/"task_metrics.jsonl").open("x",buffering=1) as steps,              (out/"memory.jsonl").open("x",buffering=1) as resources:
            def record(stage):
                mem=(ctypes.c_uint64*8)()
                mem[0]=64
                if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                    raise OSError("GlobalMemoryStatusEx")
                free=mem[2]/1048576
                resources.write(json.dumps(dict(stage=stage,windows_available_mib=free,
                    tick=env.total_physical_steps,wall_s=time.perf_counter()-clock,kit_cpu_s=time.process_time(),
                    warning=free<1536))+"\n")
                return free
            record("kit_only")
            proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,
                                  text=True,encoding="utf-8")
            count=0
            low=0
            try:
                for line in proc.stdout:
                    if not line.startswith("@@"):
                        log.write(line)
                        continue
                    op,value=json.loads(line[2:])
                    if op=="reset":
                        free=record("kit_learner_episode_start")
                        low=low+1 if free<1024 else 0
                        if low>=2:
                            raise MemoryError("Resource pause at episode boundary, checkpoint retained")
                        obs,_=env.reset(seed=value)
                        answer={k:v.tolist() for k,v in obs.items()}
                    elif op=="step":
                        obs,r,t,tr,info=env.step(np.array(value))
                        count+=1
                        info.pop("terminal_observation",None)
                        steps.write(json.dumps(dict(env_step=count,**info))+"\n")
                        if tr:
                            record("kit_learner_episode_end")
                        answer=[{k:v.tolist() for k,v in obs.items()},r,t,tr]
                    elif op=="done":
                        record("updates_complete")
                        answer=True
                    else:
                        raise ValueError(op)
                    proc.stdin.write(json.dumps(answer,allow_nan=False)+"\n")
                    proc.stdin.flush()
                if proc.wait()!=0 or not (out/"integrity.json").exists():
                    raise RuntimeError("Learner failed")
            finally:
                proc.stdin.close()
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
    finally:
        env.close()


if __name__=="__main__":
    out=Path(sys.argv[1])
    args=sys.argv[2:]
    del sys.argv[1:]
    app=open_app()
    try:
        run(out,args)
    finally:
        app.close()

