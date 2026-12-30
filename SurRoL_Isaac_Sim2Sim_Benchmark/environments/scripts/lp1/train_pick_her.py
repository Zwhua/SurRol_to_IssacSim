"""Serve live Isaac transitions to the unmodified historical learning modules in WSL."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from needle_pick import NeedlePick, open_app
from physics_only import PROJECT


def run(out, mode, extra):
    import numpy as np
    def log_event(row):
        with (out/"grasp_events.jsonl").open("a") as stream:
            stream.write(json.dumps(row)+"\n")
    env = NeedlePick(log_event)
    root_linux = subprocess.check_output(["wsl.exe","-d","Ubuntu","--","wslpath","-u",str(PROJECT)],text=True).strip()
    if root_linux.startswith("//") or not root_linux.startswith("/home/"):
        root_linux = "/home/zwh/work/SurRoL-SR-VPPV/Isaac-Surgical-Research"
    cmd = ["wsl.exe","-d","Ubuntu","--cd",root_linux,"--exec","env","PYTHONDONTWRITEBYTECODE=1",
           "OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","/home/zwh/miniconda3/envs/SurRoL/bin/python",
           "-u","scripts/lp1/learner_pick.py",out.name,mode,*extra]
    try:
        with (out/"learner.log").open("w") as log, (out/"resources.csv").open("x",newline="") as rf, (out/"task_metrics.jsonl").open("x",buffering=1) as metrics:
            proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding="utf-8")
            writer=csv.writer(rf)
            writer.writerow(["elapsed_s","env_steps","physics_steps","gpu_used_MiB","gpu_util_percent","host_free_MiB","sim_process_cpu_s"])
            start=time.perf_counter()
            count=0
            low_memory_samples=0
            try:
                for line in proc.stdout:
                    if not line.startswith("@@"):
                        log.write(line)
                        continue
                    op,value=json.loads(line[2:])
                    if op=="reset":
                        obs,_=env.reset(seed=value)
                        ans={k:v.tolist() for k,v in obs.items()}
                    elif op=="step":
                        obs,r,term,trunc,info=env.step(np.array(value))
                        info.pop("terminal_observation", None)
                        metrics.write(json.dumps(info)+"\n")
                        ans=[{k:v.tolist() for k,v in obs.items()},r,term,trunc]
                        count+=1
                    elif op=="done":
                        ans=True
                    else:
                        raise ValueError(op)
                    if op=="reset" or (op=="step" and count%50==0):
                        import ctypes
                        mem=(ctypes.c_uint64*8)()
                        mem[0]=64
                        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                            raise OSError("GlobalMemoryStatusEx failed")
                        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip().split(",")
                        writer.writerow([time.perf_counter()-start,count,env.total_physical_steps,*gpu,mem[2]/1048576,time.process_time()])
                        rf.flush()
                        low_memory_samples = low_memory_samples + 1 if mem[2] < 1073741824 else 0
                        if mode=="ddpgbc" and op=="reset" and low_memory_samples>=2:
                            (out/"memory_pause.json").write_text(json.dumps(dict(env_steps=count,
                                host_free_bytes=mem[2],reason="two samples below 1 GiB"),indent=2))
                            raise MemoryError("Resource pause before starting the next episode")
                    proc.stdin.write(json.dumps(ans,allow_nan=False)+"\n")
                    proc.stdin.flush()
                if proc.wait()!=0 or not (out/"integrity.json").exists():
                    raise RuntimeError("Learning worker failed, see learner.log")
            finally:
                proc.stdin.close()
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
    finally:
        env.close()


if __name__ == "__main__":
    out=Path(sys.argv[1])
    mode=sys.argv[2]
    extra=sys.argv[3:]
    del sys.argv[1:]
    app=open_app()
    try:
        run(out,mode,extra)
    finally:
        app.close()




