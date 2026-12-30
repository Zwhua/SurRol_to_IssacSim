"""Serve live Isaac transitions to the unmodified historical learning modules in WSL."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from physics_only import PROJECT, open_app


def run(out, mode, extra):
    import numpy as np
    from needle_reach import NeedleReach
    sys.path[:0]=[str(PROJECT/"scripts"/p) for p in ["lp4","lp1"]]
    from org_task import OrgNeedlePick,NeedlePick
    env=(NeedlePick if int(out.name[1:])<2000 else OrgNeedlePick)(lambda x:None)
    root_linux="/home/zwh/work/SurRoL-SR-VPPV/SurRoL_Isaac_Sim2Sim_Benchmark/environments"
    if root_linux.startswith("//") or not root_linux.startswith("/home/"):
        root_linux = "/home/zwh/work/SurRoL-SR-VPPV/SurRoL_Isaac_Sim2Sim_Benchmark/environments"
    cmd = ["wsl.exe","-d","Ubuntu","--cd",root_linux,"--exec","env","PYTHONDONTWRITEBYTECODE=1",
           "OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1","/home/zwh/miniconda3/envs/SurRoL/bin/python",
           "-u","scripts/local/picklearning.py",out.name,mode,*extra]
    try:
        with (out/"learner.log").open("w") as log, (out/"resources.csv").open("x",newline="") as rf:
            proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding="utf-8")
            writer=csv.writer(rf)
            writer.writerow(["elapsed_s","env_steps","physics_steps","gpu_used_MiB","gpu_util_percent","host_free_MiB","sim_process_cpu_s"])
            start=time.perf_counter()
            count=0
            try:
                for line in proc.stdout:
                    if not line.startswith("@@"):
                        log.write(line)
                        continue
                    op,value=json.loads(line[2:])
                    if op=="reset":
                        r=np.random.RandomState(value); yaw=(r.rand()-.5)*np.pi; xy=[.55,0]+(r.rand(2)-.5)*.02
                        layout=json.loads((out.parent/("B"+out.name[1:])/(str(value)+".json")).read_text())
                        layout["layout_id"]=str(value)
                        if count:env.clear()
                        layout["source_pose_unsettled_m"]=[*xy,.6872,0,0,np.sin(yaw/2),np.cos(yaw/2)]
                        obs,_=env.reset(seed=value,options={"layout":layout})
                        ans={k:v.tolist() for k,v in obs.items()}
                    elif op=="step":
                        obs,r,term,trunc,_=env.step(np.array(value))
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
                        writer.writerow([time.perf_counter()-start,count,count*48,*gpu,mem[2]/1048576,time.process_time()])
                        rf.flush()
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

