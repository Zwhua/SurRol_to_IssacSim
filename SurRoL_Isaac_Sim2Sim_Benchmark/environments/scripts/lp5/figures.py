"""Scientific plots and offline pose projections from exact recorded trajectory files."""
import sys
from collections import Counter
from common5 import *
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import FFMpegWriter

def dump(fig,name):
    fig.savefig(ROOT/"figures/lp5"/(name+".png"),dpi=150,bbox_inches="tight")
    plt.close(fig)

def charts():
    cases=read(OUT/"cross-engine.json")
    result=read(OUT/"results.json")
    groups=cases["groups"]
    counts=np.array([[groups["G00"],groups["G01"]],[groups["G10"],groups["G11"]]])
    fig,ax=plt.subplots(figsize=(5,4))
    ax.imshow(counts,cmap="Blues",vmin=0)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Failure","Success"],yticklabels=["Failure","Success"],
           xlabel="Isaac",ylabel="Bullet",title="Matched development layouts")
    for i in range(2):
        for j in range(2):ax.text(j,i,str(counts[i,j]),ha="center",va="center",fontsize=16,color="white" if counts[i,j]>7 else "black")
    dump(fig,"01_engine_transitions")
    fig,ax=plt.subplots(figsize=(9,4))
    members=("approach","aligned","jaw_closed","same_object_contact","ever_grasp","ever_lift","full")
    for name,v in result["development"].items():
        ax.plot(range(len(members)),[v[k]/v["n"] for k in members],marker="o",label=f"{name} ({v['n']})")
    ax.set(xticks=range(len(members)),xticklabels=("Approach","Align","Close","Both fingers","Constraint","Lift","Full"),
           ylim=(-.05,1.05),ylabel="Episode fraction")
    ax.legend(ncol=2,fontsize=8)
    ax.grid(alpha=.2)
    dump(fig,"02_stage_progress")
    m=read(OUT/"phase1-training.json")
    fig,ax=plt.subplots(figsize=(7,4))
    for i,name in enumerate(("X","Y","Z","Yaw","Jaw")):
        ax.plot([r["updates"] for r in m["candidates"]],[r["action_drift_rms"][i] for r in m["candidates"]],marker="o",label=name)
    ax.set(xlabel="Adam updates",ylabel="Held-out action drift from M0 (RMS)")
    ax.legend()
    dump(fig,"03_m1_action_drift")
    fig,ax=plt.subplots(figsize=(8,4))
    selected={k:v for k,v in result["development"].items() if k.startswith(("M","Oracle","Random"))}
    ax.bar(selected.keys(),[v["full"]/v["n"] for v in selected.values()])
    for i,v in enumerate(selected.values()):ax.text(i,v["full"]/v["n"]+.02,f'{v["full"]}/{v["n"]}',ha="center",fontsize=8)
    ax.set(ylabel="Full success fraction",ylim=(0,1.12))
    ax.tick_params(axis="x",labelrotation=15)
    dump(fig,"04_policy_comparison")
    fig,ax=plt.subplots(figsize=(9,4))
    for path in sorted(OUT.glob("*/resources.jsonl")):
        run=rows(path)
        ax.plot([r["elapsed_s"] for r in run],[r["free_mib"] for r in run],label=path.parent.name)
    ax.axhline(1536,color="#dc8b13",linestyle="--")
    ax.axhline(1024,color="#b53b3b",linestyle="--")
    ax.set(xlabel="Elapsed time within run (s)",ylabel="Windows free memory (MiB)")
    ax.legend(fontsize=8)
    dump(fig,"05_resources")
    names=[n for n in ("M4base","M4","M4corr") if n in selected]
    if names:
        fig,ax=plt.subplots(figsize=(6,4))
        ax.bar(names,[selected[k]["full"]/selected[k]["n"] for k in names])
        for i,k in enumerate(names):
            v=selected[k];ax.text(i,v["full"]/v["n"]+.02,f'{v["full"]}/{v["n"]}',ha="center")
        ax.set(ylabel="Full success fraction",ylim=(0,1.05))
        dump(fig,"06_demo_scaling")

def videos():
    past=read(REPO/"3C-RandomLayout-Extension/evaluation/seed_73501_030000.json")
    cases=read(OUT/"cross-engine.json")["rows"]
    entries={g:next(r for r in cases if r["group"]==g) for g in ("G10","G01")}
    isaac={}
    for r in rows(OLD/"policies/steps.jsonl"):
        if r["step"] and r["key"].startswith("historical_trained:"):
            isaac.setdefault(r["key"].split(":")[1],[]).append(r)
    for group,case in entries.items():
        source=next(r for r in past["rows"] if r["seed"]==case["seed"])["trace"]
        native=isaac[case["layout"]]
        fig,axs=plt.subplots(1,2,figsize=(9,4),layout="constrained")
        writer=FFMpegWriter(fps=5,codec="libx264",extra_args=["-pix_fmt","yuv420p"])
        with writer.saving(fig,str(ROOT/"videos/lp5"/f"{group}_recorded_engine_traces.mp4"),100):
            for n in range(1,51):
                for ax,title,trace,keys,scale,grab in ((axs[0],"Bullet",source,("eef_world","waypoint_world"),200,"grasped"),
                                                      (axs[1],"Isaac PhysX",native,("eef_m","marker_m"),1000,"grasp_constraint_exists")):
                    ax.clear()
                    for label,k in zip(("EEF","Needle marker"),keys):
                        xy=np.asarray([r[k] for r in trace[:n]])*scale
                        ax.plot(xy[:,0],xy[:,2],"o-",ms=2,label=label)
                    goal=np.array(case["isaac_initial"]["desired_goal"])*200
                    ax.scatter(goal[0],goal[2],marker="*",s=80,label="Goal")
                    ax.set(xlim=(485,615),ylim=(660,785),xlabel="X (mm)",ylabel="Z (mm)",
                          title=f"{title} | step {n:02d} | grasp {int(trace[n-1][grab])}")
                    ax.grid(alpha=.2)
                    ax.legend(loc="lower left",fontsize=8)
                fig.suptitle(f"Layout {case['seed']} | Offline projection of recorded physics")
                writer.grab_frame()
        plt.close(fig)

if __name__=="__main__":
    charts()
    if "--video" in sys.argv:videos()
