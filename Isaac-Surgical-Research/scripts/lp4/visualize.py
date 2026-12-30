"""Draw figures and an offline replay from actual LP4 Isaac logs."""
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
from analyze import OUT, REPORT, ROOT, raw, read

def save(fig,name):
    fig.savefig(ROOT/"figures/lp4"/(name+".png"),dpi=160,bbox_inches="tight")
    plt.close(fig)

def run():
    layouts=[r for r in read(REPORT/"LP4_LAYOUT_MANIFEST.json",[]) if r["isaac_reset"]]
    if layouts:
        fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
        p=np.array([r["source_pose_unsettled_m"][:2] for r in layouts])*1000
        m=np.array([r["isaac_reset"]["settled_marker_m"][:2] for r in layouts])*1000
        g=np.array([r["goal_m"][:2] for r in layouts])*1000
        angle=np.rad2deg([r["source_yaw_rad"] for r in layouts])
        dots=axes[0].scatter(*p.T,c=angle,vmin=-90,vmax=90,cmap="coolwarm",label="Source-law root")
        axes[0].scatter(*m.T,marker="x",c=".3",label="Isaac settled marker")
        axes[0].legend(fontsize=8)
        fig.colorbar(dots,ax=axes[0],label="Sampled yaw (deg)")
        axes[1].scatter(*g.T,s=20)
        for ax,title in zip(axes,("Needle reset and settling","Unclipped source-law goals")):
            ax.set(title=title,xlabel="World X (mm)",ylabel="World Y (mm)")
            ax.grid(alpha=.2)
        save(fig,"layouts")
    fig,ax=plt.subplots(figsize=(10,5))
    stages=("approach","aligned","same_object_contact","ever_grasp","ever_lift","is_success","full")
    for run,groups in read(OUT/"comparison.json",{}).items():
        if run not in ("development","policies","bc-evaluation","correction-evaluation","rl-evaluation"):
            continue
        for name,r in groups.items():
            if name!="oracle_repeat":
                ax.plot(stages,[r[k]/r["n"] for k in stages],marker="o",label=f"{name} (n={r['n']})")
    if ax.lines:
        ax.tick_params(axis="x",labelrotation=14)
        ax.set(ylabel="Fraction of native episodes",ylim=(-.05,1.06))
        ax.legend(ncol=2,fontsize=8)
        ax.grid(alpha=.2)
        save(fig,"stages")
    else: plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for d in OUT.iterdir():
        rows=[r for r in raw(d/"resources.jsonl") if "free_mib" in r and "elapsed_s" in r] if d.is_dir() else []
        if rows:
            ax.plot([r["elapsed_s"] for r in rows],[r["free_mib"] for r in rows],label=d.name)
    ax.axhline(1536,linestyle="--",color="tab:orange",label="Warning")
    ax.axhline(1024,linestyle="--",color="tab:red",label="Two-boundary stop")
    ax.legend(ncol=2,fontsize=8)
    ax.set(xlabel="Native run elapsed (s)",ylabel="Available Windows RAM (MiB)")
    save(fig,"resources")
    fig,ax=plt.subplots(figsize=(8,4))
    for name in ("bc_continuous","bc_classifier"):
        rows=raw(OUT/f"bc/{name}.jsonl")
        if rows:
            ax.plot([r["step"] for r in rows],[r["xyz"] for r in rows],marker="o",label=name)
    if ax.lines:
        ax.set(xlabel="Adam updates",ylabel="Held-out XYZ MSE")
        ax.legend()
        save(fig,"bc-validation")
    else: plt.close(fig)
    records=read(OUT/"demo-diversity.json",{}).get("records",[])
    if records:
        fig,axes=plt.subplots(1,2,figsize=(8,4),layout="constrained")
        axes[0].hist([r["first_close"] for r in records],bins=10)
        axes[1].hist([r["close_steps"] for r in records],bins=10)
        axes[0].set(xlabel="First close step",ylabel="Distinct qualified layouts")
        axes[1].set(xlabel="Closed steps",ylabel="Distinct qualified layouts")
        save(fig,"demo-diversity")

def video():
    traces={}
    for kind,folder in (("oracle","development"),("random","development"),("historical_trained","policies"),("bc_classifier","bc-evaluation"),("bc_corrected","correction-evaluation")):
        eps=[r for r in raw(OUT/folder/"episodes.jsonl") if r["policy"]==kind]
        if not eps:
            continue
        chosen=next((r for r in eps if r["full"]),next((r for r in eps if r["ever_grasp"]),eps[0]))
        states=[r for r in raw(OUT/folder/"steps.jsonl") if r["key"]==kind+":"+chosen["layout"] and r["step"]>0]
        if len(states)==50:
            traces[kind+(" complete" if chosen["full"] else " failure")]=states
    miss=next((r for r in raw(OUT/"development/episodes.jsonl") if r["policy"]=="oracle" and not r["full"]),None)
    if miss:
        segment=[r for r in raw(OUT/"development/steps.jsonl") if r["key"]=="oracle:"+miss["layout"] and r["step"]>0]
        if len(segment)==50:
            traces["Oracle failure "+str(miss["seed"])]=segment
    if not traces:
        return
    fig,axes=plt.subplots(1,len(traces),figsize=(4*len(traces),3.75),squeeze=False,layout="constrained")
    writer=FFMpegWriter(fps=5,codec="libx264",extra_args=["-pix_fmt","yuv420p"])
    with writer.saving(fig,str(ROOT/"videos/lp4/isaac_logged_trajectories.mp4"),112):
        for i in range(50):
            for ax,(label,rows) in zip(axes[0],traces.items()):
                ax.clear()
                for k,name in (("eef_m","EEF"),("marker_m","Needle marker")):
                    p=np.asarray([r[k] for r in rows[:i+1]])*1000
                    ax.plot(p[:,0],p[:,2],"o-",ms=2,label=name)
                g=np.asarray(rows[i]["observation"]["desired_goal"])*200
                ax.scatter(g[0],g[2],marker="*",s=90,label="Goal")
                ax.set(xlabel="World X (mm)",ylabel="World Z (mm)",xlim=(485,620),ylim=(655,795),
                       title=f"{label}\nStep {i+1}, grasp {int(rows[i]['grasp_constraint_exists'])}")
                ax.legend(loc="lower left",fontsize=7)
            fig.suptitle("Projection of recorded native Isaac states")
            writer.grab_frame()
    plt.close(fig)

if __name__=="__main__":
    run()
    if "--video" in sys.argv:
        video()
