"""Render measured LP2 trajectories offline and label intervention status."""
from collections import defaultdict
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root.parent/"1A/.deps"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

out=root/"videos/lp2"
runs=root/"runs/lp2"
for run,name in (("hybrid-once-01","hybrid_diagnostic"),("eval-c5-01","bc_recovery"),
                 ("eval-ddpgbc-t2-01","t2_finetune"),("eval-t1-01","t1_finetune"),("eval-c4-hold-01","c4_hold_repair")):
    source=runs/run
    if not (source/"summary.json").exists():
        continue
    cases=json.loads((source/"episodes.json").read_text())
    trial=next((r for r in cases if r["full"]),cases[0])
    with (source/"steps.jsonl").open() as f:
        trace=[r for r in map(json.loads,f) if r["seed"]==trial["seed"] and r["step"]]
    eef=np.array([r["observation"]["observation"][:3] for r in trace])/5
    needle=np.array([r["observation"]["achieved_goal"] for r in trace])/5
    goal=np.array(trace[-1]["observation"]["desired_goal"])/5
    fig=plt.figure(figsize=(4.8,3.6),dpi=100)
    ax=fig.add_subplot(111,projection="3d")
    ax.set(xlim=(.49,.61),ylim=(-.06,.06),zlim=(.677,.76),xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)")
    ax.set_title(f"{name.replace('_',' ')} | {'full success' if trial['full'] else 'failed'}")
    eefline,=ax.plot([],[],[],label="EEF")
    needleline,=ax.plot([],[],[],label="needle marker")
    ax.scatter(*goal,label="goal",marker="*",c="red")
    ax.legend(loc="upper left",fontsize=8)
    info=fig.text(.02,.06,"",fontsize=8)
    fig.text(.02,.025,"Offline plot of Isaac states | not native rendering",fontsize=8)
    def draw(i):
        eefline.set_data_3d(*eef[:i+1].T)
        needleline.set_data_3d(*needle[:i+1].T)
        r=trace[i]
        info.set_text(f"Step {i+1:02d}  jaw {r['action'][4]:+.3f}  grip {r['grasp_constraint_exists']}  intervention {r['modified_jaw']}")
    movie=FuncAnimation(fig,draw,frames=np.repeat(np.arange(50),2))
    movie.save(str(out/(name+".mp4")),writer=FFMpegWriter(fps=10,codec="libx264",extra_args=["-pix_fmt","yuv420p"]))
    plt.close(fig)


