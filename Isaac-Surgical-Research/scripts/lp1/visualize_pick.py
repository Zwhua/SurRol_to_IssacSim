"""Export scientific figures and offline videos from recorded LP1 trajectories."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import numpy as np

root=Path(__file__).resolve().parents[2]
run=root/"runs/lp1/pick-dev-01"
out=root/"videos/lp1"
out.mkdir(exist_ok=True)
episodes=json.loads((run/"episodes.json").read_text())
selected={name:next(r for r in episodes if r["policy"]==name and r["full"]==success)
          for name,success in (("random",False),("oracle",True))}
lines=[json.loads(line) for line in (run/"steps.jsonl").read_text().splitlines()]
for name,trial in selected.items():
    rows=[row for row in lines if row["policy"]==name and row["seed"]==trial["seed"] and row["step"]]
    eef=np.array([r["observation"]["observation"][:3] for r in rows])/5
    marker=np.array([r["observation"]["achieved_goal"] for r in rows])/5
    goal=np.array(rows[0]["observation"]["desired_goal"])/5
    fig=plt.figure(figsize=(4.8,3.6),dpi=100)
    ax=fig.add_subplot(projection="3d")
    ax.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)",title=f"NeedlePick | {name} | seed {trial['seed']}")
    ax.set(xlim=(0.49,0.61),ylim=(-0.055,0.055),zlim=(0.677,0.756))
    ax.scatter(*goal,label="Goal",marker="*",c="tab:red")
    arm,=ax.plot([],[],[],label="EEF")
    needle,=ax.plot([],[],[],label="Needle marker")
    ax.legend(fontsize=8)
    label=fig.text(0.03,0.06,"",fontsize=8)
    fig.text(0.03,0.02,"Offline rendering of measured Isaac states",fontsize=8)
    def draw(i):
        arm.set_data_3d(*eef[:i+1].T)
        needle.set_data_3d(*marker[:i+1].T)
        r=rows[i]
        label.set_text(f"Step {i+1}  |  contact {r['contacts']}  |  joint {r['grasp_constraint_exists']}")
    ani=FuncAnimation(fig,draw,frames=np.repeat(np.arange(len(rows)),2))
    ani.save(str(out/f"needle_pick_{name}.mp4"),writer=FFMpegWriter(fps=10,codec="libx264",
             extra_args=["-pix_fmt","yuv420p"]))
    plt.close(fig)

