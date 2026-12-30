"""Render a diagnostic replay from real recorded poses without opening Kit."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import FFMpegWriter

from audit import OUT, ROOT, jsonl


def run():
    # First T0 fixed-layout rollout and first original T2 replay, using their recorded observations.
    sources={"T0":OUT/"t0-repeat-r2/steps.jsonl",
             "LP2 T2":ROOT/"runs/lp2/eval-ddpgbc-t2-01/steps.jsonl"}
    tracks={k:[r for r in jsonl(path) if r["seed"]==621101] for k,path in sources.items()}
    fig, axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    destination=ROOT/"videos/lp3/t0_vs_t2_logged_trajectory.mp4"
    writer=FFMpegWriter(fps=5,codec="libx264",extra_args=["-pix_fmt","yuv420p"])
    with writer.saving(fig,str(destination),120):
        for step in range(51):
            for ax,(key,rows) in zip(axes,tracks.items()):
                ax.clear()
                ax.grid(alpha=.25)
                eef=[r["observation"]["observation"] for r in rows[:step+1]]
                needle=[r["observation"]["achieved_goal"] for r in rows[:step+1]]
                goal=rows[0]["observation"]["desired_goal"]
                ax.plot([r[0]*200 for r in eef],[r[2]*200 for r in eef],"o-",ms=3,label="EEF")
                ax.plot([r[0]*200 for r in needle],[r[2]*200 for r in needle],"o-",ms=3,label="Needle marker")
                ax.scatter(goal[0]*200,goal[2]*200,marker="*",s=100,label="Goal")
                ax.set(title=f"{key}, step {step:02d}",xlabel="World X (mm)",ylabel="World Z (mm)",
                       xlim=(470,590),ylim=(655,765))
                ax.legend(loc="lower left",fontsize=7)
            fig.suptitle("Isaac NeedlePick recorded trajectory (XZ projection)")
            writer.grab_frame()
    plt.close(fig)


if __name__=="__main__":
    run()
