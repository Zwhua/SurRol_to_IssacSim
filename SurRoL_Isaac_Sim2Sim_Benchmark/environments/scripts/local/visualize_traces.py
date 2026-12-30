"""Visualize recorded Isaac transforms and task trajectories without resimulating them."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import numpy as np

root = Path(__file__).resolve().parents[2]
runs = root / "runs/local"
output = root / "videos/local"
output.mkdir(parents=True, exist_ok=True)


def axes_for(points, title):
    fig = plt.figure(figsize=(4.8, 3.6), dpi=100)
    ax = fig.add_subplot(projection="3d")
    middle = (points.max(axis=0) + points.min(axis=0)) / 2
    half_span = max(np.ptp(points, axis=0)) * 0.56
    ax.set(xlim=(middle[0]-half_span, middle[0]+half_span),
           ylim=(middle[1]-half_span, middle[1]+half_span),
           zlim=(middle[2]-half_span, middle[2]+half_span),
           xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title=title)
    ax.set_box_aspect((1,1,1))
    fig.text(0.5,0.02,"Recorded Isaac Sim states | offline visualization",ha="center",fontsize=8)
    return fig, ax


def save(fig, frames, draw, name):
    anim = FuncAnimation(fig, draw, frames=frames)
    anim.save(str(output / (name+".mp4")), writer=FFMpegWriter(fps=10, codec="libx264",
              extra_args=["-pix_fmt","yuv420p"]))
    plt.close(fig)


def reach(tip, goal, title, name):
    fig, ax = axes_for(np.vstack((tip,goal)),title)
    ax.scatter(*goal, marker="*", s=90, c="tab:red", label="Goal")
    trace, = ax.plot([], [], [], label="TIP")
    ax.legend(loc="upper left",fontsize=8)
    note = ax.text2D(0.02,0.80,"",transform=ax.transAxes,fontsize=8)
    def draw(i):
        trace.set_data_3d(*tip[:i+1].T)
        note.set_text(f"Step {i+1:02d}  |  {1000*np.linalg.norm(tip[i]-goal):.1f} mm")
    # Each recorded 0.2 s transition is held over two 10 fps frames.
    save(fig, np.repeat(np.arange(len(tip)),2), draw,name)


psm = runs / "20261202-win-psm"
links = json.loads((psm/"psm_summary.json").read_text())["link_names"]
with (psm/"psm_trace.csv").open() as stream:
    poses = np.array([json.loads(r["links_xyzw"]) for r in csv.DictReader(stream)
                      if r["scenario"].startswith(("psm_yaw_joint:","psm_pitch_end_joint:"))])[::6,:,:3]
chain = [links.index("psm_"+n+"_link") for n in ("base","remote_center","yaw","pitch_end",
         "main_insertion","tool_roll","tool_pitch","tool_yaw","tool_tip")]
fig, ax = axes_for(poses.reshape(-1,3),"ORBIT PSM | joint motion")
body, = ax.plot([],[],[],"o-",markersize=3)
trail, = ax.plot([],[],[],color="tab:orange",alpha=0.7)
def draw_psm(i):
    body.set_data_3d(*poses[i,chain].T)
    trail.set_data_3d(*poses[:i+1,chain[-1]].T)
draw_psm(len(poses)-1)
fig.savefig(output/"psm_recorded_pose.png",dpi=100)
save(fig,len(poses),draw_psm,"psm_recorded_joint_motion")

with (runs/"reach-dev-02/oracle_trace.csv").open() as stream:
    episode = [r for r in csv.DictReader(stream) if r["seed"]=="520001"]
reach(np.array([[float(r[f"tip_{axis}_m"]) for axis in "xyz"] for r in episode]),
      np.array([float(episode[0][f"goal_{axis}_m"]) for axis in "xyz"]),
      "NeedleReach | Oracle", "needle_reach_oracle")

for run, label, name in (("rl-eval-after","1,000", "actor_1000"), ("rl-eval-5000","5,000","actor_5000")):
    if not (runs/run/"integrity.json").exists():
        continue
    result = json.loads((runs/run/"episodes.json").read_text())
    selected = next((r for r in result if r["final"]),result[0])
    episode = [json.loads(row) for row in (runs/run/"steps.jsonl").read_text().splitlines()]
    episode = [r for r in episode if r["seed"]==selected["seed"]]
    status = "success" if selected["final"] else "failed to reach"
    reach(np.asarray([r["next_ag"] for r in episode])/5, np.asarray(episode[0]["goal"])/5,
          f"NeedleReach | {label}-step Actor ({status})",name)

