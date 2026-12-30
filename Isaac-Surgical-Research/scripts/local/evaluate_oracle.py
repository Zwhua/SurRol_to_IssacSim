import csv
import json
from pathlib import Path
import sys
from physics_only import open_app


def evaluate(out):
    import numpy as np
    from needle_reach import NeedleReach
    env = NeedleReach()
    try:
        rows = []
        for kind in ("random","oracle"):
            with (out / (kind + "_trace.csv")).open("x", newline="") as stream:
                w = csv.writer(stream)
                w.writerow(["seed","step","tip_x_m","tip_y_m","tip_z_m","goal_x_m","goal_y_m","goal_z_m","distance_mm","reward"])
                for seed in range(520001, 520011):
                    obs, _ = env.reset(seed=seed)
                    env.action_space.seed(seed+20000)
                    distances = []
                    rewards = []
                    for step in range(1,51):
                        if kind == "random":
                            action = env.action_space.sample()
                        else:
                            d = (obs["desired_goal"]-obs["achieved_goal"])/0.01
                            if np.linalg.norm(d)<1.5:
                                d.fill(0)
                            action = np.r_[0.3*d/max(1,np.abs(d).max()),0,0]
                        obs, reward, terminated, truncated, info = env.step(action)
                        assert not terminated and truncated == (step==50)
                        dist = np.linalg.norm(obs["achieved_goal"]-obs["desired_goal"])*200
                        w.writerow([seed,step,*(obs["achieved_goal"]/5),*(obs["desired_goal"]/5),dist,reward])
                        distances.append(dist)
                        rewards.append(reward)
                    rows.append(dict(policy=kind,seed=seed,final_mm=distances[-1],min_mm=min(distances),
                                     episode_return=sum(rewards),final=bool(rewards[-1]==0),
                                     ever=max(rewards)==0,hold5=min(rewards[-5:])==0))
                    (out/"episodes.json").write_text(json.dumps(rows,indent=2))
        if sum(r["final"] for r in rows if r["policy"]=="oracle") < 9:
            raise RuntimeError("Oracle development gate failed")
    finally:
        env.close()

if __name__ == "__main__":
    app=open_app()
    try:
        evaluate(Path(sys.argv[1]))
    finally:
        app.close()

