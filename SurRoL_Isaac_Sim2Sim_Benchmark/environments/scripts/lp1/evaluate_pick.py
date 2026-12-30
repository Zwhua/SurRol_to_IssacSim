"""Run the fixed LP1 engineering gate with the historical Oracle."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from needle_pick import HORIZON, NeedlePick, np, open_app


def run(out):
    result=[]
    run_start=perf_counter()
    def serialize(row):
        return json.dumps(row,default=lambda v:v.tolist(),allow_nan=False)
    with (out/"steps.jsonl").open("x",buffering=1) as trace, (out/"grasp_events.jsonl").open("x",buffering=1) as events:
        def event(row):
            events.write(serialize(dict(policy=policy,seed=seed,**row))+"\n")
        env=NeedlePick(event)
        try:
            np.testing.assert_array_equal(env.compute_reward(np.array([[0.0249,0,0],[0.025,0,0],[0.0251,0,0]]),
                                                            np.zeros((3,3))), [0,-1,-1])
            mode = os.environ.get("SURROL_LP1_PROBE")
            frozen = sorted((out.parent/"frozen-policies").glob("*.npz"))
            if mode=="evaluate_pick_history":
                policies = [(p.stem,range(621101,621121),np.load(p)) for p in frozen]
                if not policies:
                    raise RuntimeError("No frozen model passed the numeric gate")
            elif mode=="evaluate_pick_export":
                with np.load(out/"reload_actor.npz") as artifact:
                    weights={k:artifact[k] for k in artifact.files}
                policies=[(out.name,range(621101,621121),weights)]
            elif mode=="evaluate_pick_bc":
                import subprocess
                # Export in a separate CPU learning process before this Isaac process starts.
                actor_path = out.parent/"pick-bc-01"/"actor_2000.npz"
                with np.load(actor_path) as actor_file:
                    actor_weights={k:actor_file[k] for k in actor_file.files}
                policies = [("isaac_bc",range(621101,621121),actor_weights)]

            elif mode=="collect_pick_demo":
                policies = [("oracle",range(621201,621241),None)]
            else:
                policies = [(name,range(621101,621121),None) for name in ("random","oracle")]
            for policy, seeds, actor in policies:
                for seed in seeds:
                    obs,reset=env.reset(seed=seed)
                    env.action_space.seed(seed)
                    assert env.observation_space.contains(obs)
                    trace.write(serialize(dict(policy=policy,seed=seed,step=0,observation=obs,reset=reset))+"\n")
                    rows=[]
                    for step in range(1,HORIZON+1):
                        if actor is None:
                            action=env.action_space.sample() if policy=="random" else env.oracle(obs)
                        else:
                            vector=np.r_[obs["observation"],obs["desired_goal"]]
                            value=np.clip((vector-actor["mean"])/actor["std"],-actor["limit"],actor["limit"]).astype(np.float32)
                            for layer in (0,2,4,6):
                                value=actor[f"weight{layer}"]@value+actor[f"bias{layer}"]
                                if layer!=6:
                                    value=np.maximum(value,0)
                            action=np.tanh(value)
                        obs,r,terminated,truncated,info=env.step(action)
                        assert env.observation_space.contains(obs) and not terminated and truncated==(step==50)
                        row=dict(policy=policy,seed=seed,step=step,action=action.tolist(),reward=r,
                                 observation=obs,terminated=terminated,truncated=truncated,**info)
                        if step==50:
                            for key in obs:
                                np.testing.assert_array_equal(obs[key],info["terminal_observation"][key])
                        trace.write(serialize(row)+"\n")
                        rows.append(row)
                    summary=dict(policy=policy,seed=seed,return_sum=sum(r["reward"] for r in rows),
                        full=all(r["stable"] for r in rows[-5:]), final=rows[-1]["is_success"],
                        hold5=all(r["is_success"] for r in rows[-5:]),
                        ever_both=any(all(r["contacts"]) for r in rows),
                        remaining_waypoints=sum(wp is not None for wp in env.waypoints))
                    for key in ("approach","aligned","closed","grasp_activated","grasp_constraint_exists","needle_lifted","is_success"):
                        summary["ever_"+key]=any(r[key] for r in rows)
                    result.append(summary)
                    (out/"episodes.json").write_text(json.dumps(result,indent=2))
                    env.clear()
                    if mode=="collect_pick_demo" and sum(r["full"] for r in result)>=30:
                        break
            (out/"summary.json").write_text(json.dumps(dict(oracle_full=sum(r["full"] for r in result if r["policy"]=="oracle"),
                total_physical_steps=env.total_physical_steps, env_steps=len(result)*HORIZON, wall_s=perf_counter()-run_start),indent=2))
        finally:
            env.close()


if __name__=="__main__":
    out=Path(sys.argv[1])
    del sys.argv[1:]
    app=open_app()
    try:
        run(out)
    finally:
        app.close()




