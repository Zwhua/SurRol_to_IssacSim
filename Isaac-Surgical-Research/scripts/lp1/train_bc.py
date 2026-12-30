"""Behavior cloning with the source BC optimizer on successful Isaac episodes."""
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

root=Path(__file__).resolve().parents[2]
repo=root.parent
sys.path[:0]=[str(repo/p) for p in ("1A/.deps","1A","1B","1B-HER")]
from common import initialize, np, parameter_vector, save_checkpoint
from agents.bc import BC
from her_replay import AuditedSampler, repository_buffer
from utils.general_utils import AttrDict


def reward(achieved, goal, info):
    return (np.linalg.norm(achieved-goal,axis=-1)<0.025).astype(np.float32)-1


def run(out):
    demo=root/"runs/lp1/pick-demo-01"
    success=[r["seed"] for r in json.loads((demo/"episodes.json").read_text()) if r["full"]]
    if len(success)!=30:
        raise ValueError("Expected 30 verified full-success Isaac demonstration episodes")
    traces={seed:[] for seed in success}
    for line in (demo/"steps.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row["seed"] in traces:
            traces[row["seed"]].append(row)
    initialize(72501,2)
    cfg=json.loads((repo/"2-Final/configs/protocol.json").read_text())
    cfg.update(local_algorithm="BC-only",local_updates=2000,local_seed=72501)
    (out/"effective_config.json").write_text(json.dumps(cfg,indent=2))
    dims=dict(obs=19,goal=3,act=5,max_action=1.)
    sampler=AuditedSampler(SimpleNamespace(compute_reward=reward),cfg["experiment_her"],72503)
    buffer=repository_buffer(dims,cfg,sampler)
    agent=BC(dict(dims,act_rand_sampler=None),sampler,SimpleNamespace(**cfg["agent"]))
    start=perf_counter()
    for rows in traces.values():
        assert len(rows)==51 and rows[-1]["truncated"] and all(r["stable"] for r in rows[-5:])
        episode=AttrDict(obs=np.array([[r["observation"]["observation"] for r in rows]]),
                         ag=np.array([[r["observation"]["achieved_goal"] for r in rows]]),
                         g=np.array([[r["observation"]["desired_goal"] for r in rows[:-1]]]),
                         actions=np.array([[r["action"] for r in rows[1:]]]),
                         dones=np.array([[[int(r["truncated"])] for r in rows[1:]]]))
        buffer.store_episode(episode)
        agent.update_normalizer(episode)
    probe={k:np.asarray(v) for k,v in rows[0]["observation"].items()}
    before=parameter_vector(agent.actor).clone()
    critic=parameter_vector(agent.critic).clone()
    draws=[]
    with (out/"updates.jsonl").open("x",buffering=1) as log:
        for i in range(1,cfg["local_updates"]+1):
            loss=agent.update(None,buffer)
            assert all(math.isfinite(v) for v in loss.values())
            draws.append(sampler.records.pop())
            log.write(json.dumps(dict(update=i,**loss,**sampler.last))+"\n")
            if i in (1,cfg["local_updates"]):
                save_checkpoint(out/(f"actor_{i:04d}.pt"),agent,cfg,dims,probe,i,0)
    actor_change=float((parameter_vector(agent.actor)-before).abs().max())
    critic_change=float((parameter_vector(agent.critic)-critic).abs().max())
    assert actor_change>0 and critic_change==0
    np.savez_compressed(out/"her_draws.npz",draws=np.array(draws))
    (out/"integrity.json").write_text(json.dumps(dict(algorithm="BC-only",updates=i,elapsed_s=perf_counter()-start,
        successful_episodes=len(success),demo_transitions=buffer.n_transitions_stored,
        actor_max_abs_change=actor_change,critic_max_abs_change=critic_change),indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

