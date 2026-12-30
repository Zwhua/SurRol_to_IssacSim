"""Historical DDPG/HER worker with a JSON pipe to the Windows PhysX environment."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT.parent.parent / "毕业设计"
sys.path[:0] = [str(HIST/p) for p in ("1A/.deps", "1A", "1B", "1B-HER")]
from common import DDPG, initialize, np, parameter_vector, save_checkpoint, torch
from her_replay import AuditedSampler, repository_buffer
from utils.general_utils import AttrDict


def rpc(op, value):
    print("@@" + json.dumps([op,value]), flush=True)
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError("Simulator closed its pipe")
    return json.loads(line)


def obs_array(obs):
    return {key:np.asarray(value, dtype=np.float64) for key,value in obs.items()}


def reward(a,g,info):
    return (np.linalg.norm(a-g, axis=-1)<0.025).astype(np.float32)-1.


def run(out, mode, checkpoint):
    cfg = json.loads((HIST/"1B-Final/configs/protocol.json").read_text())
    dims = dict(act=5, obs=19, goal=3, max_action=1.)
    s=int(out.name[1:]);initialize(s,2)
    cfg.update(env="NeedlePickRL-v0" if s<2000 else "NeedlePickOrg3B-v0",stage="Matched HER",train_seeds=[s],train_budget=1000)
    sampler = AuditedSampler(SimpleNamespace(compute_reward=reward),cfg["experiment_her"],s+100)
    buffer = repository_buffer(dims,cfg,sampler)
    rng = np.random.RandomState(s+200)
    agent = DDPG(dict(dims, act_rand_sampler=lambda:rng.uniform(-1,1,5)),sampler,SimpleNamespace(**cfg["agent"]))
    if checkpoint:
        data = torch.load(str(checkpoint),map_location="cpu",weights_only=True)
        agent.load_state_dict(data["model"])
        for key, norm in (("observation",agent.o_norm),("goal",agent.g_norm)):
            norm.mean = data["normalizers"][key]["mean"].numpy().copy()
            norm.std = data["normalizers"][key]["std"].numpy().copy()
        probe = {k:v.numpy() for k,v in data["probe"].items()}
        np.testing.assert_allclose(agent.get_action(probe), data["probe_action"].numpy(), atol=1e-6, rtol=0)
        agent.eval()
    budget = {"preflight":50,"sprint":1000,"extended":5000,"evaluate":500}[mode]
    cfg["warmup_steps"] = 500 if mode in ("sprint","extended") else 0
    (out/"effective_config.json").write_text(json.dumps(cfg,indent=2))
    modules = ("actor","critic","actor_target","critic_target")
    before = {k:parameter_vector(getattr(agent,k)).clone() for k in modules}
    updates = 0
    logs = []
    started = time.monotonic()
    with (out/"steps.jsonl").open("x",buffering=1) as sf, (out/"updates.jsonl").open("x",buffering=1) as uf:
        for ep in range(budget//50):
            seed = (520001 if mode=="evaluate" else 7000000+100*s)+ep
            obs = obs_array(rpc("reset",seed))
            if ep == 0 and mode in ("sprint","extended"):
                save_checkpoint(out/"step_000000.pt",agent,cfg,dims,obs,0,0)
            states, achieved = [obs["observation"]],[obs["achieved_goal"]]
            goals, actions, rewards = [],[],[]
            for t in range(50):
                if mode=="evaluate":
                    action = agent.get_action(obs,noise=False)
                elif ep*50 < cfg["warmup_steps"] or mode=="preflight":
                    action = rng.uniform(-1,1,5)
                else:
                    action = agent.get_action(obs,noise=True)
                nxt, r, term, trunc = rpc("step",action.tolist())
                nxt = obs_array(nxt)
                assert not term and trunc==(t==49)
                assert r==reward(nxt["achieved_goal"],obs["desired_goal"],None)
                sf.write(json.dumps(dict(seed=seed,t=t+1,obs=states[-1].tolist(),ag=achieved[-1].tolist(),
                                        goal=obs["desired_goal"].tolist(),action=action.tolist(),
                                        next_obs=nxt["observation"].tolist(),next_ag=nxt["achieved_goal"].tolist(),
                                        reward=r,truncated=trunc),allow_nan=False)+"\n")
                goals.append(obs["desired_goal"])
                actions.append(action)
                rewards.append(r)
                states.append(nxt["observation"])
                achieved.append(nxt["achieved_goal"])
                obs=nxt
            if mode!="evaluate":
                episode = AttrDict(obs=np.array([states]),ag=np.array([achieved]),g=np.array([goals]),
                                   actions=np.array([actions]),dones=np.array([[[float(i==49)] for i in range(50)]]))
                buffer.store_episode(episode)
                agent.update_normalizer(episode)
                if ep*50>=cfg["warmup_steps"]:
                    for _ in range(1 if mode=="preflight" else cfg["updates_per_episode"]):
                        metrics = agent.update(buffer,None)
                        assert all(np.isfinite(v) for v in metrics.values())
                        updates+=1
                        uf.write(json.dumps(dict(step=(ep+1)*50,update=updates,**metrics,**sampler.last),allow_nan=False)+"\n")
            logs.append(dict(seed=seed,step=(ep+1)*50,episode_return=sum(rewards),final=rewards[-1]==0,
                             ever=max(rewards)==0,hold5=min(rewards[-5:])==0,
                             final_mm=float(np.linalg.norm(achieved[-1]-goals[-1])*200),
                             buffer_size=buffer.n_transitions_stored,updates=updates,elapsed_s=time.monotonic()-started))
            (out/"episodes.json").write_text(json.dumps(logs,indent=2))
    change = {k:float((parameter_vector(getattr(agent,k))-before[k]).abs().max()) for k in modules}
    if mode!="evaluate":
        assert all(np.isfinite(v) and v>0 for v in change.values())
        save_checkpoint(out/("step_%06d.pt"%budget),agent,cfg,dims,obs,updates,budget)
        np.savez_compressed(out/"her_update_draws.npz",draws=np.stack([r for r in sampler.records if len(r)==128]))
    else:
        assert all(v==0 for v in change.values())
    (out/"integrity.json").write_text(json.dumps(dict(mode=mode,env_steps=budget,updates=updates,
          max_abs_parameter_change=change,elapsed_s=time.monotonic()-started,checkpoint=str(checkpoint or "")),indent=2))
    rpc("done",None)


if __name__ == "__main__":
    run(ROOT.parent/"training_logs"/sys.argv[1],sys.argv[2],ROOT/sys.argv[3] if len(sys.argv)>3 else None)


