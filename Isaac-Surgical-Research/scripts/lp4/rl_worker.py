"""Single-process CPU DDPG/HER chain validation, using the original learner."""
from collections import Counter
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

from layouts import OUT, ROOT, np
sys.path[:0]=[str(ROOT.parent/k) for k in ("1A/.deps","1A","1B","1B-HER")]
from common import DDPG, initialize, parameter_vector, save_checkpoint, torch
from her_replay import AuditedSampler, repository_buffer
from utils.general_utils import AttrDict


def rpc(kind,value):
    print("@@"+json.dumps([kind,value]),flush=True)
    return json.loads(sys.stdin.readline())


def reward(ag,g,info=None):
    return (np.linalg.norm(ag-g,axis=-1)<.025).astype(np.float32)-1.


def run(out):
    cfg=json.loads((ROOT.parent/"2-Final/configs/protocol.json").read_text())
    cfg["stage"]="LP4"
    cfg["env"]="NeedlePickOrg3B-v0 Isaac"
    cfg["experiment_her"]["buffer_capacity"]=1000
    cfg["warmup_steps"]=250
    dims=dict(obs=19,goal=3,act=5,max_action=1.)
    initialize(729101,2)
    rng=np.random.RandomState(729102)
    sampler=AuditedSampler(SimpleNamespace(compute_reward=reward),cfg["experiment_her"],729103)
    buffer=repository_buffer(dims,cfg,sampler)
    buffer.buffers={key:np.empty(value.shape,dtype=np.float32) for key,value in buffer.buffers.items()}
    agent=DDPG(dict(dims,act_rand_sampler=lambda:rng.uniform(-1,1,5)),sampler,SimpleNamespace(**cfg["agent"]))
    modules=("actor","critic","actor_target","critic_target")
    previous={key:parameter_vector(getattr(agent,key)).clone() for key in modules}
    counters=Counter()
    for name in ("actor","critic"):
        optimizer=getattr(agent,f"{name}_optimizer")
        original=optimizer.step
        def counted(*args,_fn=original,_name=name,**kwargs):
            result=_fn(*args,**kwargs)
            counters[_name]+=1
            return result
        optimizer.step=counted
    started=time.monotonic()
    out.mkdir(exist_ok=True)
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    with (out/"learner-updates.jsonl").open("x",buffering=1) as updates:
        for ep in range(20):
            start={k:np.asarray(v) for k,v in rpc("reset",729100+ep).items()}
            history=[start]
            moves=[]
            for i in range(50):
                action=rng.uniform(-1,1,5) if ep<5 else agent.get_action(history[-1],noise=True)
                nxt,r,term,trunc=rpc("step",action.tolist())
                assert not term and trunc==(i==49)
                moves.append(action)
                history.append({k:np.asarray(v) for k,v in nxt.items()})
            sample=AttrDict(obs=np.asarray([[r["observation"] for r in history]],dtype=np.float32),
                ag=np.asarray([[r["achieved_goal"] for r in history]],dtype=np.float32),
                g=np.asarray([[r["desired_goal"] for r in history[:-1]]],dtype=np.float32),
                actions=np.asarray([moves],dtype=np.float32),
                dones=np.asarray([[[i==49] for i in range(50)]]))
            buffer.store_episode(sample)
            agent.update_normalizer(sample)
            if ep>=4:
                for _ in range(4):
                    results=agent.update(buffer,None)
                    assert all(np.isfinite(v) for v in results.values())
                    updates.write(json.dumps(dict(env_steps=(ep+1)*50,counters=dict(counters),sampler=sampler.last,
                        losses=results,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+"\n")
                sampler.records.clear()
            if ep in (4,9,14,19):
                probe=history[0]
                save_checkpoint(out/f"step_{(ep+1)*50:06}.pt",agent,cfg,dims,probe,counters["actor"],(ep+1)*50)
    deltas={name:float((parameter_vector(getattr(agent,name))-before).norm()) for name,before in previous.items()}
    assert counters["actor"]>0 and counters["critic"]>0 and all(v>0 for v in deltas.values())
    data=agent.actor.state_dict()
    arrays=dict(mean=np.r_[agent.o_norm.mean,agent.g_norm.mean],std=np.r_[agent.o_norm.std,agent.g_norm.std],
                limit=np.array(cfg["agent"]["norm_clip"]))
    for i in (0,2,4,6):
        for attr in ("weight","bias"):
            arrays[f"{attr}{i}"]=data[f"trunk.mlp.{i}.{attr}"].numpy()
    np.savez(out/"actor.npz",**arrays)
    (out/"integrity.json").write_text(json.dumps(dict(env_steps=1000,episodes=20,optimizer_steps=dict(counters),
        network_deltas=deltas,elapsed_s=time.monotonic()-started,replay_dtype="float32",replay_capacity=1000),indent=2))
    assert rpc("done",None)

if __name__=="__main__":
    run(OUT/sys.argv[1])
