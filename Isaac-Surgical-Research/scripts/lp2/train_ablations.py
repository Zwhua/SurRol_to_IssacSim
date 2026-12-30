"""Matched BC ablations using the source Actor and replay/normalization."""
import json
import sys
from types import SimpleNamespace
from audit_bc import root,repo,out,demos,features,score,predictor,memory,np,torch

sys.path[:0]=[str(repo/p) for p in ("1A","1B","1B-HER")]
from common import initialize,parameter_vector,save_checkpoint
from agents.bc import BC
from her_replay import AuditedSampler,repository_buffer
from utils.general_utils import AttrDict


def reward(a,g,info):
    return (np.linalg.norm(a-g,axis=-1)<.025).astype(np.float32)-1


class WeightedBC(BC):
    def update_actor(self,obs,action):
        prediction=self.actor(obs)
        weight=prediction.new_tensor([1,1,1,1,5])
        per_dim=(prediction-action).square().mean(0)
        loss=(per_dim*weight).sum()/weight.sum()
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()
        return {"bc_loss":loss.item(),"per_dim":per_dim.detach().tolist()}


class SwitchSampler:
    def __init__(self, closes):
        self.rng=np.random.RandomState(72503)
        self.closes=closes

    def sample_her_transitions(self, episodes, batch_size):
        ep=self.rng.randint(len(episodes["actions"]),size=batch_size)
        step=self.rng.randint(50,size=batch_size)
        step[:batch_size//4]=self.closes[ep[:batch_size//4]]+self.rng.randint(-3,4,size=batch_size//4)
        step=np.clip(step,0,49)
        targets={k:v[ep,step].copy() for k,v in episodes.items()}
        targets["r"]=reward(targets["ag_next"],targets["g"],None)[:,None]
        return targets


def run(name, groups, data):
    dst=out/name
    dst.mkdir(exist_ok=False)
    initialize(72501,2)
    cfg=json.loads((repo/"2-Final/configs/protocol.json").read_text())
    cfg["batch_size"]=128
    cfg["experiment_her"]["buffer_capacity"]=len(groups)*50
    cfg["lp2_variant"]=name
    cfg["lp2_updates"]=2000
    original=dict(cfg["experiment_her"])
    source=SimpleNamespace(compute_reward=reward)
    dims=dict(obs=19,goal=3,act=5,max_action=1.)
    sampler=AuditedSampler(source,original,72503)
    buffer=repository_buffer(dims,cfg,sampler)
    cls=WeightedBC if name=="c3_jaw5" else BC
    agent=cls(dict(dims,act_rand_sampler=None),sampler,SimpleNamespace(**cfg["agent"]))
    closes=[]
    for trace in groups.values():
        obs=[r["observation"] for r in trace]
        actions=np.array([r["action"] for r in trace[1:]])
        episode=AttrDict(obs=np.array([[r["observation"] for r in obs]]),
                         ag=np.array([[r["achieved_goal"] for r in obs]]),
                         g=np.array([[r["desired_goal"] for r in obs[:-1]]]),
                         actions=actions[None],
                         dones=np.array([[[int(r["truncated"])] for r in trace[1:]]]))
        buffer.store_episode(episode)
        agent.update_normalizer(episode)
        closes.append(np.flatnonzero(actions[:,4]<0)[0])
    sampler.records.clear()
    if name=="c1_no_her":
        train_sampler=AuditedSampler(source,dict(original,k=0),72503)
        train_sampler.rng.set_state(sampler.rng.get_state())
        buffer.sample_func=train_sampler
    elif name=="c2_switch":
        buffer.sample_func=SwitchSampler(np.array(closes))
    probe={k:np.array(v) for k,v in next(iter(groups.values()))[0]["observation"].items()}
    memory(name+"_buffer")
    before=parameter_vector(agent.actor).clone()
    with (dst/"updates.jsonl").open("x",buffering=1) as stream:
        for i in range(2000):
            loss=agent.update(None,buffer)
            assert np.isfinite(loss["bc_loss"])
            stream.write(json.dumps(dict(update=i+1,**loss))+"\n")
            if hasattr(buffer.sample_func,"records"):
                buffer.sample_func.records.clear()
    save_checkpoint(dst/"actor.pt",agent,cfg,dims,probe,2000,0)
    prediction=predictor(dst/"actor.pt")
    x=np.array([features(v[2]) for v in data])
    y=np.asarray([v[3] for v in data])
    first_close=int(min(v[1] for v in data if v[3][4]<0))
    window=np.abs(np.array([v[1] for v in data])-first_close)<=5
    result=dict(teacher=score(prediction(x),y),window=score(prediction(x[window]),y[window]),
                actor_delta=float((before-parameter_vector(agent.actor)).abs().max()),
                capacity_bytes=sum(v.nbytes for v in buffer.buffers.values()), updates=2000,
                replay={key:dict(shape=list(v.shape),dtype=str(v.dtype),nbytes=v.nbytes) for key,v in buffer.buffers.items()})
    if name=="c0":
        old=torch.load(str(root/"runs/lp1/pick-bc-01/actor_2000.pt"),map_location="cpu",weights_only=True)
        result["baseline_max_abs_weight_difference"]=max(float((tensor-old["model"][key]).abs().max())
            for key,tensor in agent.state_dict().items() if key.startswith("actor."))
    (dst/"offline_metrics.json").write_text(json.dumps(result,indent=2))
    print(name,result,flush=True)


if __name__=="__main__":
    groups,records=demos()
    run(sys.argv[1],groups,records)



