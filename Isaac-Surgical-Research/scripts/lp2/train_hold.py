"""One targeted hold repair using physical on-policy states with source Oracle labels."""
from collections import defaultdict
import json
from types import SimpleNamespace
from audit_bc import root,repo,out,np,torch,rows,demos
from train_recovery import ClassifierBC,AuditedSampler,repository_buffer,AttrDict,initialize,parameter_vector,save_checkpoint,reward


def successful_rows(run):
    folder=out/run
    valid={r["seed"] for r in json.loads((folder/"episodes.json").read_text()) if r["full"]}
    records={k:[] for k in sorted(valid)}
    for row in rows(folder/"steps.jsonl"):
        if row["seed"] in records:
            records[row["seed"]].append(row)
    return records


class HoldSampler:
    def __init__(self,first_hold,valid,early):
        self.first_hold=first_hold
        self.valid=valid
        self.early=early
        self.rng=np.random.RandomState(72702)
    def sample_her_transitions(self,episodes,batch_size):
        quarter=batch_size//4
        ep=np.r_[self.rng.randint(self.first_hold,size=batch_size-2*quarter),
                 self.rng.randint(30,self.first_hold,size=quarter),
                 self.rng.randint(self.first_hold,len(self.valid),size=quarter)]
        step=np.asarray([self.rng.choice(self.early[k] if batch_size-2*quarter<=i<batch_size-quarter else self.valid[k])
                         for i,k in enumerate(ep)])
        t={k:v[ep,step].copy() for k,v in episodes.items()}
        t["r"]=reward(t["ag_next"],t["g"],None)[:,None]
        return t


def run():
    target=out/"c4_hold"
    target.mkdir()
    groups,_=demos()
    groups.update(successful_rows("oracle-recovery-01"))
    first_hold=len(groups)
    hold=successful_rows("oracle-hold-recovery-01")
    assert len(hold)>=3
    groups.update(hold)
    initialize(72701,2)
    cfg=json.loads((repo/"2-Final/configs/protocol.json").read_text())
    cfg["experiment_her"]["buffer_capacity"]=len(groups)*50
    cfg["agent"]["actor_lr"]=.0003
    cfg["lp2_variant"]="C4-hold, fixed C4 normalizer, 1000 updates, 25% real transport and hold corrections"
    dims=dict(obs=19,goal=3,act=5,max_action=1.)
    sampler=AuditedSampler(SimpleNamespace(compute_reward=reward),cfg["experiment_her"],72702)
    pool=repository_buffer(dims,cfg,sampler)
    agent=ClassifierBC(dict(dims,act_rand_sampler=None),sampler,SimpleNamespace(**cfg["agent"]))
    initial=torch.load(str(out/"c4_classifier/actor.pt"),map_location="cpu",weights_only=True)
    agent.load_state_dict(initial["model"])
    for key,norm in (("observation",agent.o_norm),("goal",agent.g_norm)):
        norm.mean=initial["normalizers"][key]["mean"].numpy().copy()
        norm.std=initial["normalizers"][key]["std"].numpy().copy()
    valid=[]
    early=[]
    for rows_ in groups.values():
        assert len(rows_)==51
        obs=[r["observation"] for r in rows_]
        acts=np.array([r["action"] for r in rows_[1:]])
        pool.store_episode(AttrDict(obs=np.array([[r["observation"] for r in obs]]),
            ag=np.array([[r["achieved_goal"] for r in obs]]),g=np.array([[r["desired_goal"] for r in obs[:-1]]]),
            actions=acts[None],dones=np.array([[[int(r["truncated"])] for r in rows_[1:]]])))
        eligible=np.flatnonzero([r.get("teacher_action",True) and not r.get("perturbation_action",False) for r in rows_[1:]])
        assert len(eligible)>0
        valid.append(eligible)
        early.append(eligible[acts[eligible,4]<0][:2])
    pool.sample_func=HoldSampler(first_hold,valid,early)
    probe={k:v.numpy() for k,v in initial["probe"].items()}
    before=parameter_vector(agent.actor).clone()
    with (target/"updates.jsonl").open("x",buffering=1) as stream:
        for i in range(1000):
            loss=agent.update(None,pool)
            assert all(np.isfinite(v) for v in loss.values())
            stream.write(json.dumps(dict(update=i+1,**loss))+"\n")
    save_checkpoint(target/"actor.pt",agent,cfg,dims,probe,1000,0)
    (target/"integrity.json").write_text(json.dumps(dict(episodes=len(hold),updates=1000,
        new_teacher_rows=sum(len(v) for v in valid[first_hold:]),actor_delta=float(
        (parameter_vector(agent.actor)-before).abs().max())),indent=2))


if __name__=="__main__":
    run()

