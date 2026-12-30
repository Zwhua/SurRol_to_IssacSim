"""Train original-architecture BC on real Oracle recovery states."""
import json
import sys
from types import SimpleNamespace
from audit_bc import root,repo,out,demos,features,score,predictor,memory,np,torch,rows
from train_ablations import BC,AuditedSampler,repository_buffer,AttrDict,initialize,parameter_vector,save_checkpoint,reward


class ClassifierBC(BC):
    def update_actor(self, obs, action):
        import torch.nn.functional as F
        raw=self.actor.trunk(obs)
        regression=(torch.tanh(raw[:,:4])-action[:,:4]).square().mean()
        classification=F.binary_cross_entropy_with_logits(-raw[:,4],(action[:,4]<0).float())
        loss=regression+0.2*classification
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()
        return dict(bc_loss=loss.item(),motion_mse=regression.item(),jaw_bce=classification.item())


class RecoverySampler:
    def __init__(self, valid, count_original, close_steps=None):
        self.valid=valid
        self.count_original=count_original
        self.close_steps=close_steps
        self.rng=np.random.RandomState(72693)
    def sample_her_transitions(self,episodes,batch_size):
        # Sample original and augmented episodes equally, with explicit exclusion of the physical perturbation action.
        first=self.rng.randint(self.count_original,size=batch_size//2)
        latter=self.rng.randint(self.count_original,len(self.valid),size=batch_size-len(first))
        ep=np.r_[first,latter]
        step=np.array([self.rng.choice(self.valid[e]) for e in ep])
        if self.close_steps is not None:
            focused=np.arange(batch_size//2,3*batch_size//4)
            step[focused]=[self.rng.choice(self.close_steps[ep[i]]) for i in focused]
        t={k:v[ep,step].copy() for k,v in episodes.items()}
        t["r"]=reward(t["ag_next"],t["g"],None)[:,None]
        return t


def run():
    classifier=len(sys.argv)>1 and sys.argv[1]=="classifier"
    dst=out/("c4_classifier" if classifier else "c5_recovery")
    dst.mkdir()
    groups,original=demos()
    original_count=len(groups)
    run=out/"oracle-recovery-01"
    scores=json.loads((run/"episodes.json").read_text())
    good={r["seed"] for r in scores if r["full"]}
    added={seed:[] for seed in sorted(good)}
    for r in rows(run/"steps.jsonl"):
        if r["seed"] in added:
            added[r["seed"]].append(r)
    assert len(added)>=3
    groups.update(added)
    initialize(72501,2)
    cfg=json.loads((repo/"2-Final/configs/protocol.json").read_text())
    cfg["experiment_her"]["buffer_capacity"]=len(groups)*50
    cfg["lp2_variant"]="recovery, original goals, balanced original versus real augmented episodes"
    env=SimpleNamespace(compute_reward=reward)
    dims=dict(obs=19,goal=3,act=5,max_action=1.)
    sampler=AuditedSampler(env,cfg["experiment_her"],72503)
    buffer=repository_buffer(dims,cfg,sampler)
    model_class=ClassifierBC if classifier else BC
    cfg["lp2_jaw_head"]="binary classification, 25% real augmented first two closed actions" if classifier else "continuous regression"
    agent=model_class(dict(dims,act_rand_sampler=None),sampler,SimpleNamespace(**cfg["agent"]))
    valid=[]
    close_steps=[]
    for trace in groups.values():
        assert len(trace)==51 and trace[-1]["truncated"]
        obs=[r["observation"] for r in trace]
        actions=np.array([r["action"] for r in trace[1:]])
        sample=AttrDict(obs=np.array([[r["observation"] for r in obs]]),ag=np.array([[r["achieved_goal"] for r in obs]]),
                        g=np.array([[r["desired_goal"] for r in obs[:-1]]]),actions=actions[None],
                        dones=np.array([[[int(r["truncated"])] for r in trace[1:]]]))
        buffer.store_episode(sample)
        agent.update_normalizer(sample)
        valid.append(np.flatnonzero([not r.get("perturbation_action",False) for r in trace[1:]]))
        close_steps.append(np.flatnonzero(actions[:,4]<0)[:2])
    sampler.records.clear()
    buffer.sample_func=RecoverySampler(valid,original_count,close_steps if classifier else None)
    p={k:np.asarray(v) for k,v in next(iter(groups.values()))[0]["observation"].items()}
    with (dst/"updates.jsonl").open("x",buffering=1) as logs:
        for i in range(2000):
            result=agent.update(None,buffer)
            assert np.isfinite(result["bc_loss"])
            logs.write(json.dumps(dict(update=i+1,**result))+"\n")
    save_checkpoint(dst/"actor.pt",agent,cfg,dims,p,2000,0)
    x=np.array([features(row[2]) for row in original])
    y=np.array([row[3] for row in original])
    predict=predictor(dst/"actor.pt")
    candidates=[p for tracks in added.values() for p in tracks if p.get("perturbation_action")]
    (dst/"offline_metrics.json").write_text(json.dumps(dict(teacher=score(predict(x),y),
        original_episodes=original_count,recovery_episodes=len(added),collected_episodes=len(scores),
        excluded_perturbation_actions=len(candidates),updates=2000),indent=2))


if __name__=="__main__":
    run()



