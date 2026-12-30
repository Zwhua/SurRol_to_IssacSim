"""Small supervised adaptation of an independent 72411 Actor copy."""
import hashlib
import json
from types import SimpleNamespace

from audit_bc import repo,out,demos,np,torch
from train_ablations import BC,AuditedSampler,repository_buffer,AttrDict,initialize,parameter_vector,save_checkpoint,reward

initialize(72641,2)
dst=out/"t1-bc-01"
dst.mkdir()
cfg=json.loads((repo/"2-Final/configs/protocol.json").read_text())
cfg["experiment_her"].update(k=0,buffer_capacity=1500)
cfg["agent"]["actor_lr"]=.0001
cfg["lp2_track"]="T1 Actor-only warm-start; frozen historical normalizer; real Isaac Oracle labels; 100 updates"
history=repo/"2-Final/checkpoints/seed_72411/step_020000.pt"
cfg["source_sha256"]=hashlib.sha256(history.read_bytes()).hexdigest()
original=torch.load(str(history),map_location="cpu",weights_only=True)
dims=dict(obs=19,goal=3,act=5,max_action=1.)
sampler=AuditedSampler(SimpleNamespace(compute_reward=reward),cfg["experiment_her"],72643)
pool=repository_buffer(dims,cfg,sampler)
agent=BC(dict(dims,act_rand_sampler=None),sampler,SimpleNamespace(**cfg["agent"]))
agent.actor.load_state_dict({k[6:]:v for k,v in original["model"].items() if k.startswith("actor.")})
agent.actor_target.load_state_dict(agent.actor.state_dict())
for key,norm in (("observation",agent.o_norm),("goal",agent.g_norm)):
    norm.mean=original["normalizers"][key]["mean"].numpy().copy()
    norm.std=original["normalizers"][key]["std"].numpy().copy()
probe={k:v.numpy() for k,v in original["probe"].items()}
np.testing.assert_allclose(agent.get_action(probe),original["probe_action"].numpy(),rtol=0,atol=1e-5)
save_checkpoint(dst/"initial.pt",agent,cfg,dims,probe,0,0)
groups,_=demos()
for trace in groups.values():
    obs=[r["observation"] for r in trace]
    pool.store_episode(AttrDict(obs=np.array([[r["observation"] for r in obs]]),
        ag=np.array([[r["achieved_goal"] for r in obs]]),g=np.array([[r["desired_goal"] for r in obs[:-1]]]),
        actions=np.array([[r["action"] for r in trace[1:]]]),dones=np.array([[[int(r["truncated"])] for r in trace[1:]]])))
before=parameter_vector(agent.actor).clone()
with (dst/"updates.jsonl").open("x",buffering=1) as stream:
    for i in range(100):
        result=agent.update(None,pool)
        assert np.isfinite(result["bc_loss"])
        stream.write(json.dumps(dict(update=i+1,**result))+"\n")
        sampler.records.clear()
save_checkpoint(dst/"actor.pt",agent,cfg,dims,probe,100,0)
(dst/"integrity.json").write_text(json.dumps(dict(source_sha256=cfg["source_sha256"],
    actor_max_delta=float((parameter_vector(agent.actor)-before).abs().max()),updates=100,
    historical_checkpoint_keys=list(original),historical_critic_in_model=any(k.startswith("critic.") for k in original["model"]),
    normalizer_frozen=True,demo_transitions=1500),indent=2))

