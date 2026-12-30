"""Low-memory DDPGBC worker. The simulator remains the frozen LP1 implementation."""
import hashlib
import json
from pathlib import Path
import random
import resource
import sys
import time
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lp2"))
from audit_bc import root,repo,demos,np,torch

sys.path[:0]=[str(repo/p) for p in ("1A","1B","1B-HER","2C-NeedlePick-Demo")]
from common import initialize,parameter_vector,save_checkpoint
from her_replay import AuditedSampler,repository_buffer
from method import InspectedDDPGBC
from utils.general_utils import AttrDict


def rpc(name,value):
    print("@@"+json.dumps([name,value]),flush=True)
    line=sys.stdin.readline()
    if not line:
        raise RuntimeError("Windows Kit bridge exited")
    return json.loads(line)


def mem(path,stage):
    fields={}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:","RssAnon:","Threads:")):
            key,val=line.split(":",1)
            fields[key]=int(val.split()[0])
    fields["ru_maxrss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with path.open("a",buffering=1) as handle:
        handle.write(json.dumps(dict(stage=stage,**fields))+"\n")


def reward(a,g,info):
    return (np.linalg.norm(a-g,axis=-1)<.025).astype(np.float32)-1


def replay(dims, cfg, sampler, capacity, role):
    local=dict(cfg,experiment_her=dict(cfg["experiment_her"],buffer_capacity=capacity))
    buffer=repository_buffer(dims,local,sampler)
    buffer.buffers={k:np.empty(v.shape,dtype=np.float32) for k,v in buffer.buffers.items()}
    buffer.source=role
    return buffer


def pack(obs,actions):
    return AttrDict(obs=np.asarray([[r["observation"] for r in obs]]),
                    ag=np.asarray([[r["achieved_goal"] for r in obs]]),
                    g=np.asarray([[r["desired_goal"] for r in obs[:-1]]]),
                    actions=np.asarray([actions]),
                    dones=np.asarray([[[int(i==49)] for i in range(50)]]))


class TraceDDPGBC(InspectedDDPGBC):
    def bind_trace(self,out,demos):
        cases=next(iter(demos.values()))
        ts=self._preproc_inputs
        self.probes=torch.cat([ts(np.array(cases[i]["observation"]["observation"]),
            np.array(cases[i]["observation"]["desired_goal"])) for i in (0,4,12,30,46)])
        self.trace_path=out/"actor_substeps.jsonl"

    def update_actor(self, obs, action, is_demo=False):
        predicted=self.actor(obs)
        rl=-self.critic(obs,predicted).mean()
        regularizer=predicted.square().mean()
        with torch.no_grad():
            mask=(self.critic_target(obs,action)>=self.critic_target(obs,predicted)).float() if is_demo else torch.zeros((len(obs),1))
        bc=(mask*(predicted-action).square().mean(1,keepdim=True)).mean()
        parameters=tuple(self.actor.parameters())
        g_rl=torch.autograd.grad(rl,parameters,retain_graph=True)
        g_bc=torch.autograd.grad(bc,parameters,retain_graph=True)
        g_combined=torch.autograd.grad(rl+float(self.aux_weight)*bc+regularizer,parameters)
        flat=lambda g:torch.cat([x.flatten() for x in g])
        rv,bv=flat(g_rl),flat(g_bc)
        before=parameter_vector(self.actor).clone()
        critic_before=parameter_vector(self.critic).clone()
        with torch.no_grad():
            first=self.actor(self.probes).tolist()
        result=super().update_actor(obs,action,is_demo)
        with torch.no_grad():
            following=self.actor(self.probes).tolist()
        assert torch.equal(critic_before,parameter_vector(self.critic))
        info=dict(actor_step=int(self.audit["rl_actor"]),batch="demo" if is_demo else "online",
                  raw_bc_norm=float(bv.norm()),weighted_bc_norm=float(bv.norm()*self.aux_weight),
                  rl_norm=float(rv.norm()),combined_norm=float(flat(g_combined).norm()),
                  cosine=float(torch.nn.functional.cosine_similarity(rv,bv,dim=0)) if bv.norm()>0 else None,
                  layer_rl_norm=[float(x.norm()) for x in g_rl],layer_bc_norm=[float(x.norm()) for x in g_bc],
                  adam_delta_l2=float((before-parameter_vector(self.actor)).norm()),mask=float(mask.mean()),
                  probe_before=first,probe_after=following)
        with self.trace_path.open("a") as f:
            f.write(json.dumps(info,allow_nan=False)+"\n")
        return result



def run(out,track,budget,cycles,initial):
    cfg=json.loads((repo/"2-Final/configs/protocol.json").read_text())
    cfg.update(track=track,env_budget=budget,learner_cycles_per_episode=cycles,threads=2,
               online_capacity=budget,demo_capacity=1500,replay_dtype="float32",
               initial_checkpoint=str(initial or ""),normalizer_frozen=bool(initial),warmup_steps=50)
    initialize(72601,2)
    memfile=out/"learner-memory.jsonl"
    mem(memfile,"torch_only")
    dims=dict(obs=19,goal=3,act=5,max_action=1.)
    sampler=AuditedSampler(SimpleNamespace(compute_reward=reward),cfg["experiment_her"],72603)
    rng=np.random.RandomState(72602)
    agent=TraceDDPGBC(dict(dims,act_rand_sampler=lambda:rng.uniform(-1,1,5)),sampler,cfg["agent"])
    demo=replay(dims,cfg,sampler,1500,"demo")
    groups, transitions=demos()
    del transitions

    for trajectory in groups.values():
        episode=pack([r["observation"] for r in trajectory],[r["action"] for r in trajectory[1:]])
        demo.store_episode(episode)
        if not initial:
            agent.update_normalizer(episode)

    sampler.records.clear()
    mem(memfile,"demo_loaded")
    online=replay(dims,cfg,sampler,budget,"online")
    if initial:
        contents=initial.read_bytes()
        cfg["initial_sha256"]=hashlib.sha256(contents).hexdigest()
        del contents
        state=torch.load(str(initial),map_location="cpu",weights_only=True)
        agent.actor.load_state_dict({k[len("actor."):]:v for k,v in state["model"].items() if k.startswith("actor.")})
        agent.actor_target.load_state_dict(agent.actor.state_dict())
        for key,norm in (("observation",agent.o_norm),("goal",agent.g_norm)):
            norm.mean=state["normalizers"][key]["mean"].numpy().copy()
            norm.std=state["normalizers"][key]["std"].numpy().copy()
        del state
    agent.bind_trace(out,groups)
    del groups
    (out/"replay-layout.json").write_text(json.dumps({b.source:{k:dict(shape=list(v.shape),dtype=str(v.dtype),bytes=v.nbytes)
        for k,v in b.buffers.items()} for b in (online,demo)},indent=2))
    (out/"effective_config.json").write_text(json.dumps(cfg,indent=2))
    mem(memfile,"online_allocated")
    modules=("actor","critic","actor_target","critic_target")
    before={name:parameter_vector(getattr(agent,name)).clone() for name in modules}
    started=time.monotonic()
    cycles_done=0
    with (out/"steps.jsonl").open("x",buffering=1) as actions_file, (out/"updates.jsonl").open("x",buffering=1) as updates:
        for ep in range(budget//50):
            seed=7260100+ep
            first=rpc("reset",seed)
            obs=[{k:np.asarray(v) for k,v in first.items()}]
            rewards=[]
            actions=[]
            if ep==0:
                save_checkpoint(out/"step_000000.pt",agent,cfg,dims,obs[-1],0,0)
            for t in range(50):
                act=rng.uniform(-1,1,5) if ep==0 and not initial else agent.get_action(obs[-1],noise=True)
                next_obs,r,term,trunc=rpc("step",act.tolist())
                assert not term and trunc==(t==49)
                actions.append(act)
                rewards.append(r)
                obs.append({k:np.array(v) for k,v in next_obs.items()})
                actions_file.write(json.dumps(dict(seed=seed,step=t+1,action=act.tolist(),reward=r,observation=next_obs))+"\n")
            episode=pack(obs,actions)
            online.store_episode(episode)
            if not initial:
                agent.update_normalizer(episode)
            sampler.records.clear()
            for _ in range(cycles):
                agent.row={}
                loss=agent.update(online,demo)
                cycle_draws=sampler.records
                assert len(cycle_draws)==2
                assert all(np.isfinite(v) for v in {**loss,**agent.row}.values())
                cycles_done+=1
                # The source method computes the demo mask with the target critic.
                updates.write(json.dumps(dict(cycle=cycles_done,env_steps=(ep+1)*50,
                    online_size=online.n_transitions_stored,demo_size=demo.n_transitions_stored,
                    batch_size=cfg["batch_size"],online_relabels=int((cycle_draws[0][:,2]>=0).sum()),
                    demo_relabels=int((cycle_draws[1][:,2]>=0).sum()),**agent.row))+"\n")
                if cycles_done in (1,5,10,25,50):
                    mem(memfile,f"after_cycle_{cycles_done}")
                cycle_draws.clear()
                if cycles_done in (1,5,10,25,50):
                    save_checkpoint(out/f"actor_updates_{cycles_done*2:04d}.pt",agent,cfg,dims,obs[-1],cycles_done*2,(ep+1)*50)
            save_checkpoint(out/f"step_{(ep+1)*50:06d}.pt",agent,cfg,dims,obs[-1],cycles_done*2,(ep+1)*50)
            with (out/"training_episodes.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(seed=seed,env_steps=(ep+1)*50,reward=sum(rewards),cycles=cycles_done))+"\n")
    delta={name:float((parameter_vector(getattr(agent,name))-before[name]).abs().max()) for name in modules}
    assert all(v>0 for v in delta.values())
    assert agent.audit["critic"]==agent.audit["rl_actor"]==2*cycles_done
    (out/"integrity.json").write_text(json.dumps(dict(track=track,env_steps=budget,learner_cycles=cycles_done,actor_updates=agent.audit["rl_actor"],
        critic_updates=agent.audit["critic"],target_updates=cycles_done,bc_updates=agent.audit["bc_actor"],
        bc_effective=agent.audit["bc_effective"],network_delta=delta,wall_s=time.monotonic()-started),indent=2))
    mem(memfile,"training_complete")
    rpc("done",None)


if __name__=="__main__":
    out=root/"runs/lp3"/sys.argv[1]
    run(out,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),repo/sys.argv[5] if sys.argv[5]!="none" else None)



