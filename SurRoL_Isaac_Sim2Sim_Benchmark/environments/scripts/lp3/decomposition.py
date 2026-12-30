"""Matched offline actor updates with a single, frozen original T2 Critic initialization."""
from copy import deepcopy
import json
import time

from calibrate import (CFG, Critic, FrozenActor, OUT, PROTOCOL, ROOT, digest, load, memory,
                       np, read_jsonl, state_dict, torch)


def vector(parameters):
    return torch.cat([value.detach().flatten() for value in parameters])


def stage_metrics(actor,critic,obs,ref,rows):
    with torch.no_grad():
        action=actor(obs)
        error=action-ref
        q=critic(obs,action)-critic(obs,ref)
    groups={}
    for stage in ("all","approach","align","close","grasp","transport","hold"):
        ids=[i for i,row in enumerate(rows) if stage in ("all",row["phase"])]
        if not ids:
            continue
        groups[stage]=dict(n=len(ids),action_rmse=error[ids].square().mean(0).sqrt().tolist(),
            jaw_sign_changes=int(((action[ids,4]<0)!=(ref[ids,4]<0)).sum()),
            action_delta_l2=float(error[ids].norm(dim=1).mean()),mean_q_change=float(q[ids].mean()))
    return groups


def run():
    torch.set_num_threads(2)
    frozen=FrozenActor()
    initial=load(ROOT/"runs/lp2/ddpgbc-t2-01/step_000000.pt")
    critic=Critic(27,CFG["hidden_dim"]).requires_grad_(False)
    target=deepcopy(critic)
    critic.load_state_dict(state_dict(initial,"critic"))
    target.load_state_dict(state_dict(initial,"critic_target"))
    stores=dict(critic=digest(critic.state_dict()),target=digest(target.state_dict()),**frozen.hashes())
    rows=read_jsonl(OUT/"value-transitions.jsonl")
    # Use demonstrations for the matched update batches; probe disjoint T0 source episodes.
    demos=[row for row in rows if row["policy"]=="Oracle"]
    probes=[row for row in rows if row["split"]=="validation"]
    x=frozen.normalize([r["x"] for r in demos])
    a=torch.tensor([r["action"] for r in demos])
    xp=frozen.normalize([r["x"] for r in probes])
    with torch.no_grad():
        reference=frozen.actor(xp)
    base=vector(frozen.actor.parameters())
    output=OUT/"decomposition"
    output.mkdir(exist_ok=True)
    start=time.monotonic()
    memory(output,"start",start)
    results={}
    with (output/"substeps.jsonl").open("w",buffering=1) as log:
        for name in ("U0","U1","U2","U3"):
            actor=deepcopy(frozen.actor)
            actor.requires_grad_(name!="U0")
            parameters=tuple(actor.parameters())
            optimizer=torch.optim.Adam(parameters,lr=CFG["actor_lr"])
            rng=np.random.RandomState(PROTOCOL["batch_seed"])
            results[name]=[]
            for t in range(51):
                if t in (0,10,50):
                    results[name].append(dict(scheduled=t,actor_steps=0 if name=="U0" else t,
                        parameter_delta=float((vector(parameters)-base).norm()),
                        metrics=stage_metrics(actor,critic,xp,reference,probes)))
                    if t and name!="U0":
                        torch.save(dict(actor=actor.state_dict(),optimizer=optimizer.state_dict(),
                            actor_steps=t, frozen=stores),output/f"{name}-{t}.pt")
                        arrays={attr:value.numpy() for attr,value in (("mean",frozen.mean),("std",frozen.std))}
                        arrays["limit"]=np.array(CFG["norm_clip"])
                        for i in (0,2,4,6):
                            for key in ("weight","bias"):
                                arrays[f"{key}{i}"]=actor.state_dict()[f"trunk.mlp.{i}.{key}"].numpy()
                        np.savez(output/f"{name}-{t}.npz",**arrays)
                if t==50 or name=="U0":
                    continue
                ix=rng.randint(len(x),size=128)
                act=actor(x[ix])
                rl=-critic(x[ix],act).mean()
                with torch.no_grad():
                    mask=(target(x[ix],a[ix])>=target(x[ix],act)).float()
                bc_per_item=(act-a[ix]).square().mean(1,keepdim=True)
                full_bc=bc_per_item.mean()
                gated=(mask*bc_per_item).mean()
                regularizer=act.square().mean()
                selected={"U1":full_bc,"U2":rl+regularizer,"U3":rl+5*gated+regularizer}[name]
                g_rl=vector(torch.autograd.grad(rl,parameters,retain_graph=True))
                g_bc=vector(torch.autograd.grad(gated,parameters,retain_graph=True))
                before=vector(parameters)
                optimizer.zero_grad()
                selected.backward()
                optimizer.step()
                assert all(int(state["step"])==t+1 for state in optimizer.state.values())
                log.write(json.dumps(dict(group=name,actor_step=t+1,mask=float(mask.mean()),
                    rl_norm=float(g_rl.norm()),raw_bc_norm=float(g_bc.norm()),
                    weighted_bc_norm=float((5*g_bc).norm()),
                    cosine=float(torch.nn.functional.cosine_similarity(g_rl,g_bc,dim=0)) if g_bc.norm()>0 else None,
                    adam_delta=float((vector(parameters)-before).norm())),allow_nan=False)+"\n")
            memory(output,name,start)
    assert stores==dict(critic=digest(critic.state_dict()),target=digest(target.state_dict()),**frozen.hashes())
    (output/"metrics.json").write_text(json.dumps(dict(groups=results,frozen=stores),indent=2))


if __name__=="__main__":
    run()
