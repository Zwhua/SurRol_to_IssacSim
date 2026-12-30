"""Post-update Q diagnostics on actual source Oracle and online Isaac trajectories."""
import json
import sys
from collections import defaultdict
from audit_bc import root,repo,out,demos,rows,features,predictor,np,torch

sys.path.insert(0,str(repo/"SurRoL_code/Benchmark/state_based/rl"))
from modules.policies import DeterministicActor
from modules.critics import Critic


def get_network(model,prefix,net):
    net.load_state_dict({k[len(prefix):]:v for k,v in model.items() if k.startswith(prefix)})
    return net.eval()


def normalize(obs,state):
    norms=state["normalizers"]
    mean=np.r_[norms["observation"]["mean"].numpy(),norms["goal"]["mean"].numpy()]
    std=np.r_[norms["observation"]["std"].numpy(),norms["goal"]["std"].numpy()]
    return torch.tensor(np.clip((np.array(obs)-mean)/std,-5,5),dtype=torch.float32)


def critic_report(folder,filename,demonstrations):
    path=out/folder
    checkpoint=path/filename
    if not checkpoint.exists():
        return None
    data=torch.load(str(checkpoint),map_location="cpu",weights_only=True)
    old=predictor(path/"step_000000.pt")
    new=predictor(checkpoint)
    model=data["model"]
    actor=get_network(model,"actor.",DeterministicActor(22,5,256))
    q=get_network(model,"critic.",Critic(27,256))
    target=get_network(model,"critic_target.",Critic(27,256))
    groups=defaultdict(list)
    for item in rows(path/"steps.jsonl"):
        groups[item["seed"]].append(item)
    metrics=list(rows(path/"task_metrics.jsonl"))
    category=defaultdict(list)
    for ep,trial in enumerate(groups.values()):
        m=metrics[ep*50:ep*50+50]
        returns=np.zeros(50)
        carry=0.
        for i in range(49,-1,-1):
            carry=trial[i]["reward"]+.99*carry
            returns[i]=carry
        name="online_full" if all(x["stable"] for x in m[-5:]) else "online_failed"
        for i in range(1,50):
            category[name].append((features(trial[i-1]["observation"]),trial[i]["action"],returns[i]))
    for _,_,obs,action,next_row in demonstrations:
        tag="demo_hold" if next_row["stable"] else "demo_transport" if next_row["needle_lifted"] else "demo_approach"
        category[tag].append((features(obs),action,None))
    result={}
    for k,v in category.items():
        x=np.asarray([r[0] for r in v])
        state=normalize(x,data)
        acted=torch.tensor([r[1] for r in v],dtype=torch.float32)
        with torch.no_grad():
            current=actor(state)
            q_real=q(state,acted).numpy()
            q_cur=q(state,current).numpy()
            filter_result=(target(state,acted)>=target(state,current)).float().mean().item()
        result[k]=dict(n=len(v),q_recorded_mean=float(q_real.mean()),q_actor_mean=float(q_cur.mean()),
            target_filter_rate=filter_result,mean_action_abs_change=np.abs(old(x)-new(x)).mean(axis=0).tolist(),
            realized_discounted_return=None if v[0][2] is None else float(np.mean([r[2] for r in v])))
    subset=category["demo_approach"][::4]+category["demo_transport"][::4]+category["demo_hold"][::4]
    s=normalize([r[0] for r in subset],data)
    expert=torch.tensor([r[1] for r in subset],dtype=torch.float32)
    act=actor(s)
    with torch.no_grad():
        mask=(target(s,expert)>=target(s,act)).float()
    rl=torch.autograd.grad(-q(s,act).mean(),tuple(actor.parameters()),retain_graph=True)
    bc=torch.autograd.grad(5*(mask*(act-expert).square().mean(dim=1,keepdim=True)).mean(),tuple(actor.parameters()))
    u=torch.cat([t.flatten() for t in rl]); v=torch.cat([t.flatten() for t in bc])
    result["posthoc_gradient"]=dict(rl_l2=float(u.norm()),bc_l2=float(v.norm()),
        cosine=float(torch.nn.functional.cosine_similarity(u,v,dim=0)),active=float(mask.mean()))
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    _,records=demos()
    result={}
    for name,file in (("ddpgbc-scratch-01","step_001000.pt"),("ddpgbc-t2-01","step_000250.pt"),
                      ("ddpgbc-bcinit-01","step_000250.pt")):
        value=critic_report(name,file,records)
        if value is not None:
            result[name]=value
    (out/"critic-diagnostics.json").write_text(json.dumps(result,indent=2))

