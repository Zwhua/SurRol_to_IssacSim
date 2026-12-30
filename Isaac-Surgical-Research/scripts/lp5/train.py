"""Supervised adaptation, matched data scaling, and isolated jaw supervision."""
import sys
import time
import resource
from common5 import *
from audit import models,forward

sys.path[:0]=[str(REPO/"1A/.deps"),str(REPO/"SurRoL_code/Benchmark/state_based/rl")]
import torch
from modules.policies import DeterministicActor

def dataset(rr,choose=lambda pre,row:True,action="action"):
    x,y=[],[]
    for group in rr:
        for before,after in zip(group,group[1:]):
            if choose(before,after):
                x.append(features(before["observation"]))
                y.append(after[action])
    return np.array(x,dtype=np.float32).reshape(-1,22),np.array(y,dtype=np.float32).reshape(-1,5)

def parts():
    old=traces(OLD/"demonstrations/steps.jsonl")
    split=read(ROOT/"reports/lp4/LP4_DATA_SPLIT.json")
    return dataset(old[k] for k in split["train"]),dataset(old[k] for k in split["validation"])

def parameters(path):
    with np.load(path) as f:
        return {k:f[k] for k in f.files}

def network(initial):
    actor=DeterministicActor(22,5,256)
    if initial is not None:
        weights={f"trunk.mlp.{i}.{k}":torch.from_numpy(initial[f"{k}{i}"]) for i in (0,2,4,6) for k in ("weight","bias")}
        actor.load_state_dict(weights)
    return actor

def export(name,actor,normal):
    arrays={k:normal[k] for k in ("mean","std","limit")}
    arrays.update({f"{k}{i}":actor.state_dict()[f"trunk.mlp.{i}.{k}"].numpy() for i in (0,2,4,6) for k in ("weight","bias")})
    np.savez(OUT/"models"/(name+".npz"),**arrays)

def fit(name,data,val,steps,lr,init=None,extras=(),jaw_only=False):
    torch.manual_seed(CFG["seed"])
    rng=np.random.RandomState(CFG["seed"])
    x,a=data
    normal=init or dict(mean=x.mean(0),std=np.maximum(x.std(0),.01),limit=np.array(5.))
    xt=lambda x:torch.from_numpy(np.clip((x-normal["mean"])/normal["std"],-normal["limit"],normal["limit"]).astype(np.float32))
    actor=network(init)
    weights_before=[p.detach().clone() for p in actor.parameters()]
    ref_x=xt(val[0])
    with torch.no_grad(): ref=actor(ref_x)
    features0=xt(x)
    target=torch.from_numpy(a)
    prepared=[(xt(xx),torch.from_numpy(yy),w) for xx,yy,w in extras]
    if jaw_only:
        for p in actor.parameters():p.requires_grad_(False)
        head=actor.trunk.mlp[6]
        head.weight.requires_grad_(True)
        head.bias.requires_grad_(True)
    opt=torch.optim.Adam(filter(lambda p:p.requires_grad,actor.parameters()),lr=lr)
    results=[]
    start=time.monotonic()
    for i in range(1,max(steps)+1):
        ix=rng.randint(len(x),size=128)
        raw=actor.trunk(features0[ix])
        if jaw_only:
            loss=torch.nn.functional.binary_cross_entropy_with_logits(raw[:,4],(target[ix,4]>=0).float())
        else:
            loss=(raw.tanh()-target[ix]).square().mean()
        for xx,yy,w in prepared:
            j=rng.randint(len(xx),size=128)
            loss=loss+w*(actor(xx[j])-yy[j]).square().mean()
        opt.zero_grad()
        loss.backward()
        if jaw_only:
            head.weight.grad[:4].zero_()
            head.bias.grad[:4].zero_()
        opt.step()
        if i in steps:
            with torch.no_grad():
                v=actor(ref_x)
                d=v-ref
                if jaw_only:
                    assert torch.equal(v[:,:4],ref[:,:4])
                results.append(dict(updates=i,loss=float(loss),heldout_mse=(v-torch.from_numpy(val[1])).square().mean(0).tolist(),
                    action_drift_rms=d.square().mean(0).sqrt().tolist(),jaw_flips=int(((v[:,4]<0)!=(ref[:,4]<0)).sum()),
                    weight_delta=float(sum((x-y).square().sum() for x,y in zip(actor.parameters(),weights_before)).sqrt()),
                    elapsed_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            export(f"{name}-{i}",actor,normal)
    return results

def phase_logs(mode):
    output={}
    for d in sorted(OUT.glob(mode+"-*")):
        e=d/"episodes.jsonl"
        t=d/"steps.jsonl"
        if not e.exists() or not t.exists():continue
        group={}
        for r in rows(t):group.setdefault(r["key"],[]).append(r)
        for r in rows(e):
            k=r["policy"]+":"+r["layout"]
            assert len(group[k])==51
            output[k]=(r,group[k])
    return output

def run(mode):
    torch.set_num_threads(2)
    path=OUT/"models"
    path.mkdir(exist_ok=True)
    base,val=parts()
    init=parameters(models["M0"])
    if mode=="phase1":
        res=fit("M1",base,val,CFG["m1_updates"],CFG["m1_lr"],init)
        # Conservative tie-break: lowest frozen-policy action displacement on held-out probes.
        pick=min(res,key=lambda r:sum(x*x for x in r["action_drift_rms"]))
        chosen=path/f"M1-{pick['updates']}.npz"
        (path/"M1.npz").write_bytes(chosen.read_bytes())
        save(OUT/"phase1-training.json",dict(candidates=res,selected=pick["updates"],rule="min held-out fixed-probe M0 action drift"))
        return
    logs=phase_logs("phase1")
    history=OUT/"phase2-training.json"
    results=read(history) if history.exists() else {}
    model_names=list(results)
    def add(name,data,val,steps,lr,init=None,extras=(),jaw_only=False):
        if name in results and (path/(name+".npz")).exists():
            return
        results[name]=fit(name,data,val,[steps],lr,init,extras,jaw_only)
        (path/(name+".npz")).write_bytes((path/f"{name}-{steps}.npz").read_bytes())
        if name not in model_names:model_names.append(name)
        save(OUT/"phase2-training.json",results)
    correction=[seq for key,(r,seq) in logs.items() if r["policy"]=="correction" and r["full"]]
    corr=dataset(correction,lambda p,r:not r["teacher_control"],"teacher_action")
    anchor=dataset(seq for key,(r,seq) in logs.items() if r["policy"]=="anchor" and r["full"])
    m0={r["layout"]:r["full"] for r in rows(OLD/"policies/episodes.jsonl") if r["policy"]=="historical_trained"}
    m1={r["layout"]:r["full"] for r,_ in logs.values() if r["policy"]=="M1"}
    save(OUT/"new-data-summary.json",dict(
        correction_attempts=sum(r["policy"]=="correction" for r,_ in logs.values()),
        recovery_episodes=len(correction),eligible_actor_rows=len(corr[0]),anchor_rows=len(anchor[0]),
        demo_success=sum(r["policy"]=="demo" and r["full"] for r,_ in logs.values())))
    if len(corr[0]):
        add("M2",base,val,CFG["m2_steps"],CFG["m1_lr"],init,[(corr[0],corr[1],1.)])
        if any(m0[k] and not v for k,v in m1.items()) and len(anchor[0]):
            add("M3",base,val,CFG["m2_steps"],CFG["m1_lr"],init,[(corr[0],corr[1],1.),(anchor[0],anchor[1],CFG["anchor_weight"])])
    demos=dataset(seq for r,seq in logs.values() if r["policy"]=="demo" and r["full"])
    if len(demos[0])>=1500:
        expanded=tuple(np.concatenate((a,b)) for a,b in zip(base,demos))
        add("M4base",base,val,CFG["m4_steps"],.001)
        add("M4",expanded,val,CFG["m4_steps"],.001)
        if len(corr[0]):
            add("M4corr",expanded,val,CFG["m4_steps"],.001,extras=[(corr[0],corr[1],1.)])
    # LP4 continuous aligned in 24/30, joint classifier aligned in 3/30.
    add("M5",base,val,CFG["m5_steps"],.001,parameters(models["BC"]),jaw_only=True)
    save(OUT/"phase2-models.json",model_names)
    save(OUT/"phase2-input-count.json",len(logs))

if __name__=="__main__":
    run(sys.argv[1])
