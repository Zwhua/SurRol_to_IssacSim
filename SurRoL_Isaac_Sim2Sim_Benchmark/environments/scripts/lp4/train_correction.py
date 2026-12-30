"""Continue the selected BC policy using teacher labels from actual visited states."""
import json
import resource

from train_bc import build_dataset, metrics, np, torch, DeterministicActor, OUT
from analyze import raw

def run():
    torch.set_num_threads(2)
    torch.manual_seed(728984)
    (x,a),(v,b)=build_dataset()
    original=OUT/"bc"
    plan=json.loads((OUT/"correction-plan.json").read_text())
    mode=plan["base_policy"]
    classifier=mode=="bc_classifier"
    actor=DeterministicActor(22,5,256)
    with np.load(original/(mode+".npz"),allow_pickle=False) as prior:
        mean,std=prior["mean"].copy(),prior["std"].copy()
        weights={f"trunk.mlp.{i}.{key}":torch.from_numpy(prior[f"{key}{i}"].copy())
                 for i in (0,2,4,6) for key in ("weight","bias")}
    actor.load_state_dict(weights)
    correction_x,correction_a=[],[]
    visits={}
    for row in raw(OUT/"correction/steps.jsonl"):
        key=row["key"]
        if row["step"] and key in visits:
            prev=visits[key]
            correction_x.append(prev["observation"]+prev["desired_goal"])
            correction_a.append(row["teacher_action"])
        visits[key]=row["observation"]
    assert len(visits)==5 and len(correction_x)==250
    x=np.asarray(x,dtype=np.float32)
    a=np.asarray(a,dtype=np.float32)
    cx=np.asarray(correction_x,dtype=np.float32)
    ca=np.asarray(correction_a,dtype=np.float32)
    def norm(data):
        return torch.from_numpy(np.clip((data-mean)/std,-5,5).astype(np.float32))
    v,b=norm(v),torch.from_numpy(b)
    opt=torch.optim.Adam(actor.parameters(),lr=.0005)
    rng=np.random.RandomState(728985)
    with (original/"correction.jsonl").open("x",buffering=1) as log:
        for t in range(1,1001):
            oi,ci=rng.randint(len(x),size=64),rng.randint(len(cx),size=64)
            obs=norm(np.concatenate((x[oi],cx[ci])))
            target=torch.from_numpy(np.concatenate((a[oi],ca[ci])))
            logits=actor.trunk(obs)
            error=(torch.tanh(logits)-target).square()
            loss=error[:,:4].mean()+torch.nn.functional.binary_cross_entropy_with_logits(
                logits[:,4],(target[:,4]>=0).float()) if classifier else error.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if t in (1,100,250,500,1000):
                with torch.no_grad():
                    measurement=metrics(actor.trunk(v),b,classifier)
                log.write(json.dumps(dict(step=t,batch_loss=float(loss),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    **measurement))+"\n")
    torch.save(dict(actor=actor.state_dict(),optimizer=opt.state_dict(),mean=torch.from_numpy(mean),std=torch.from_numpy(std),
                    optimizer_steps=1000,base=mode),original/"correction.pt")
    arrays=dict(mean=mean,std=std,limit=np.array(5.))
    for i in (0,2,4,6):
        for label in ("weight","bias"):
            arrays[f"{label}{i}"]=actor.state_dict()[f"trunk.mlp.{i}.{label}"].numpy()
    np.savez(original/"correction.npz",**arrays)

if __name__=="__main__":
    run()
