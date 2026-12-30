"""Matched continuous and classified-jaw imitation on distinct actual Isaac layouts."""
import json
import resource
import sys
import time

from demo_data import build_dataset
from layouts import OUT, ROOT, np

repo=ROOT.parent
sys.path[:0]=[str(repo/"1A/.deps"),str(repo/"SurRoL_code/Benchmark/state_based/rl")]
import torch
from modules.policies import DeterministicActor

def metrics(raw, target, classifier):
    predictions=torch.tanh(raw)
    errors=(predictions-target).square().mean(0)
    truth=target[:,4]<0
    closed=raw[:,4]<0
    jaw=torch.nn.functional.binary_cross_entropy_with_logits(raw[:,4],truth.logical_not().float()) if classifier else errors[4]
    return dict(total=float(errors[:4].mean()+jaw if classifier else errors.mean()),xyz=float(errors[:3].mean()),yaw=float(errors[3]),
        jaw=float(jaw),close_recall=float(closed[truth].float().mean()),open_recall=float((~closed[~truth]).float().mean()))

def run():
    assert json.loads((ROOT/"reports/lp4/LP4_ORACLE_GATE.json").read_text())["release"]
    torch.set_num_threads(2)
    (x,a),(v,b)=build_dataset()
    mean=x.mean(0)
    std=np.maximum(x.std(0),.01)
    def norm(data):
        return torch.from_numpy(np.clip((data-mean)/std,-5,5).astype(np.float32))
    x,v=norm(x),norm(v)
    a,b=torch.from_numpy(a),torch.from_numpy(b)
    assert (a[:,4]<0).any() and (a[:,4]>=0).any() and (b[:,4]<0).any() and (b[:,4]>=0).any()
    destination=OUT/"bc"
    destination.mkdir(exist_ok=True)
    for classifier in (False,True):
        torch.manual_seed(728960)
        rng=np.random.RandomState(728961)
        name="bc_classifier" if classifier else "bc_continuous"
        actor=DeterministicActor(22,5,256)
        optimizer=torch.optim.Adam(actor.parameters(),lr=.001)
        started=time.monotonic()
        with (destination/(name+".jsonl")).open("w",buffering=1) as log:
            for step in range(1,2001):
                ids=rng.randint(len(x),size=128)
                raw_output=actor.trunk(x[ids])
                predicted=torch.tanh(raw_output)
                regression=(predicted-a[ids]).square()
                if classifier:
                    loss=regression[:,:4].mean()+torch.nn.functional.binary_cross_entropy_with_logits(
                        raw_output[:,4],(a[ids,4]>=0).float())
                else:
                    loss=regression.mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if step in (1,100,250,500,1000,1500,2000):
                    with torch.no_grad():
                        vals=metrics(actor.trunk(v),b,classifier)
                    log.write(json.dumps(dict(step=step,batch_loss=float(loss),elapsed_s=time.monotonic()-started,
                        learner_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**vals))+"\n")
            torch.save(dict(actor=actor.state_dict(),optimizer=optimizer.state_dict(),
                            mean=torch.from_numpy(mean),std=torch.from_numpy(std),optimizer_steps=2000),
                       destination/(name+".pt"))
            arrays=dict(mean=mean,std=std,limit=np.array(5.))
            for i in (0,2,4,6):
                for f in ("weight","bias"):
                    arrays[f"{f}{i}"]=actor.state_dict()[f"trunk.mlp.{i}.{f}"].numpy()
            np.savez(destination/(name+".npz"),**arrays)

if __name__=="__main__":
    run()
