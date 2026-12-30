"""Calibrate the repository Critic with frozen 72411 actor and historical normalization."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
import resource
import sys
import time

from dataset import OUT, PROTOCOL, ROOT
from ranking import assess, paired_rows, ranking
from baseline import np, torch, load, refs

REPO = ROOT.parent
sys.path.insert(0,str(REPO/"SurRoL_code/Benchmark/state_based/rl"))
from modules.critics import Critic
from modules.policies import DeterministicActor

CFG = json.loads((REPO/"2-Final/configs/protocol.json").read_text())["agent"]


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def state_dict(checkpoint, name):
    return {k[len(name)+1:]:v for k,v in checkpoint["model"].items() if k.startswith(name+".")}


def digest(tensors):
    h = hashlib.sha256()
    for k,v in sorted(tensors.items()):
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def memory(out,label,start):
    fields = {}
    for line in ("/proc/meminfo", "/proc/self/status"):
        with open(line) as stream:
            for row in stream:
                key, _, value = row.partition(":")
                if key in ("MemAvailable", "VmRSS", "RssAnon", "SwapFree", "Threads"):
                    fields[key] = int(value.split()[0])
    with (out/"offline-memory.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(label=label, elapsed_s=time.monotonic()-start,
            maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, **fields))+"\n")


class FrozenActor:
    def __init__(self):
        self.actor = DeterministicActor(22,5,CFG["hidden_dim"]).requires_grad_(False)
        self.actor.load_state_dict(state_dict(load(refs["T0"]), "actor"))
        start = load(ROOT/"runs/lp2/ddpgbc-t2-01/step_000000.pt")
        self.target = deepcopy(self.actor)
        self.target.load_state_dict(state_dict(start, "actor_target"))
        self.norm = start["normalizers"]
        self.mean, self.std = [torch.cat([self.norm[name][key] for name in ("observation","goal")])
                               for key in ("mean","std")]

    def normalize(self, xs):
        return ((torch.as_tensor(xs,dtype=torch.float32)-self.mean)/self.std).clamp(
            -CFG["norm_clip"], CFG["norm_clip"])

    def hashes(self):
        return dict(actor=digest(self.actor.state_dict()), actor_target=digest(self.target.state_dict()),
                    normalizer=digest({f"{key}/{name}":v for key,values in self.norm.items()
                                       for name,v in values.items()}))

    def arrays(self, rows):
        return dict(x=self.normalize([row["x"] for row in rows]),
                    action=torch.tensor([row["action"] for row in rows]),
                    next_x=self.normalize([row["next_x"] for row in rows]),
                    reward=torch.tensor([row["reward"] for row in rows]).reshape(-1,1),
                    mc=torch.tensor([row["mc"] for row in rows]).reshape(-1,1))


@torch.no_grad()
def td_target(target, next_x, next_action, reward):
    return (CFG["reward_scale"]*reward+CFG["discount"]*target(next_x,next_action)).clamp(
        -1/(1-CFG["discount"]),0)


def score(errors, ids):
    err = errors[ids]
    return dict(n=len(ids),mae=float(err.abs().mean()),rmse=float(err.square().mean().sqrt())) if len(ids) else dict(n=0)


@torch.no_grad()
def evaluate(critic,target,actor,rows,values,targets_next,oracle,branches):
    x, a = values["x"],values["action"]
    q = critic(x,a)
    q_target = target(x,a)
    td=td_target(target,values["next_x"],targets_next,values["reward"])
    phases = defaultdict(list)
    demo = defaultdict(list)
    for i,row in enumerate(rows):
        phases[row["phase"]].append(i)
        phases["success" if row["full"] else "failure"].append(i)
        if row["t"]==0:
            phases["initial"].append(i)
        if row["t"]>=45:
            phases["terminal5"].append(i)
    x_demo=actor.normalize([r["x"] for r in oracle])
    qd=target(x_demo,torch.tensor([r["action"] for r in oracle])).flatten()
    qp=target(x_demo,actor.actor(x_demo)).flatten()
    for i,row in enumerate(oracle):
        demo[row["phase"]].append(i)
    freeze=PROTOCOL["gate"]["q_bound_tolerance"]
    bounds=lambda v: dict(min=float(v.min()),max=float(v.max()),above_zero=float((v>0).float().mean()),
                         below_source_lower=float((v<-100).float().mean()),
                         allowed=bool(((v>=-100-freeze)&(v<=freeze)).all()))
    return dict(mc=score(q-values["mc"], list(range(len(q)))), td=score(q-td,list(range(len(q)))),
                target_mc=score(q_target-values["mc"],list(range(len(q)))),
                phases={stage:score(q-values["mc"],ids) for stage,ids in phases.items()},
                bounds=bounds(q), target_bounds=bounds(q_target),
                finite=bool(torch.isfinite(q).all() and torch.isfinite(q_target).all()),
                oracle={stage:dict(n=len(ids),active=float((qd[ids]>=qp[ids]).float().mean()),
                    dq=float((qd[ids]-qp[ids]).mean()),q_demo=float(qd[ids].mean()),q_actor=float(qp[ids].mean()))
                    for stage,ids in demo.items()},
                prediction=q.flatten().tolist(),td_target=td.flatten().tolist(),
                ranking=ranking(lambda states,actions: target(actor.normalize(states),
                                torch.tensor(actions)).flatten().tolist(),branches))


def run(score_only=False):
    torch.set_num_threads(2)
    torch.manual_seed(PROTOCOL["critic_seed"])
    init = Critic(27,CFG["hidden_dim"])
    actor=FrozenActor()
    before=actor.hashes()
    rows=read_jsonl(OUT/"value-transitions.jsonl")
    train=[r for r in rows if r["split"]=="train"]
    validation=[r for r in rows if r["split"]=="validation"]
    oracle=[r for r in rows if r["policy"]=="Oracle"]
    branches=paired_rows()
    output=OUT/"critics"
    output.mkdir(exist_ok=True)
    start=time.monotonic()
    memory(output,"start",start)
    training=actor.arrays(train)
    holdout=actor.arrays(validation)
    with torch.no_grad():
        next_train=actor.target(training["next_x"])
        next_val=actor.target(holdout["next_x"])
    layouts=defaultdict(list)
    for i,row in enumerate(train):
        layouts[row["layout"]].append(i)
    # Equal expected weight per layout. Repeated fixed starts share one weight.
    weight=np.array([1/len(layouts[row["layout"]]) for row in train])
    weight/=weight.sum()
    results={}
    for name in ("V0","V1","V2","V3"):
        critic=deepcopy(init)
        target=deepcopy(init).requires_grad_(False)
        optimizer=torch.optim.Adam(critic.parameters(),lr=CFG["critic_lr"])
        rng=np.random.RandomState(PROTOCOL["batch_seed"])
        results[name]=[]
        checkpoints=PROTOCOL["checkpoints"] if name!="V0" else [0]
        for i in range(checkpoints[-1]+1):
            if i in checkpoints:
                if score_only:
                    state=load(output/f"{name}-{i:04}.pt")
                    assert state["updates"]==i and state["frozen"]==before
                    critic.load_state_dict(state["critic"])
                    target.load_state_dict(state["critic_target"])
                summary=evaluate(critic,target,actor,validation,holdout,next_val,oracle,branches)
                summary["updates"]=i
                results[name].append(summary)
                if not score_only:
                    torch.save(dict(critic=critic.state_dict(),critic_target=target.state_dict(),
                    optimizer=optimizer.state_dict(),updates=i,frozen=before),output/f"{name}-{i:04}.pt")
                memory(output,f"{name}-{i:04}",start)
                print(name,i,summary["mc"]["mae"],summary["td"]["mae"],flush=True)
            if i==checkpoints[-1]:
                break
            if score_only:
                continue
            ix=rng.choice(len(train),128,replace=True,p=weight)
            mc = name=="V2" or (name=="V3" and i<PROTOCOL["mc_warm_updates"])
            label=training["mc"][ix] if mc else td_target(target,training["next_x"][ix],
                                                         next_train[ix],training["reward"][ix])
            predicted=critic(training["x"][ix],training["action"][ix])
            optimizer.zero_grad()
            (predicted-label).square().mean().backward()
            optimizer.step()
            with torch.no_grad():
                for src,dst in zip(critic.parameters(),target.parameters()):
                    dst.lerp_(src,CFG["soft_target_tau"])
        assert before==actor.hashes()
    gate=assess(results,before,actor.hashes())
    for path,payload in ((output/"metrics.json",dict(results=results,labels=[r["mc"] for r in validation],
                         validation=[dict(seed=r["seed"],step=r["t"],phase=r["phase"]) for r in validation])),
                         (ROOT/"reports/lp3/LP3_CRITIC_GATE.json",gate)):
        path.write_text(json.dumps(payload,indent=2,allow_nan=False))


if __name__=="__main__":
    run(score_only="--score-only" in sys.argv)
