"""Validate and score the previously trained local artifacts without starting PyTorch."""
from collections import OrderedDict
import io
import pickle
import json
from zipfile import ZipFile

import numpy as np

from audit import OUT, ROOT, jsonl, read
from ranking import assess, paired_rows, ranking


def read_local_checkpoint(path):
    """Read CPU float tensors from the allowlisted local checkpoint archive format."""
    with ZipFile(path) as archive:
        metadata=next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        prefix=metadata.rsplit("/",1)[0]

        def tensor(storage, offset, shape, strides, requires_grad, hooks, *metadata):
            return np.ndarray(shape=shape, dtype=storage.dtype, buffer=storage,
                              offset=offset*storage.itemsize,
                              strides=tuple(stride*storage.itemsize for stride in strides)).copy()

        class Reader(pickle.Unpickler):
            globals={("collections","OrderedDict"):OrderedDict,("torch._utils","_rebuild_tensor_v2"):tensor,
                     ("torch","FloatStorage"):np.dtype("<f4"),("torch","DoubleStorage"):np.dtype("<f8")}

            def find_class(self,module,name):
                if (module,name) not in self.globals:
                    raise pickle.UnpicklingError(f"Unsupported global {module}.{name}")
                return self.globals[module,name]

            def persistent_load(self,item):
                kind,dtype,name,device,n=item
                if kind!="storage" or device!="cpu" or not (isinstance(name,str) and name.isascii() and name.isdigit()):
                    raise pickle.UnpicklingError("Unsupported tensor storage")
                content=archive.read(f"{prefix}/data/{name}")
                if len(content)!=n*dtype.itemsize:
                    raise pickle.UnpicklingError("Unexpected storage size")
                return np.frombuffer(content,dtype=dtype,count=n)

        return Reader(io.BytesIO(archive.read(metadata))).load()


class Features:
    def __init__(self):
        path=ROOT/"runs/lp1/frozen-policies/ddpgbc_72411.npz"
        with np.load(path) as source:
            self.mean=source["mean"].astype(np.float32)
            self.std=source["std"].astype(np.float32)
            self.limit=source["limit"].item()

    def __call__(self,rows):
        return np.clip((np.asarray(rows,dtype=np.float32)-self.mean)/self.std, -self.limit,self.limit)


def forward(weights, namespace, x):
    for index in (0,2,4,6):
        layer=f"{namespace}.mlp.{index}."
        x=x@weights[layer+"weight"].T+weights[layer+"bias"]
        if index!=6:
            x=np.maximum(x,0)
    return x


def compare_all():
    old=read_local_checkpoint(ROOT/"runs/lp2/ddpgbc-t2-01/step_000250.pt")
    now=read_local_checkpoint(OUT/"t2-reproduction/step_000250.pt")
    out=OUT/"t2-reproduction"
    orig=read_local_checkpoint(out/"step_000000.pt")
    details={"max_tensor_diff":{}, "optimizer_steps":{"lp2":old["optimizer_updates"],"lp3":now["optimizer_updates"]},
             "probes":[]}
    for key,w in now["model"].items():
        role=key.split(".")[0]
        d=float(np.max(np.abs(w-old["model"][key])))
        details["max_tensor_diff"][role]=max(d,details["max_tensor_diff"].get(role,0.))
    for k in ("observation","goal"):
        for param in ("mean","std"):
            assert np.array_equal(orig["normalizers"][k][param],now["normalizers"][k][param])
    return details


def run():
    prep=Features()
    results=read(OUT/"critics/metrics.json")
    data=jsonl(OUT/"value-transitions.jsonl")
    valid=[r for r in data if r["split"]=="validation"]
    logged=[dict(seed=r["seed"],step=r["t"],phase=r["phase"]) for r in valid]
    if any({k:a[k] for k in ("seed","step")}!={k:b[k] for k in ("seed","step")}
           for a,b in zip(logged,results["validation"])) or len(logged)!=len(results["validation"]):
        raise ValueError("Validation split differs from saved measurements. Use the guarded learner.")
    x=prep([r["x"] for r in valid])
    valid_input=np.column_stack((x,[r["action"] for r in valid])).astype(np.float32)
    branches=paired_rows()
    oracle=[r for r in data if r["policy"]=="Oracle"]
    oracle_x=prep([r["x"] for r in oracle])
    start=read_local_checkpoint(OUT/"t2-reproduction/step_000000.pt")
    oracle_act=np.tanh(forward(start["model"],"actor.trunk",oracle_x))
    oracle_demo=np.asarray([r["action"] for r in oracle],dtype=np.float32)
    oracle_groups={phase:[i for i,r in enumerate(oracle) if r["phase"]==phase]
                   for phase in sorted({r["phase"] for r in oracle})}
    tags=("approach","align","close","grasp","transport","hold","success","failure","initial","terminal5")
    groups={tag:[] for tag in tags}
    for i,row in enumerate(valid):
        groups[row["phase"]].append(i)
        groups["success" if row["full"] else "failure"].append(i)
        if row["t"]==0:
            groups["initial"].append(i)
        if row["t"]>=45:
            groups["terminal5"].append(i)
    results["validation"]=logged
    diffs={}
    for name,points in results["results"].items():
        for point in points:
            key=f"{name}-{point['updates']:04}"
            state=read_local_checkpoint(OUT/f"critics/{key}.pt")
            predicted=forward(state["critic"],"q",valid_input).flatten()
            difference=float(np.max(np.abs(predicted-point["prediction"])))
            if difference>0.001:
                raise ValueError(f"Archive inference disagrees with original PyTorch: {key}: {difference}")
            diffs[key]=difference
            def score(states, actions):
                x=np.column_stack((prep(states),actions)).astype(np.float32)
                return forward(state["critic_target"],"q",x).flatten().tolist()
            error=predicted-np.asarray(results["labels"],dtype=np.float32)
            point["phases"]={tag:(dict(n=len(ids),mae=float(np.abs(error[ids]).mean()),
                rmse=float(np.sqrt(np.square(error[ids]).mean()))) if ids else dict(n=0))
                for tag,ids in groups.items()}
            q_demo=forward(state["critic_target"],"q",np.column_stack((oracle_x,oracle_demo))).flatten()
            q_act=forward(state["critic_target"],"q",np.column_stack((oracle_x,oracle_act))).flatten()
            point["oracle"]={tag:dict(n=len(ids),active=float((q_demo[ids]>=q_act[ids]).mean()),
                dq=float((q_demo[ids]-q_act[ids]).mean()),q_demo=float(q_demo[ids].mean()),
                q_actor=float(q_act[ids].mean())) for tag,ids in oracle_groups.items()}
            point["ranking"]=ranking(score,branches)
    results["archive_check_max_abs"]=diffs
    prior=read(ROOT/"reports/lp3/LP3_CRITIC_GATE.json")
    gate=assess(results["results"],prior["before"],prior["after"])
    gate["numeric_postprocessing"]="Read existing CPU checkpoints, no new optimizer steps"
    (OUT/"critics/metrics.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    (ROOT/"reports/lp3/LP3_CRITIC_GATE.json").write_text(json.dumps(gate,indent=2,allow_nan=False))
    details=compare_all()
    states=[r["observation"] for r in jsonl(OUT/"t0-repeat-r2/steps.jsonl")
            if r["seed"]==621101 and r["step"] in (0,4,6,8,11,30,46)]
    probe_x=prep([o["observation"]+o["desired_goal"] for o in states])
    oracle=[r for r in data if r["policy"]=="Oracle"]
    demonstrated=prep([r["x"] for r in oracle])
    demo_actions=np.asarray([r["action"] for r in oracle],dtype=np.float32)
    curve={}
    first=None
    for step in (0,2,10,20,50,100):
        name="step_000000" if not step else f"actor_updates_{step:04}"
        folder=OUT/"t2-reproduction"
        state=read_local_checkpoint(folder/(name+".pt"))
        w=state["model"]
        action=np.tanh(forward(w,"actor.trunk",probe_x))
        if first is None:
            first=action.copy()
        compared=np.tanh(forward(w,"actor.trunk",demonstrated))
        def score(states,actions):
            vector=np.column_stack((prep(states),actions)).astype(np.float32)
            return forward(w,"critic_target.q",vector).flatten().tolist()
        def q_demo(actions):
            return forward(w,"critic_target.q",np.column_stack((demonstrated,actions))).flatten()
        teacher,actor=q_demo(demo_actions),q_demo(compared)
        active={}
        for phase in sorted({r["phase"] for r in oracle}):
            ids=[i for i,r in enumerate(oracle) if r["phase"]==phase]
            active[phase]=dict(n=len(ids),activation=float((teacher[ids]>=actor[ids]).mean()),
                               mean_difference=float((teacher[ids]-actor[ids]).mean()))
        curve[step]=dict(actions=action.tolist(),drift=np.linalg.norm(action-first,axis=1).tolist(),
            saturated=(np.abs(action)>=.95).tolist(),jaw_flip=((action[:,4]<0)!=(first[:,4]<0)).tolist(),
            oracle_filter=active,paired=ranking(score,branches))
        payload=dict(mean=prep.mean,std=prep.std,limit=np.array(prep.limit))
        for i in (0,2,4,6):
            for field in ("weight","bias"):
                payload[f"{field}{i}"]=w[f"actor.trunk.mlp.{i}.{field}"]
        np.savez(folder/(name+".npz"),**payload)
        details["probes"].append(dict(actor_updates=step,checkpoint_updates=state["optimizer_updates"]))
    (OUT/"t2-equality.json").write_text(json.dumps(details,indent=2,allow_nan=False))
    (OUT/"t2-fixed-probes.json").write_text(json.dumps(curve,indent=2,allow_nan=False))


if __name__=="__main__":
    run()
