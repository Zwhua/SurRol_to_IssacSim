"""Freeze LP1 and reconstruct exact demonstration actions and BC predictions."""
import gzip
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import sys
import resource

root=Path(__file__).resolve().parents[2]
repo=root.parent
out=root/"runs/lp2"
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def freeze():
    plan=json.loads((repo/"2-Final/evaluation/test_plan.json").read_text())["members"]
    items=[p for d in ("scripts/lp1","reports/lp1","runs/lp1","configs/local","scripts/local") for p in (root/d).rglob("*")
           if p.is_file() and "__pycache__" not in p.parts]
    items.extend(root/p for p in ("runs/local/rl-extended-01/step_005000.pt","runs/local/20261202-win-urdf-r2/surrol_psm_flattened.usdc"))
    assets=repo/"SurRoL_code/Benchmark/state_based/surrol/assets"
    for folder in ("psm","needle","tray"):
        items.extend(p for p in (assets/folder).rglob("*") if p.is_file())
    for name in ("bc","her","ddpg","ddpgbc_72411","ddpgbc_72412","ddpgbc_72413"):
        entry=plan[name]
        p=(repo/"2-Final"/entry["path"]).resolve()
        assert digest(p)==entry["sha256"]
        items.append(p)
    manifest={str(p.relative_to(repo)):digest(p) for p in sorted(set(items))}
    (out/"lp1-sha256.json").write_text(json.dumps(manifest,indent=2))

def memory(label):
    mem={}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, val=line.split(":",1)
        if key in ("MemAvailable","Cached","SwapFree"):
            mem[key]=int(val.split()[0])
    status=Path("/proc/self/status").read_text()
    for line in status.splitlines():
        if line.startswith(("VmRSS:","RssAnon:","Threads:")):
            key,val=line.split(":",1)
            mem[key]=int(val.split()[0])
    with (out/"wsl-offline-memory.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(stage=label,**mem))+"\n")

if __name__=="__main__":
    freeze()
    memory("before_torch")
sys.path.insert(0,str(repo/"1A/.deps"))
import numpy as np
import torch

def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]

def demos():
    source=root/"runs/lp1/pick-demo-01"
    groups=defaultdict(list)
    for row in rows(source/"steps.jsonl"):
        groups[row["seed"]].append(row)
    arrays=[]
    with gzip.open(source/"success_transitions.jsonl.gz","rt") as f:
        for line in f:
            r=json.loads(line)
            item=groups[r["episode_id"]]
            step=r["t"]
            prev,nxt=item[step-1:step+1]
            assert r["observation"]==prev["observation"] and r["next_observation"]==nxt["observation"]
            assert r["action"]==nxt["action"] and r["reward"]==nxt["reward"]
            assert r["truncated"]==(step==50) and not r["terminated"]
            assert r["truncated"]==(r["terminal_observation"] is not None)
            assert (r["action"][4]<0)==nxt["closed"]
            assert (np.linalg.norm(np.asarray(nxt["observation"]["achieved_goal"])-nxt["observation"]["desired_goal"])<.025)==(r["reward"]==0)
            arrays.append((r["episode_id"],step,r["observation"],r["action"],nxt))
    assert len(arrays)==1500 and all(len(group)==51 for group in groups.values())
    return groups, arrays

def features(ob):
    return np.r_[ob["observation"],ob["desired_goal"]]

def predictor(checkpoint):
    data=torch.load(str(checkpoint),map_location="cpu",weights_only=True)
    norm=data["normalizers"]
    m=np.r_[norm["observation"]["mean"].numpy(),norm["goal"]["mean"].numpy()]
    s=np.r_[norm["observation"]["std"].numpy(),norm["goal"]["std"].numpy()]
    params=data["model"]
    limit=json.loads(data["config_json"])["agent"]["norm_clip"]
    def predict(x):
        z=np.clip((x-m)/s,-limit,limit).astype(np.float32)
        for i in (0,2,4,6):
            z=z @ params[f"actor.trunk.mlp.{i}.weight"].numpy().T+params[f"actor.trunk.mlp.{i}.bias"].numpy()
            if i!=6:
                z=np.maximum(z,0)
        return np.tanh(z)
    probe={k:v.numpy() for k,v in data["probe"].items()}
    np.testing.assert_allclose(predict(features(probe)),data["probe_action"].numpy(),atol=1e-5,rtol=0)
    return predict

def score(pred, acts):
    closed=acts[:,4]<0
    pc=pred[:,4]<0
    return dict(mse=np.square(pred-acts).mean(0).tolist(),recall=float(pc[closed].mean()),
                open_correct=float((~pc[~closed]).mean()),sign_error=float((pc!=closed).mean()),
                near_zero=float((abs(pred[:,4])<.05).mean()))

def main():
    torch.set_num_threads(1)
    memory("torch_import_only")
    groups,data=demos()
    memory("demo_loaded")
    predict=predictor(root/"runs/lp1/pick-bc-01/actor_2000.pt")
    x=np.array([features(x[2]) for x in data]); y=np.array([x[3] for x in data])
    pred=predict(x); closed=y[:,4]<0
    step=np.array([x[1] for x in data]); first_close=int(step[closed].min())
    batch=np.load(root/"runs/lp1/pick-bc-01/her_draws.npz")["draws"]
    assert batch.shape==(2000,128,5)
    assert ((batch[:,:,2] == -1) | ((batch[:,:,2]>batch[:,:,1]) & (batch[:,:,2]<=50))).all()
    jaws=np.array([np.array([r["action"] for r in group[1:]])[:,4] for group in groups.values()])
    batch_jaw=jaws[batch[:,:,0],batch[:,:,1]]
    trials=defaultdict(list)
    for r in rows(root/"runs/lp1/pick-bc-eval-01/steps.jsonl"):
        trials[r["seed"]].append(r)
    reference=list(groups.values())[0]
    aligned=[]
    for trace in trials.values():
        states=np.array([features(r["observation"]) for r in trace[:-1]])
        actions=np.array([r["action"] for r in trace[1:]])
        assert np.max(np.abs(predict(states)-actions))<=1e-5
        # Match pre-close dwell and closing poses using marker-relative EEF distance and yaw.
        d=np.linalg.norm(states[:,:3]-states[:,13:16],axis=1)
        near=min((r for r in trace[1:]),key=lambda r:r["grasp_error_m"])
        oracle_close=reference[first_close-1]["observation"]
        near_before=trace[near["step"]-1]["observation"]
        same=np.linalg.norm(np.asarray(near_before["observation"][:3])-oracle_close["observation"][:3])*200
        aligned.append(dict(seed=trace[0]["seed"],min_grasp_mm=near["grasp_error_m"]*1000,
                            min_jaw=float(actions[:,4].min()),closest_eef_from_oracle_close_mm=float(same)))
    win=abs(step-first_close)<=5
    summary=dict(episodes=len(groups),transitions=len(data),label_closed=float(closed.mean()),
        jaw_label=dict(min=float(y[:,4].min()),max=float(y[:,4].max()),mean=float(y[:,4].mean()),median=float(np.median(y[:,4]))),
        batch_closed_mean=float((batch_jaw<0).mean()),
        batch_closed_per_update=(batch_jaw<0).mean(axis=1).tolist(),
        first_oracle_close=first_close,first_teacher_close=[next((i+1 for i,a in enumerate(row) if a<0),None) for row in pred[:,4].reshape(30,50)],
        teacher=score(pred,y),switch_window=score(pred[win],y[win]),closed_loop=aligned,
        resource_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"data_audit.json").write_text(json.dumps(summary,indent=2))
    np.savez(out/"teacher_forced.npz",input=x,target=y,prediction=pred,step=step)

if __name__=="__main__":
    main()

