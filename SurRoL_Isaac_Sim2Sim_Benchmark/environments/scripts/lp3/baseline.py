"""Read-only LP3 freeze and warm-start audit."""
import hashlib
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2]
repo=root.parent
out=root/"runs/lp3"
sys.path.insert(0,str(repo/"1A/.deps"))
import torch
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return torch.load(str(path),map_location="cpu",weights_only=True)


refs={
 "T0":repo/"2-Final/checkpoints/seed_72411/step_020000.pt",
 "T1":root/"runs/lp2/t1-bc-01/actor.pt",
 "T2":root/"runs/lp2/ddpgbc-t2-01/step_000250.pt",
 "scratch":root/"runs/lp2/ddpgbc-scratch-01/step_001000.pt",
 "C4-hold":root/"runs/lp2/c4_hold/actor.pt",
}
if __name__=="__main__":
    source_files=[]
    for base in ("scripts/lp1","scripts/lp2","runs/lp1","runs/lp2","reports/lp1","reports/lp2","configs/lp2","configs/local"):
        source_files.extend(p for p in (root/base).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    source_files.extend(refs.values())
    source_files.extend(repo/"SurRoL_code/Benchmark/state_based/rl"/x for x in
        ("agents/ddpgbc.py","agents/base.py","modules/replay_buffer.py","components/normalizer.py","modules/critics.py","modules/policies.py"))
    (out/"baseline-sha256.json").write_text(json.dumps({str(p.relative_to(repo)):sha(p) for p in sorted(set(source_files))},indent=2))
    all_models={key:load(p) for key,p in refs.items()}
    (out/"models.json").write_text(json.dumps({key:dict(path=str(path.relative_to(repo)),sha256=sha(path),
        dims=json.loads(all_models[key]["dimensions_json"]),actor_shapes={k:list(v.shape) for k,v in all_models[key]["model"].items() if k.startswith("actor.")},
        config=json.loads(all_models[key]["config_json"])) for key,path in refs.items()},indent=2))
    t0=all_models["T0"]
    t2=all_models["T2"]
    init=load(root/"runs/lp2/ddpgbc-t2-01/step_000000.pt")
    keys=[key for key in t0["model"] if key.startswith("actor.")]
    warm=all(torch.equal(t0["model"][k],init["model"][k]) for k in keys)
    target=all(torch.equal(init["model"][k],init["model"][k.replace("actor.","actor_target.",1)]) for k in keys)
    unchanged=all(torch.equal(t0["normalizers"][g][k],t2["normalizers"][g][k]) for g in t0["normalizers"] for k in t0["normalizers"][g])
    assert warm and target and unchanged
    signals=[]
    for path in ("eval-ddpgbc-scratch-01","eval-ddpgbc-t2-01"):
        raw=[json.loads(l) for l in (root/"runs/lp2"/path/"steps.jsonl").open()]
        first=[x for x in raw if x["seed"]==621101]
        actions=np.array([x["action"] for x in first if x["step"]])
        achieved=np.array([x["observation"]["achieved_goal"] for x in first],dtype=float)/5
        signals.append(dict(path=path,initial_action=actions[0].tolist(),
          saturation=(abs(actions)>.95).mean(0).tolist(),
          max_needle_motion_mm=float(np.max(np.linalg.norm(achieved-achieved[0],axis=1))*1000),
          actions=actions.tolist()))
    (out/"implementation.json").write_text(json.dumps(dict(warmstart_equal=warm,target_equal=target,normalizer_unchanged=unchanged,
          source_optimizer_keys=[k for k in t0 if "optimizer" in k],evaluation_signals=signals,
          max_actual_action_difference=float(np.max(abs(np.array(signals[0]["actions"])-np.array(signals[1]["actions"]))))),indent=2))

