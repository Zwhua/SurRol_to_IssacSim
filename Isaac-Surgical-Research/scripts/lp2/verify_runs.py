"""Verify first-cycle network updates, frozen hashes, and recovery diversity."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from audit_bc import root,out,repo,rows,torch

checks={}
for run in ("ddpgbc-scratch-01","ddpgbc-t2-01","ddpgbc-bcinit-01"):
    path=out/run
    if not (path/"actor_updates_0002.pt").exists():
        continue
    begin=torch.load(str(path/"step_000000.pt"),map_location="cpu",weights_only=True)
    after=torch.load(str(path/"actor_updates_0002.pt"),map_location="cpu",weights_only=True)
    result={}
    for group in ("actor","critic","actor_target","critic_target"):
        diff=max(float((t-begin["model"][k]).abs().max()) for k,t in after["model"].items()
                 if k.startswith(group+"."))
        assert diff>0
        result[group]=diff
    first=rows(path/"updates.jsonl")[0]
    checks[run]=dict(first_cycle=first,max_abs_changes=result,first_cycle_model_step=after["optimizer_updates"])
recovery=out/"oracle-recovery-01"
if (recovery/"summary.json").exists():
    episodes=json.loads((recovery/"episodes.json").read_text())
    good={r["seed"] for r in episodes if r["full"]}
    groups=defaultdict(list)
    layouts=set()
    perturbations=[]
    for row in rows(recovery/"steps.jsonl"):
        if row["step"]==0:
            layouts.add(tuple(round(v,5) for v in row["observation"]["achieved_goal"]))
        elif row["perturbation_action"]:
            perturbations.append((row["seed"],row["step"],row["action"]))
        if row["seed"] in good and row["step"]>0:
            groups[row["seed"]].append([round(float(v),5) for v in row["action"]])
    checks["recovery"]=dict(attempts=len(episodes),full=len(good),layout_signatures=len(layouts),
        successful_action_signatures=len({json.dumps(v) for v in groups.values()}),perturbations=perturbations)
(out/"run-verification.json").write_text(json.dumps(checks,indent=2))
keys={}
for f in sorted(out.rglob("*.pt"))+sorted(out.rglob("*.npz")):
    keys[str(f.relative_to(root))]=hashlib.sha256(f.read_bytes()).hexdigest()
(out/"lp2-model-sha256.json").write_text(json.dumps(keys,indent=2))


