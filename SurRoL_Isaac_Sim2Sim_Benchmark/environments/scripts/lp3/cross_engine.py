"""Shared-state approximation of the historic 72411/72412 transfer comparison."""
from pathlib import Path
import json
import numpy as np

from audit import OUT, ROOT, jsonl

labels=("ddpgbc_72411","ddpgbc_72412")
lp1=ROOT/"runs/lp1"
states=jsonl(lp1/"pick-history-01/steps.jsonl")
policy={}
for label in labels:
    with np.load(lp1/f"frozen-policies/{label}.npz") as bundle:
        policy[label]={name:bundle[name] for name in bundle.files}


def act(obs,model):
    norm=np.clip((obs-model["mean"])/model["std"],-model["limit"],model["limit"]).astype(np.float32)
    values=norm
    for i in (0,2,4,6):
        values=model[f"weight{i}"]@values+model[f"bias{i}"]
        if i!=6:
            values=np.maximum(values,0)
    return dict(normalized=norm.tolist(),action=np.tanh(values).tolist())


def features(row):
    obs=row["observation"]
    return np.array(obs["observation"]+obs["desired_goal"])


def run():
    episodes={name:[r for r in states if r["policy"]==name and r["seed"]==621101] for name in labels}
    shared=[r for r in episodes[labels[0]] if r["step"] in (0,3,6,7,8,11,30,46)]
    a,b=[np.stack([features(r) for r in episodes[name]]) for name in labels]
    diff=np.linalg.norm(a-b,axis=1)
    markers={}
    for name,rows in episodes.items():
        markers[name]=dict(best_align_m=min(row["grasp_error_m"] for row in rows[1:]),
            constraint=next((r["step"] for r in rows if r.get("grasp_constraint_exists")),None),
            fingers=next((r["step"] for r in rows if all(r.get("contacts",[False,False]))),None))
    output=dict(approximate=True, initial_l2=float(diff[0]),
        first_observation_l2_gt_001=next((int(i) for i,e in enumerate(diff) if e>.01),None),
        markers=markers, probes=[dict(step=r["step"],probe=features(r).tolist(),
        results={name:act(features(r),policy[name]) for name in labels}) for r in shared],
        open_loop="NOT_RUN",engine_pairing="NOT_RUN")
    (OUT/"cross-engine-approximation.json").write_text(json.dumps(output,indent=2))


if __name__=="__main__":
    run()
