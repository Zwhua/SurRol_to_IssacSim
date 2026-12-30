"""Freeze selected development policies before generating fresh evaluation layouts."""
from common5 import *
from collections import defaultdict
import sys

def collect(mode):
    result={}
    for d in sorted(OUT.glob(mode+"-*")):
        if (d/"episodes.jsonl").is_file():
            for row in rows(d/"episodes.jsonl"):
                result[(row["policy"],row["layout"])]=row
    return list(result.values())

def main():
    seal=OUT/"sealed-freeze.json"
    if seal.exists():return
    dev=defaultdict(list)
    for row in collect("phase1")+collect("phase2"):
        dev[row["policy"]].append(row)
    base={r["layout"]:r["full"] for r in rows(OLD/"policies/episodes.jsonl") if r["policy"]=="historical_trained"}
    score=lambda rs:(sum(r["full"] for r in rs),sum(r["full"] and base[r["layout"]] for r in rs),
                     sum(r["ever_grasp"] for r in rs),sum(r["aligned"] for r in rs))
    candidates=[]
    for group in (("M1","M2","M3"),("M4","M4corr","M5")):
        eligible=[name for name in group if len(dev[name])==30]
        if eligible:
            def rank(name):
                values=score(dev[name])
                released=name in ("M1","M2","M3") and values[0]>=CFG["full_gate"] and values[1]>=CFG["retain_gate"]
                return (released,*values)
            candidates.append(max(eligible,key=rank))
    if not any(x in ("M1","M2","M3") for x in candidates):
        raise RuntimeError("No complete historical adaptation development evaluation")
    files=[ROOT/"configs/lp5/protocol.json",ROOT/"configs/local/physics_only.kit",ROOT/"scripts/lp4/org_task.py",
           OUT/"split-audit.json",OUT/"phase1-training.json",OUT/"phase2-training.json",
           OLD/"portable/trained.npz",ROOT/"runs/local/20261202-win-urdf-r2/surrol_psm_flattened.usdc"]
    files.extend(ROOT.joinpath("scripts/lp5").glob("*.py"))
    files.extend(OUT/"models"/(n+".npz") for n in candidates)
    if "M5" in candidates:files.append(OLD/"bc/bc_continuous.npz")
    for d in OUT.glob("phase1-*"):
        if (d/"steps.jsonl").exists(): files.extend((d/"steps.jsonl",d/"episodes.jsonl"))
    save(seal,dict(policies=["M0",*candidates,"Oracle"],candidate_rule="historical engineering gates, full, retention, grasp, alignment",
        protocol="30 fresh exploratory layouts; original 100 remained unopened",
        budget=50*30*(len(candidates)+2),sha256={str(f.relative_to(ROOT)):sha(f) for f in files}))
    base_seed=CFG["sealed_exploratory_seed_start"]
    save(OUT/"exploratory-sealed-layouts.json",[training_layout(i) for i in range(base_seed,base_seed+30)])

if __name__=="__main__":main()
