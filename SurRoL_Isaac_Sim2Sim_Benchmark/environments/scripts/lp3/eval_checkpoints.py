"""Sequential checkpoint inference in a single renderer-free Kit process."""
import json
from pathlib import Path
import sys

from dataset import OUT

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lp2"))
from evaluate_lp2 import actor_at, available_mib, open_app, run


def evaluate(out):
    jobs=[]
    for step in (2,10,20,50,100):
        jobs.append((f"eval-t2-{step}",OUT/f"t2-reproduction/actor_updates_{step:04}.npz",3))
    for group in ("U1","U2","U3"):
        jobs.append((f"eval-{group.lower()}-50",OUT/f"decomposition/{group}-50.npz",3))
    completed=[]
    for name,path,count in jobs:
        slot=OUT/name
        if (slot/"summary.json").exists():
            continue
        if (slot/"steps.jsonl").exists():
            raise RuntimeError(f"Retain prior partial evidence for {slot}")
        slot.mkdir(exist_ok=True)
        run(slot,name,actor_at(path),count)
        completed.append(dict(job=name,episodes=count,available_mib=available_mib()))
        (out/"progress.json").write_text(json.dumps(completed,indent=2))
    (out/"summary.json").write_text(json.dumps(completed,indent=2))


if __name__=="__main__":
    out=Path(sys.argv[1])
    del sys.argv[1:]
    app=open_app()
    try:
        evaluate(out)
    finally:
        app.close()
