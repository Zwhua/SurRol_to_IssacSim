"""Record held-needle failure stages and model action source provenance."""
from collections import defaultdict
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
out=root/"runs/lp2"
result={}
for run in ("eval-c4-01","eval-c4-hold-01","oracle-hold-recovery-01"):
    match=out/run/"summary.json"
    if not match.exists():
        continue
    groups=defaultdict(list)
    for line in (out/run/"steps.jsonl").open():
        x=json.loads(line)
        if x["step"]:
            groups[x["seed"]].append(x)
    table=[]
    for seed,trace in groups.items():
        on=next((r["step"] for r in trace if r["stable"]),None)
        table.append(dict(seed=seed,first_stable=on,
            last_stable=max((r["step"] for r in trace if r["stable"]),default=None),
            opened_after_success=next((r["step"] for r in trace if on is not None and r["step"]>on and not r["closed"]),None),
            held_at_end=trace[-1]["grasp_constraint_exists"],
            final_stable=all(r["stable"] for r in trace[-5:]),
            actor_intervened_steps=sum(bool(r["modified_jaw"]) for r in trace),
            correction_teacher_steps=sum(bool(r.get("teacher_action")) for r in trace) if run.startswith("oracle") else 0))
    result[run]=table
(out/"hold-analysis.json").write_text(json.dumps(result,indent=2))

