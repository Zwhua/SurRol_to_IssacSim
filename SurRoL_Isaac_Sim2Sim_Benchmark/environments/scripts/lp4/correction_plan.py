"""Select a bounded correction target from observed Isaac BC failures."""
import json

from analyze import OUT, reduce_run
from layouts import ROOT, sample, np

rows=reduce_run("bc-evaluation")[0]
groups={k:[r for r in rows if r["policy"]==k] for k in ("bc_continuous","bc_classifier")}
assert all(len(v)==30 for v in groups.values())
source=max(groups,key=lambda k:tuple(sum(r[m] for r in groups[k]) for m in ("full","ever_grasp","aligned","approach")))
failed=[r for r in groups[source] if not r["full"]]
if not failed:
    raise SystemExit("Best BC group has no observed failed layout")
missing="approach" if sum(not r["approach"] for r in failed)>=len(failed)/2 else "grasp" if sum(
    not r["ever_grasp"] for r in failed)>=len(failed)/2 else "hold"
takeover={"approach":8,"grasp":12,"hold":20}[missing]
layouts=[]
for seed in range(728980,728985):
    xyz,yaw,goal=sample(seed)
    layouts.append(dict(seed=seed,layout_id=f"org3b-correction-{seed}",goal_m=goal,category="correction",
       source_pose_unsettled_m=xyz+[0.,0.,float(np.sin(yaw/2)),float(np.cos(yaw/2))]))
(OUT/"correction-plan.json").write_text(json.dumps(dict(base_policy=source,
    dominant_failure=missing,takeover_after=takeover,layouts=layouts),indent=2))
