"""Write explicit transitions for successful demonstration episodes with full trace provenance."""
import gzip
import json
from pathlib import Path
import sys

out=Path(sys.argv[1])
episodes=json.loads((out/"episodes.json").read_text())
success={r["seed"] for r in episodes if r["full"]}
previous={}
count=0
with gzip.open(out/"success_transitions.jsonl.gz","wt",encoding="utf-8") as packed:
    for line in (out/"steps.jsonl").read_text().splitlines():
        row=json.loads(line)
        seed=row["seed"]
        if seed not in success:
            continue
        if row["step"]==0:
            previous[seed]=row["observation"]
            reset=row["reset"]
            continue
        item=dict(episode_id=seed,t=row["step"],reset_layout=reset,complete_success=True,
                  observation=previous[seed],next_observation=row["observation"],action=row["action"],
                  reward=row["reward"],terminated=row["terminated"],truncated=row["truncated"],
                  terminal_observation=row.get("terminal_observation"),contact=row["contacts"],
                  grasp_constraint=row["grasp_constraint_exists"])
        packed.write(json.dumps(item,allow_nan=False)+"\n")
        previous[seed]=row["observation"]
        count+=1
assert count==50*len(success)
print(f"{len(success)} episodes and {count} transitions")

