"""Verify LP3's release decision, raw run counts, and artifact inventory."""
from hashlib import file_digest
import json
from pathlib import Path

from audit import OUT, ROOT, jsonl, read

gate=read(ROOT/"reports/lp3/LP3_CRITIC_GATE.json")
protection=read(OUT/"protection.json")
t2=read(OUT/"t2-reproduction/integrity.json")
counts=read(OUT/"t2-equality.json")
paired=read(OUT/"paired-audit.json")
policy=read(OUT/"policy-comparison.json")
metrics=read(OUT/"critics/metrics.json")
assert not protection["differences"] and all(section["matches"] for section in protection["historical"].values())
assert gate["before"]==gate["after"] and gate["actor_steps"]==0
assert [t2[key] for key in ("env_steps","learner_cycles","actor_updates","critic_updates")]==[250,50,100,100]
assert all(v==0 for v in counts["max_tensor_diff"].values())
assert [r["actor_step"] for r in jsonl(OUT/"t2-reproduction/actor_substeps.jsonl")]==list(range(1,101))
assert policy["fixed"]["T0"]["n"]==policy["fixed"]["T0"]["full"]==20
assert len(paired["valid_non_tie"])==metrics["results"]["V0"][0]["ranking"]["sections"]["all"]["n"]
assert len(list((ROOT/"figures/lp3").glob("*.png")))==10
assert (ROOT/"videos/lp3/t0_vs_t2_logged_trajectory.mp4").stat().st_size>0
catalog={}
for name in ("reports","runs","scripts","configs","figures","videos"):
    for path in sorted((ROOT/name/"lp3").rglob("*")):
        if not path.is_file() or path.name=="delivery-sha256.json" or "__pycache__" in path.parts:
            continue
        with path.open("rb") as f:
            catalog[str(path.relative_to(ROOT))]=dict(bytes=path.stat().st_size,sha256=file_digest(f,"sha256").hexdigest())
(OUT/"delivery-sha256.json").write_text(json.dumps(catalog,indent=2))
print(f"Verified {len(catalog)} LP3 files, {paired['branches']} native action branches, gate {gate['status']}")
