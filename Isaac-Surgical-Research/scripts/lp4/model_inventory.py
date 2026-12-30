"""List genuine historical Org3B checkpoints and frozen evaluation provenance."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
repo=ROOT.parent
origin=repo/"3D-Final-Evaluation"
frozen=json.loads((origin/"MODEL_FREEZE_MANIFEST.json").read_text())
models={}
for name,data in frozen["models"].items():
    p=(origin/data["path"]).resolve()
    with p.open("rb") as stream:
        assert sha256(stream.read()).hexdigest()==data["sha256"]
    models[name]=dict(path=p.relative_to(repo).as_posix(),sha256=data["sha256"],step=data["step"])
org={}
for stage in ("3B-RandomLayout-DDPGBC","3C-RandomLayout-Extension"):
    org[stage]=[p.relative_to(repo).as_posix() for p in sorted((repo/stage/"checkpoints").rglob("*.pt"))]
data=dict(frozen=models,org_training_checkpoints=org,
          dev_source="3C-RandomLayout-Extension; trained 14/30",
          sealed_source="3D-Final-Evaluation; trained 50/100, initial 0/100",
          searched_org_algorithms={"BC":"NOT_AVAILABLE","DDPG":"NOT_AVAILABLE","DDPG/HER":"NOT_AVAILABLE",
                                   "DDPGBC":"AVAILABLE in 3B/3C"})
(ROOT/"runs/lp4/historical-models.json").write_text(json.dumps(data,indent=2))
