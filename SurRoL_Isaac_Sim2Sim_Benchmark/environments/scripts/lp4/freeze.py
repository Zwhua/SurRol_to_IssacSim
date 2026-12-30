"""Protect pre-existing research inputs and compare them after LP4."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT.parent
OUT=ROOT/"runs/lp4"
manifest=OUT/"baseline-sha256.json"
fixed=("runs/local/rl-extended-01/step_005000.pt","configs/local/physics_only.kit",
       "runs/local/20261202-win-urdf-r2/surrol_psm_flattened.usdc")
paths={ROOT/k for k in fixed}
for parent in ("scripts","configs","runs","reports","figures","videos"):
    for n in (1,2,3):
        paths.update(p for p in (ROOT/parent/f"lp{n}").rglob("*") if p.is_file() and "__pycache__" not in p.parts)
paths.update([REPO/"2-Final/checkpoints/seed_72411/step_020000.pt",
              REPO/"3B-RandomLayout-DDPGBC/configs/development_layouts.json",
              REPO/"3B-RandomLayout-DDPGBC/configs/locked_sha256.json",
              REPO/"3D-Final-Evaluation/MODEL_FREEZE_MANIFEST.json"])
locked=REPO/"3B-RandomLayout-DDPGBC/configs/locked_sha256.json"
paths.update((locked.parent.parent/key).resolve() for key in json.loads(locked.read_text()))
def sha(p):
    with p.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()
if "verify" in sys.argv:
    prior=json.loads(manifest.read_text())
    bad=[name for name,digest in prior.items() if not (REPO/name).is_file() or sha(REPO/name)!=digest]
    historical={}
    for name in ("metadata","sha256"):
        file=f"protected-after-{name}.json"
        a,b=[json.loads((folder/file).read_text()) for folder in (ROOT/"runs/lp3",OUT)]
        historical[name]=sorted(key for key in a.keys()|b.keys() if a.get(key)!=b.get(key))
    result=dict(frozen=len(prior),mismatches=bad,historical_changes=historical)
    (OUT/"protection.json").write_text(json.dumps(result,indent=2))
    assert not bad and not any(historical.values()), result
elif not manifest.exists():
    hashes={p.relative_to(REPO).as_posix():sha(p) for p in sorted(paths) if p.is_file()}
    (manifest).write_text(json.dumps(hashes,indent=2))
