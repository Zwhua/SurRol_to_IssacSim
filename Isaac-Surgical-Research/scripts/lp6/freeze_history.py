"""Freeze historical dependencies without traversing the source test-set directory."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
OUT = ROOT / "runs/lp6"
MANIFEST = OUT / "historical-freeze.json"

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(256 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def git(*args):
    result = subprocess.run(["git", "-C", str(REPO)] + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {"status": result.returncode, "output": result.stdout.decode("utf-8", "replace")}

def relative(path):
    return str(path.relative_to(REPO))

def make():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not MANIFEST.exists(), "already frozen; use --verify"
    prior = json.loads((ROOT / "runs/lp5/freeze.json").read_text())
    files = {REPO / key for key in prior}
    for section in ("configs","reports","scripts","runs","figures","videos","third_party","evidence","tests"):
        home = ROOT / section
        files.update(p for p in home.rglob("*") if p.is_file() and "lp6" not in p.relative_to(home).parts and "__pycache__" not in p.parts and p.suffix!=".pyc")
    files.update(ROOT.glob("*.md"))
    files.update(ROOT.glob("*.csv"))
    core = ROOT/"configs/lp6/core-protocol.json"
    reach = REPO/"1B-Final"
    source = json.loads((reach/"evaluation/selection.json").read_text())["models"]["71254"]["selected"]
    port = reach/source["path"]
    assert sha(port) == source["sha256"]
    files.update([port,reach/"evaluation/selection.json",core,Path(__file__).resolve()])
    tasks = {
      "NeedleReach": {"Random":"scripts/local/evaluate_oracle.py","Oracle":"scripts/local/evaluate_oracle.py",
          "Historical71254":relative(port),"Isaac1000":"runs/local/rl-sprint-01/step_001000.pt","Isaac5000":"runs/local/rl-extended-01/step_005000.pt"},
      "FixedNeedlePick":{"Random":"scripts/lp1/evaluate_pick.py","Oracle":"scripts/lp1/evaluate_pick.py","BC":"runs/lp1/frozen-policies/bc.npz","72411":"runs/lp1/frozen-policies/ddpgbc_72411.npz","72412":"runs/lp1/frozen-policies/ddpgbc_72412.npz","T1":"runs/lp2/t1-bc.npz","T2":"runs/lp2/ddpgbc-t2.npz","C4-hold":"runs/lp2/c4_hold.npz","DDPG/HER":"runs/lp1/pick-her-sprint-01/step_001000.pt","DDPGBC":"runs/lp2/ddpgbc-scratch.npz"},
      "RandomNeedlePick":{"Random":"scripts/lp4/evaluate.py","Oracle":"scripts/lp4/evaluate.py","M0":"runs/lp4/portable/trained.npz","M1":"runs/lp5/models/M1.npz","continuousBC":"runs/lp4/bc/bc_continuous.npz","classifierBC":"runs/lp4/bc/bc_classifier.npz","correctedBC":"runs/lp4/bc/correction.npz","DDPG/HER":"runs/lp4/rl/actor.npz"}}
    models=[]
    for task, roster in tasks.items():
        for name, key in roster.items():
            p = (REPO if name=="Historical71254" else ROOT)/key
            if p.is_dir():
                paths=sorted(p.glob("*.py"))
            else:
                paths=[p]
            assert all(p.is_file() for p in paths) and paths, paths
            item=dict(task=task, model=name, files=[relative(p) for p in paths])
            if len(paths)==1 and paths[0].suffix==".npz":
                with zipfile.ZipFile(paths[0]) as z:
                    item["arrays"]=z.namelist()
            models.append(item)
            files.update(paths)
    with zipfile.ZipFile(ROOT/"runs/lp5/models/M1-100.npz") as a, zipfile.ZipFile(ROOT/"runs/lp5/models/M1.npz") as b:
        assert sorted(a.namelist())==sorted(b.namelist()) and all(a.read(n)==b.read(n) for n in a.namelist())
    hashes = {relative(p):sha(p) for p in sorted(files)}
    assert all(hashes[k]==v for k,v in prior.items()), "LP5 historical hashes changed"
    gitstate=dict(head=git("rev-parse","HEAD"), status=git("status","--porcelain=v1","-u","normal"),
                  diff=git("diff","--stat"), index_diff=git("diff","--cached","--stat"))
    dump(OUT/"git-state.json",gitstate)
    dump(MANIFEST,dict(time_utc=datetime.now(timezone.utc).isoformat(),git_sha256=sha(OUT/"git-state.json"),
         models=models, sha256=hashes, core_protocol_sha256=sha(core), original_lp5_verified=len(prior),m1_update=100))
    print("Frozen",len(hashes),"files and",len(models),"task/model entries")

def verify():
    m=json.loads(MANIFEST.read_text())
    mismatches=[k for k,v in m["sha256"].items() if not (REPO/k).is_file() or sha(REPO/k)!=v]
    assert not mismatches, mismatches
    assert sha(OUT/"git-state.json")==m["git_sha256"]
    dump(OUT/"historical-verification.json",dict(count=len(m["sha256"]),manifest=sha(MANIFEST),verified=True))
    print("Verified",len(m["sha256"]))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--verify",action="store_true")
    verify() if ap.parse_args().verify else make()
