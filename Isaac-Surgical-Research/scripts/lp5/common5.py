"""LP5 paths and read-only access to the pinned LP4 task."""
import json
from pathlib import Path
import sys
import hashlib

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT.parent
OUT=ROOT/"runs/lp5"
OLD=ROOT/"runs/lp4"
CFG=json.loads((ROOT/"configs/lp5/protocol.json").read_text())
sys.path.insert(0,str(ROOT/"scripts/lp4"))
from layouts import np, sample

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]

def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def traces(path):
    grouped={}
    for row in rows(path):
        grouped.setdefault(row["key"].split(":",1)[-1],[]).append(row)
    return grouped

def features(o):
    return o["observation"]+o["desired_goal"]

def training_layout(seed):
    xyz,yaw,goal=sample(seed)
    return dict(seed=seed,layout_id=f"org3b-lp5-{seed}",goal_m=goal,
              source_pose_unsettled_m=xyz+[0.,0.,float(np.sin(yaw/2)),float(np.cos(yaw/2))],
              category="negative-outer" if yaw < -np.pi/6 else "positive-outer" if yaw > np.pi/6 else "central")
