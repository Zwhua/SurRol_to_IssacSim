"""Read-only parity check against embedded source actions without starting Torch."""
import json
import sys

from layouts import OUT, ROOT, np
from model_inventory import models
sys.path.insert(0,str(ROOT/"scripts/lp3"))
from archive_audit import read_local_checkpoint, forward

assert json.loads((ROOT/"reports/lp4/LP4_ORACLE_GATE.json").read_text())["release"]
target=OUT/"portable"
target.mkdir(exist_ok=True)
report={}
for name,member in models.items():
    data=read_local_checkpoint(ROOT.parent/member["path"])
    norm=data["normalizers"]
    mean,std=[np.r_[norm["observation"][k],norm["goal"][k]].astype(np.float32) for k in ("mean","std")]
    limit=json.loads(data["config_json"])["agent"]["norm_clip"]
    obs=data["probe"]
    raw=np.r_[obs["observation"],obs["desired_goal"]].astype(np.float32)
    normalized=((raw-mean)/std).clip(-limit,limit)
    action=np.tanh(forward(data["model"],"actor.trunk",normalized[None])).flatten()
    expected=data["probe_action"].flatten()
    err=float(np.max(abs(action-expected)))
    assert err<=1e-5
    arrays=dict(mean=mean,std=std,limit=np.array(limit))
    for i in (0,2,4,6):
        for k in ("weight","bias"):
            arrays[f"{k}{i}"]=data["model"][f"actor.trunk.mlp.{i}.{k}"]
    path=(target if name=="trained" else OUT)/(name+".npz")
    np.savez(path,**arrays)
    report[name]=dict(max_action_abs_error=err,raw_source_features=1,
                      reference="Actual embedded PyBullet checkpoint probe computed by source",
                      export=path.relative_to(ROOT).as_posix(),**member)
out=OUT/"historical-numerics-archive.json"
out.write_text(json.dumps(report,indent=2))
print(json.dumps(report))
