"""Reload BC checkpoint and verify the archived probe before NumPy export."""
import json
from pathlib import Path
import sys
from train_bc import np, repo
from common import torch
out=Path(sys.argv[1])
state=torch.load(str(Path(sys.argv[2])),map_location="cpu",weights_only=True)
model=state["model"]
norm=state["normalizers"]
arr={key:np.concatenate([norm[group][key].numpy() for group in ("observation","goal")]) for key in ("mean","std")}
arr["limit"]=np.array(json.loads(state["config_json"])["agent"]["norm_clip"])
raw=np.concatenate([state["probe"][k].numpy() for k in ("observation","desired_goal")])
value=np.clip((raw-arr["mean"])/arr["std"],-arr["limit"],arr["limit"]).astype(np.float32)
for i in (0,2,4,6):
    for stat in ("weight","bias"):
        arr[f"{stat}{i}"]=model[f"actor.trunk.mlp.{i}.{stat}"].numpy()
    value=arr[f"weight{i}"]@value+arr[f"bias{i}"]
    if i!=6:
        value=np.maximum(value,0)
error=float(np.max(abs(np.tanh(value)-state["probe_action"].numpy())))
assert error<=1e-5
np.savez(out/"reload_actor.npz",**arr)
(out/"integrity.json").write_text(json.dumps(dict(max_probe_action_error=error,device="cpu"),indent=2))


