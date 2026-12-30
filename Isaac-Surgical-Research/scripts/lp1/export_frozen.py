"""Export read-only frozen actors for independent, inference-only NumPy evaluation."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
repo = root.parent
sys.path.insert(0, str(repo/"1A/.deps"))
import numpy as np
import torch

formal = repo/"2-Final"
plan = json.loads((formal/"evaluation/test_plan.json").read_text())["members"]
out = root/"runs/lp1/frozen-policies"
out.mkdir(exist_ok=True)
report = {}
torch.set_num_threads(1)
for key in ("bc","her","ddpg","ddpgbc_72411","ddpgbc_72412","ddpgbc_72413"):
    item = plan[key]
    checkpoint = (formal/item["path"]).resolve()
    if not checkpoint.exists():
        report[key] = {"status":"NOT_AVAILABLE"}
        continue
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert sha == item["sha256"]
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    norm = state["normalizers"]
    model = state["model"]
    means = np.concatenate([norm[k]["mean"].numpy() for k in ("observation","goal")])
    stds = np.concatenate([norm[k]["std"].numpy() for k in ("observation","goal")])
    assert means.shape == stds.shape == (22,)
    config = json.loads(state["config_json"])["agent"]
    limit = config["norm_clip"]
    arr = dict(mean=means, std=stds, limit=np.array(limit))
    for i in (0,2,4,6):
        prefix = "actor.trunk.mlp." + str(i)
        for stat in ("weight","bias"):
            arr[f"{stat}{i}"]=model[prefix+"."+stat].numpy()
    history = json.loads((formal/f"evaluation/test_{key}.json").read_text())["rows"][:20]
    errors = []
    for row in history:
        layout = row["layout"]
        raw = np.r_[layout["observation"],layout["desired_goal"]]
        numpy_norm = np.clip((raw-means)/stds,-limit,limit).astype(np.float32)
        torch_norm = ((torch.tensor(raw)-torch.tensor(means))/torch.tensor(stds)).clamp(-limit,limit).float()
        value=numpy_norm
        ref=torch_norm
        for i in (0,2,4,6):
            value=arr[f"weight{i}"]@value+arr[f"bias{i}"]
            ref=torch.nn.functional.linear(ref,torch.from_numpy(arr[f"weight{i}"]),torch.from_numpy(arr[f"bias{i}"]))
            if i!=6:
                value=np.maximum(value,0)
                ref=ref.relu()
        stored=np.asarray(row["trace"][0]["action"])
        errors.append(dict(normalizer=float(np.max(np.abs(numpy_norm-torch_norm.numpy()))),
                           action=float(np.max(np.abs(np.tanh(value)-ref.tanh().numpy()))),
                           archived_action=float(np.max(np.abs(stored-ref.tanh().numpy())))))
    max_errors={k:max(e[k] for e in errors) for k in errors[0]}
    report[key] = dict(status="PASS" if max(max_errors.values())<=1e-5 else "FAIL",
                       sha256=sha, checkpoint=item["path"], vectors=len(errors), max_errors=max_errors)
    if report[key]["status"]=="PASS":
        np.savez(out/(key+".npz"),**arr)
(out/"numerics.json").write_text(json.dumps(report,indent=2))

