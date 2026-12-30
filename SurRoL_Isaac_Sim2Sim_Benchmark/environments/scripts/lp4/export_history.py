"""Export genuine frozen Org3B actors and verify NumPy against PyTorch on source observations."""
import json
import sys

from layouts import OUT, ROOT, np
from model_inventory import models

repo=ROOT.parent
sys.path[:0]=[str(repo/"1A/.deps"),str(repo/"SurRoL_code/Benchmark/state_based/rl")]
import torch
from modules.policies import DeterministicActor

gate=json.loads((ROOT/"reports/lp4/LP4_ORACLE_GATE.json").read_text())
assert gate["release"]
torch.set_num_threads(2)
inputs=json.loads((OUT/"source-layouts.json").read_text())
source_initial=[item["source_settled_observation"] for item in inputs]
archive=json.loads((repo/"3B-RandomLayout-DDPGBC/demonstrations/physical_trajectories.json").read_text())
source_motion=[trial["observations"][step] for trial in archive["rows"][:6] for step in (5,22,35,48)]
x=np.asarray([item["observation"]+item["desired_goal"] for item in source_initial+source_motion],dtype=np.float32)
records={}
dest=OUT/"portable"
dest.mkdir(exist_ok=True)
for name,member in models.items():
    checkpoint=torch.load(str(repo/member["path"]),map_location="cpu",weights_only=True)
    normalizer=checkpoint["normalizers"]
    cfg=json.loads(checkpoint["config_json"])["agent"]
    params={key:np.concatenate([normalizer[k][key].numpy() for k in ("observation","goal")]).astype(np.float32)
            for key in ("mean","std")}
    params["limit"]=np.array(cfg["norm_clip"])
    actor=DeterministicActor(22,5,cfg["hidden_dim"])
    weights={k[len("actor."):]:v for k,v in checkpoint["model"].items() if k.startswith("actor.")}
    actor.load_state_dict(weights)
    expected_x=((torch.from_numpy(x)-torch.from_numpy(params["mean"]))/torch.from_numpy(params["std"])).clamp(
        -cfg["norm_clip"],cfg["norm_clip"])
    with torch.no_grad():
        expected=actor(expected_x).numpy()
    forward=np.clip((x-params["mean"])/params["std"],-params["limit"],params["limit"])
    norm_error=float(np.max(abs(forward-expected_x.numpy())))
    for i in (0,2,4,6):
        for key in ("weight","bias"):
            params[f"{key}{i}"]=weights[f"trunk.mlp.{i}.{key}"].numpy()
        forward=forward@params[f"weight{i}"].T+params[f"bias{i}"]
        if i<6:
            forward=np.maximum(forward,0)
    actual=np.tanh(forward)
    error=float(np.max(abs(actual-expected)))
    assert error<=1e-5
    filename=(dest/(name+".npz")) if name=="trained" else (OUT/(name+".npz"))
    np.savez(filename,**params)
    records[name]=dict(raw_source_features=len(x),source_development_resets=len(source_initial),source_motion_probes=len(source_motion),max_normalizer_abs_error=norm_error,
                       max_action_abs_error=error,export=str(filename.relative_to(ROOT)),**member)
(OUT/"historical-numerics.json").write_text(json.dumps(records,indent=2))
