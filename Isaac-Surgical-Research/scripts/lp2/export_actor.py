import json
from pathlib import Path
import sys
from audit_bc import root,np,torch,features,predictor

source=Path(sys.argv[1])
dest=Path(sys.argv[2])
data=torch.load(str(source),map_location="cpu",weights_only=True)
norm=data["normalizers"]
arrays={attr:np.r_[norm["observation"][attr].numpy(),norm["goal"][attr].numpy()] for attr in ("mean","std")}
arrays["limit"]=np.array(json.loads(data["config_json"])["agent"]["norm_clip"])
for i in (0,2,4,6):
    for key in ("weight","bias"):
        arrays[f"{key}{i}"]=data["model"][f"actor.trunk.mlp.{i}.{key}"].numpy()
predictor(source)
np.savez(dest,**arrays)

