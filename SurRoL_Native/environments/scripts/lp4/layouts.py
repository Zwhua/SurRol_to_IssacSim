"""Freeze explicit source-defined development layouts without opening sealed test data."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/lp4"
CFG = json.loads((ROOT / "configs/lp4/protocol.json").read_text())
SCALE = 5.
LOW = np.array([.50, -.05, .675 + .0102])
HIGH = np.array([.60, .05, .745 + .0102])
START = np.array([LOW[0], HIGH[1], (LOW[2] + HIGH[2]) / 2])
BASE = [.05, .24, .8524]
TRAY = [.55, 0., .6751]


def sample(seed):
    rng = np.random.RandomState(seed)
    yaw = (rng.rand() - .5)*np.pi
    center = (LOW + HIGH)/2
    spawn = [center[0]+(rng.rand()-.5)*.1/SCALE,
             center[1]+(rng.rand()-.5)*.1/SCALE, LOW[2]+.01/SCALE]
    goal = [center[0]+.01*rng.randn(), center[1]+.01*rng.randn(), HIGH[2]-.04]
    return spawn, yaw, goal


def build():
    source = ROOT.parent / CFG["source_development"]
    rows = []
    seen = set()
    for seed, history in json.loads(source.read_text())["validation"].items():
        spawn, yaw, goal = sample(int(seed))
        assert np.allclose(np.array(goal)*SCALE,history["desired_goal"],atol=1e-12,rtol=0)
        assert np.allclose(START*SCALE,history["observation"][:3],atol=1e-6,rtol=0)
        quat = [0.,0.,float(np.sin(yaw/2)),float(np.cos(yaw/2))]
        signature = hashlib.sha256(json.dumps([spawn,quat,goal]).encode()).hexdigest()
        assert signature not in seen
        seen.add(signature)
        category = "negative-outer" if yaw < -np.pi/6 else "positive-outer" if yaw > np.pi/6 else "central"
        rows.append(dict(layout_id=f"org3b-{seed}",seed=int(seed),signature=signature,
            partition="development",category=category,category_definition="LP4 yaw bins; source has continuous layouts",
            units="world SI meters, radians, quaternion xyzw",source_pose_unsettled_m=spawn+quat,
            source_yaw_rad=yaw,source_settled_observation=history,goal_m=goal,
            psm_base_m=BASE,psm_base_yaw_deg=-110,psm_start_eef_m=START.tolist(),
            psm_source_nominal_q_si=[0,0,.10,0,0,0],tray_m=TRAY,
            validity="source development archive; target reset pending"))
    assert len(rows)==CFG["oracle_total"]
    (OUT/"source-layouts.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    print(f"{len(rows)} distinct archived development layouts; all generated goals agree")


if __name__=="__main__":
    build()
