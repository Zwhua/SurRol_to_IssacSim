"""Preregister a separate set of source-law demonstrations."""
import hashlib
import json

from layouts import CFG, OUT, ROOT, sample, BASE, TRAY, START, np

destination=OUT/"demo-layouts.json"
rows=[]
for seed in range(728900,728940):
    spawn,yaw,goal=sample(seed)
    quat=[0.,0.,float(np.sin(yaw/2)),float(np.cos(yaw/2))]
    rows.append(dict(layout_id=f"org3b-demo-{seed}",seed=seed,source_pose_unsettled_m=spawn+quat,
                     goal_m=goal,source_yaw_rad=yaw,category="negative-outer" if yaw < -np.pi/6
                     else "positive-outer" if yaw > np.pi/6 else "central",
                     partition="lp4-demonstration",psm_base_m=BASE,tray_m=TRAY,
                     psm_start_eef_m=START.tolist(),
                     signature=hashlib.sha256(json.dumps([spawn,quat,goal]).encode()).hexdigest()))
assert len({row["signature"] for row in rows})==40
known=json.loads((OUT/"source-layouts.json").read_text())
assert not {row["signature"] for row in known}&{row["signature"] for row in rows}
destination.write_text(json.dumps(rows,indent=2))
