"""Recheck archived layouts in frozen Bullet task and record matched controls."""
import contextlib
import io
import json
from pathlib import Path
import sys

from layouts import CFG, OUT, ROOT, SCALE, np

repo=ROOT.parent
for path in ("1A/.deps","1A","1B","1B-HER","2-NeedlePick","2C-NeedlePick-Demo","2-Final","3B-RandomLayout-DDPGBC"):
    sys.path.append(str(repo/path))
from org_adapter import Episodes, ENTRY
from common import bullet
from instrument import layout, sample, episode_summary

def run():
    source=json.loads((OUT/"source-layouts.json").read_text())
    matched=[r for r in source if r["seed"] in CFG["repeat_seeds"]]
    records=[]
    manager=Episodes()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for case in matched:
                env,obs=manager.start(case["seed"])
                u=env.unwrapped
                actual=layout(env,obs)
                assert actual==case["source_settled_observation"]
                n=bullet.getNumJoints(u.psm1.body)
                q=[bullet.getJointState(u.psm1.body,i)[0] for i in range(n)]
                names=[bullet.getJointInfo(u.psm1.body,i)[1].decode() for i in range(n)]
                markers=actual["achieved_goal"]
                spawn=case["source_pose_unsettled_m"]
                base=bullet.getBasePositionAndOrientation(u.psm1.body)
                inertia=bullet.getDynamicsInfo(u.psm1.body,-1)
                inv=bullet.invertTransform(inertia[3],inertia[4])
                base_link=bullet.multiplyTransforms(base[0],base[1],inv[0],inv[1])
                assert np.allclose(np.asarray(base_link[0])/SCALE,case["psm_base_m"],atol=.001), (base,base_link)
                trace=[]
                last=None
                for step in range(1,51):
                    action=env.get_oracle_action(obs)
                    obs,r,done,info=env.step(action)
                    row=sample(env,obs,action,step,float(r),bool(info["is_success"]),last)
                    last=row["constraint"]
                    assert bool(done)==(step==50)
                    trace.append(row)
                outcome=episode_summary(trace)
                records.append(dict(seed=case["seed"],layout_id=case["layout_id"],entry=ENTRY,
                    spawn_m=spawn,settled_marker_m=(np.asarray(markers)/SCALE).tolist(),
                    source_q_names=names,source_joint_positions=q,source_prismatic_units="historical length scale 5",
                    base_inertial_scaled=base,base_link_scaled=base_link,source_observation=actual,trace=trace,outcome=outcome))
    finally:
        manager.close()
    (OUT/"source-replay.json").write_text(json.dumps(records,indent=2,allow_nan=False))
    print("Bullet matched layouts",len(records),"full",sum(r["outcome"]["stages"]["stable"] for r in records))

if __name__=="__main__":
    run()
