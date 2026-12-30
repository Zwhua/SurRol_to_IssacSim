"""Independently count PyBullet constraints during a frozen replay."""
from pathlib import Path
import sys

import org_adapter
import evaluate_pick
from common import bullet,dump
from instrument import sample

telemetry=[]


def checked_sample(env,obs,action,step,reward,hit,previous):
    row=sample(env,obs,action,step,reward,hit,previous)
    u=env.unwrapped
    physical=[]
    for i in range(bullet.getNumConstraints()):
        cid=bullet.getConstraintUniqueId(i)
        info=bullet.getConstraintInfo(cid)
        if (info[0],info[2],info[4])==(u.psm1.body,u.obj_id,bullet.JOINT_FIXED):
            physical.append(cid)
    expected=[] if row['constraint'] is None else [row['constraint']]
    assert physical==expected,dict(step=step,observed=physical,expected=expected)
    telemetry.append(dict(step=step,physical_ids=physical,tracked_id=row['constraint'],
                          fingers=row['finger_counts'],native=row['success'],stable=row['stable_step']))
    return row


if __name__=='__main__':
    evaluate_pick.sample=checked_sample
    evaluate_pick.main()
    dump(Path(sys.argv[2]).with_suffix('.constraints.json'),telemetry)
