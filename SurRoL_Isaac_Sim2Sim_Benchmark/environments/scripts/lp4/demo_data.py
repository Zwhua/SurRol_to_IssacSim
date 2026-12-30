"""Audit and pack complete native demonstrations by distinct layout."""
import hashlib
import json

from analyze import full_step_logs, reduce_run
from layouts import OUT, ROOT, np

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False))

def build_dataset():
    outcomes={r["layout"]:r for r in reduce_run("demonstrations")[0]}
    successful=sorted(k for k,r in outcomes.items() if r["full"])
    if len(successful)<30:
        raise ValueError("Fewer than 30 successful, distinct demonstration layouts")
    traces={k.split(":",1)[1]:v for k,v in full_step_logs("demonstrations").items()}
    train,valid=successful[:-6],successful[-6:]
    records=[]
    def arrays(ids):
        states, targets=[],[]
        for key in ids:
            rows=traces[key]
            assert len(rows)==51 and rows[-1]["truncated"]
            obs=[r["observation"] for r in rows]
            move=[r["action"] for r in rows[1:]]
            states.extend(o["observation"]+o["desired_goal"] for o in obs[:-1])
            targets.extend(move)
            signatures=lambda x:hashlib.sha256(np.asarray(x,dtype=np.float32).tobytes()).hexdigest()
            initial=rows[0]["reset"]
            coverage={field:sum(r[field] for r in rows[1:]) for field in ("approach","aligned","same_object_contact",
                      "grasp_constraint_exists","stable_step")}
            coverage["transport"]=sum(r["grasp_constraint_exists"] and r["lift_m"]>.005 for r in rows[1:])
            records.append(dict(layout_id=key,partition="validation" if key in valid else "train",
                 source_unsettled=initial["pre_settle_pose_m"],settled_marker_m=initial["settled_marker_m"],
                 desired_goal=obs[0]["desired_goal"],stage_steps=coverage,
                 action_signature=signatures(move),achieved_signature=signatures([o["achieved_goal"] for o in obs]),
                 close_steps=sum(a[4]<0 for a in move),
                 first_close=next((i for i,a in enumerate(move,1) if a[4]<0),None),
                 first_grasp=outcomes[key]["first_grasp"],first_goal=outcomes[key]["first_goal"]))
        return np.array(states,dtype=np.float32),np.array(targets,dtype=np.float32)
    train_data,valid_data=arrays(train),arrays(valid)
    dump(ROOT/"reports/lp4/LP4_DATA_SPLIT.json",dict(train=train,validation=valid,
        development="source validation seeds 720001–720030",sealed_final="NOT_RUN",
        rejected=[k for k in outcomes if k not in successful]))
    dump(OUT/"demo-diversity.json",dict(attempted=len(outcomes),success=len(successful),records=records,
         unique_actions=len({r["action_signature"] for r in records}),
         unique_achieved=len({r["achieved_signature"] for r in records})))
    return train_data,valid_data

if __name__=="__main__":
    training,validation=build_dataset()
    print(f"{len(training[0])} training and {len(validation[0])} validation transitions on distinct layouts")

