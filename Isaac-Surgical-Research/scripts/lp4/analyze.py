"""Reduce raw LP4 runs and enforce the preregistered engineering gate."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from layouts import CFG, OUT, ROOT, SCALE, np

REPORT=ROOT/"reports/lp4"

def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else default

def raw(path):
    if path.is_file():
        with path.open() as stream:
            return [json.loads(line) for line in stream]
    return []

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")

def deltas(a,b):
    if a is None or b is None:
        return None
    q0,q1=[np.asarray(x["settled_pose_m"][3:]) for x in (a,b)]
    rot=2*np.arccos(np.clip(abs(np.dot(q0,q1)/(np.linalg.norm(q0)*np.linalg.norm(q1))),0,1))
    return dict(marker_m=float(np.linalg.norm(np.subtract(a["settled_marker_m"],b["settled_marker_m"]))),
                angle_rad=float(rot),eef_m=float(np.linalg.norm(np.subtract(a["eef"][:3],b["eef"][:3]))))

def reduce_run(run):
    folders=[OUT/run,*sorted(OUT.glob(f"{run}-resume-*"))]
    episodes={}
    reset={}
    events={}
    for d in folders:
        good={f"{r['policy']}:{r['layout']}":r for r in raw(d/"episodes.jsonl")}
        episodes.update(good)
        reset.update({r["key"]:r["reset"] for r in raw(d/"steps.jsonl") if r["step"]==0 and r["key"] in good})
        for e in raw(d/"grasp-events.jsonl"):
            if e["key"] in good:
                events.setdefault(e["key"],[]).append(e)
    return list(episodes.values()),reset,[e for group in events.values() for e in group]


def full_step_logs(run):
    """Return complete, nonduplicated episode traces from resource-safe segments."""
    full={}
    for folder in [OUT/run,*sorted(OUT.glob(f"{run}-resume-*"))]:
        allowed={f"{x['policy']}:{x['layout']}" for x in raw(folder/"episodes.jsonl")}
        traces=defaultdict(list)
        for row in raw(folder/"steps.jsonl"):
            if row["key"] in allowed:
                traces[row["key"]].append(row)
        for key, rows in traces.items():
            if len(rows)==51:
                full[key]=rows
    return full


def summarize(episodes):
    groups=defaultdict(list)
    for row in episodes:
        groups[row["policy"]].append(row)
    result={}
    for key, rows in groups.items():
        vals=dict(n=len(rows),unique=len({r["layout"] for r in rows}),median_mm=statistics.median(r["final_mm"] for r in rows),
                  mean_return=statistics.mean(r["return_sum"] for r in rows))
        vals.update({flag:sum(r[flag] for r in rows) for flag in ("approach","aligned","jaw_closed","same_object_contact",
            "ever_grasp","ever_lift","is_success","final","hold5","full","ever_single")})
        def failure(row):
            for flag, label in (("approach","no_approach"),("same_object_contact","no_bilateral_contact"),
                                ("ever_grasp","no_constraint"),("ever_lift","no_lift"),("is_success","no_target")):
                if not row[flag]:
                    return label
            return "hold_failed"
        vals["categories"]={c:dict(n=len(group),full=sum(r["full"] for r in group),
                                  failures=dict(Counter(failure(r) for r in group if not r["full"])))
            for c in sorted({v["category"] for v in rows}) for group in [[v for v in rows if v["category"]==c]]}
        vals["failures"]=dict(Counter(failure(r) for r in rows if not r["full"]))
        result[key]=vals
    return result

def run():
    source=read(OUT/"source-layouts.json",[])
    episodes,resets,events=reduce_run("development")
    by_policy=summarize(episodes)
    by_key={(row["policy"],row["layout"]):row for row in episodes}
    layouts=[]
    for item in source:
        name=item["layout_id"]
        first=resets.get(f"oracle:{name}")
        other=resets.get(f"random:{name}")
        repeat=resets.get(f"oracle_repeat:{name}")
        if first:
            marker=np.array(item["source_settled_observation"]["achieved_goal"])/SCALE
            speed=np.linalg.norm(first["needle_velocity"][:3])
            valid=first["eef_error_m"]<=CFG["initial_eef_error_m"] and speed<=CFG["initial_needle_speed_m_s"] and (
                not first["constraint"]) and all(np.isfinite(first["q"])) and first["tray_contact"]
            source_distance=float(np.linalg.norm(marker-first["settled_marker_m"]))
        else:
            valid=False
            source_distance=None
        layouts.append(dict(**{k:v for k,v in item.items() if k!="validity"},
            isaac_reset=first,random_reset_error=deltas(first,other),oracle_repeat_error=deltas(first,repeat),
            isaac_marker_error_vs_source_m=source_distance, validity="PASS" if valid else "NOT_RUN" if not first else "FAIL"))
    joint=[e for e in events if e["event"]=="joint_authored"]
    violations=[]
    for event in joint:
        if event["touches"]!=[True,True] or event["needle"]!="/World/Needle":
            violations.append(event)
    reset_repeats=[it["oracle_repeat_error"] for it in layouts if it["oracle_repeat_error"]]
    metric_repeats=[it["random_reset_error"] for it in layouts if it["random_reset_error"]]
    checks=dict(
        layout_coverage=len(layouts)==30 and sum(it["validity"]=="PASS" for it in layouts)==30,
        replay=len(reset_repeats)>=5 and all(d["marker_m"]<=CFG["repeat_marker_m"] and d["angle_rad"]<=CFG["repeat_angle_rad"] for d in reset_repeats),
        her_contract=(OUT/"her-contract.json").is_file(),
        contacts=not violations and len({row["seed"] for row in joint})>=5,
        oracle=by_policy.get("oracle",{}).get("n")==30 and by_policy["oracle"]["full"]>=CFG["oracle_full_min"],
        random=by_policy.get("random",{}).get("n")==30 and by_policy["random"]["full"]<=CFG["random_full_max"])
    complete=len(episodes)==65 and any(p.is_file() for p in [OUT/"development/summary.json",*(d/"summary.json" for d in OUT.glob("development-resume-*"))])
    release=complete and all(checks.values())
    gate=dict(status="PASS" if release else "FAIL" if complete and checks["her_contract"] else "BLOCKED",release=release,
              checks=checks,limits=CFG,counts=by_policy,
              resets=len(resets),repeat_resets=len(reset_repeats),other_policy_resets=len(metric_repeats),
              grasp_events=dict(authored=len(joint),layouts=len({j["seed"] for j in joint}),
                  unsafe_authors=len(violations),release=Counter(e["reason"] for e in events if e["event"]=="joint_removed")))
    save(REPORT/"LP4_ORACLE_GATE.json",gate)
    save(REPORT/"LP4_LAYOUT_MANIFEST.json",layouts)
    policy_runs={}
    for p in ("pilot","development","policies","demonstrations","bc-evaluation","mechanism","mechanism-loss","rl-evaluation","correction","correction-evaluation"):
        ep,_,ee=reduce_run(p)
        policy_runs[p]=summarize(ep)
    save(OUT/"comparison.json",policy_runs)
    print(json.dumps(dict(gate=gate["status"],checks=checks,oracle=by_policy.get("oracle"),random=by_policy.get("random")),ensure_ascii=False))

if __name__=="__main__":
    run()
