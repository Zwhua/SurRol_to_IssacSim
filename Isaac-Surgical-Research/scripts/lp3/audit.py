"""Build immutable-source and real-rollout audit summaries."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from dataset import OUT, PROTOCOL, ROOT

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]

def write(name, object):
    (OUT/name).write_text(json.dumps(object,indent=2,allow_nan=False))

def mean(xs):
    return statistics.mean(xs) if xs else None

def sd_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def protection():
    freeze=read(OUT/"baseline-sha256.json")
    differences=[name for name,hexdigest in freeze.items()
                 if not (ROOT.parent/name).is_file() or sd_hash(ROOT.parent/name)!=hexdigest]
    earlier=ROOT/"runs/lp2"
    historical={}
    for mode in ("metadata","sha256"):
        name=f"protected-after-{mode}.json"
        old,new=read(earlier/name),read(OUT/name)
        changed=sorted(p for p in old.keys()|new.keys() if old.get(p)!=new.get(p))
        historical[mode]=dict(n=len(old),matches=not changed,differences=changed)
    write("protection.json",dict(lp1_lp2_frozen=len(freeze),differences=differences,historical=historical))

def episodes(path, policy=None):
    if (path/"episodes.json").exists():
        recorded = read(path/"episodes.json")
        if isinstance(recorded,list) and recorded and "final_mm" in recorded[0]:
            return recorded
    logs=path/"steps.jsonl"
    if not logs.exists():
        return []
    groups=defaultdict(list)
    for row in jsonl(logs):
        if row["step"]>0 and (policy is None or row.get("policy")==policy):
            groups[row["seed"]].append(row)
    indicators=("approach","aligned","closed","grasp_constraint_exists","needle_lifted","is_success")
    out=[]
    for rows in groups.values():
        if len(rows)!=50:
            continue
        ach=rows[-1]["observation"]["achieved_goal"]
        desired=rows[-1]["observation"]["desired_goal"]
        out.append(dict(full=all(r["stable"] for r in rows[-5:]), hold5=all(r["is_success"] for r in rows[-5:]),
            ever_both=any(all(r["contacts"]) for r in rows),
            return_sum=sum(r["reward"] for r in rows),
            final_mm=200*sum((a-b)**2 for a,b in zip(ach,desired))**.5,
            first_goal=next((r["step"] for r in rows if r["is_success"]),None),
            first_constraint=next((r["step"] for r in rows if r["grasp_constraint_exists"]),None),
            **{"ever_"+k:any(r[k] for r in rows) for k in indicators}))
    return out

def policy_results():
    lp2=ROOT/"runs/lp2"
    fixed={"Oracle":ROOT/"runs/lp1/pick-demo-01","T0":OUT/"t0-repeat-r2","T1":lp2/"eval-t1-01",
        "LP2 T2":lp2/"eval-ddpgbc-t2-01","C4-hold":lp2/"eval-c4-hold-01","scratch":lp2/"eval-ddpgbc-scratch-01"}
    perturb={k:lp2/f"{k.lower()}-perturbed-01" for k in ("T0","T1","T2")}
    perturb["LP3 T0 development"]=OUT/"t0-development"
    fixed.update({f"T2 step {step}":OUT/f"eval-t2-{step}" for step in (2,10,20,50,100)})
    fixed.update({f"{k} step {step}":OUT/f"eval-{k.lower()}-{step}"
                  for k in ("U1","U2","U3") for step in (10,50)})
    columns=("ever_approach","ever_aligned","ever_closed","ever_both","ever_grasp_constraint_exists",
        "ever_needle_lifted","ever_is_success","hold5","full")
    rows={}
    for label, group in (("fixed",fixed),("perturbed",perturb)):
        rows[label]={}
        for name,path in group.items():
            result=episodes(path)
            if not result:
                continue
            rows[label][name]=dict(n=len(result),source=str(path.relative_to(ROOT)),
                **{key:sum(r[key] for r in result) for key in columns},
                **{k:mean([r[k] for r in result if r[k] is not None])
                   for k in ("final_mm","return_sum","first_goal","first_constraint")})
    write("policy-comparison.json",rows)

def t2_summary():
    path=OUT/"t2-reproduction"/"actor_substeps.jsonl"
    if not path.exists():
        return
    records=jsonl(path)
    base=records[0]["probe_before"]
    measures=[]
    for row in records:
        probes=row["probe_after"]
        d=[sum((a-b)**2 for a,b in zip(first,current))**.5 for first,current in zip(base,probes)]
        measures.append(dict(step=row["actor_step"],kind=row["batch"],norm=d,
                      jaw_sign_flip=[(a[4]<0)!=(b[4]<0) for a,b in zip(base,probes)]))
    same=[r for r in records if r["cosine"] is not None]
    write("t2-mechanism.json",dict(observed_updates=len(records),probes=measures,
        negative_cosine=sum(r["cosine"]<0 for r in same),cosine_n=len(same),
        median_cosine=statistics.median(r["cosine"] for r in same) if same else None,
        demo_mask_mean=mean([r["mask"] for r in same]),
        demo_rl_mean=mean([r["rl_norm"] for r in same]),demo_bc_weighted_mean=mean([r["weighted_bc_norm"] for r in same]),
        adam_mean={kind:mean([r["adam_delta_l2"] for r in records if r["batch"]==kind]) for kind in ("online","demo")}))

def counters():
    paired=OUT/"paired/branches.jsonl"
    if not paired.exists():
        return
    from ranking import paired_rows
    branches=paired_rows()
    trace_index={}
    for source in ("paired","paired-clean","paired-fresh"):
        folder=OUT/source
        if not (folder/"summary.json").exists():
            continue
        traces=jsonl(folder/"steps.jsonl")
        start=0
        index=[]
        for row in jsonl(folder/"branches.jsonl"):
            elapsed=len(row["prefix"])
            end=start+50-elapsed
            tail=traces[start:end]
            assert [r["step"] for r in tail]==list(range(elapsed+1,51))
            assert {r["branch"] for r in tail}=={row["branch"]}
            assert tail[0]["action"]==row["action"]
            assert all(r["stable"] for r in tail[-5:])==row["full"]
            assert abs(sum(.99**i*r["reward"] for i,r in enumerate(tail))-row["mc"])<1e-10
            index.append(dict(anchor=row["seed"]-PROTOCOL["anchor_seed_base"],seed=row["seed"],branch=row["branch"],
                              original_anchor=row["anchor"],first_line=start+1,last_line=end))
            start=end
        assert start==len(traces)
        trace_index[source]=index
    write("paired-step-index.json",trace_index)
    groups=defaultdict(dict)
    for row in branches:
        groups[row["anchor"]][row["branch"]]=row
    summaries=[]
    non_tie=[]
    ties=[]
    for anchor,arms in sorted(groups.items()):
        base=arms["T0"]
        repeat=arms.get("T0-repeat")
        if repeat and base["reliable"] and repeat["reliable"]:
            threshold=max(.05,abs(base["mc"]-repeat["mc"]))
            for name,row in arms.items():
                if name in ("T0","T0-repeat") or not row["reliable"]:
                    continue
                delta=row["mc"]-base["mc"]
                (non_tie if abs(delta)>threshold else ties).append(dict(anchor=anchor,phase=base["phase"],
                    candidate=name,layout=base.get("layout",str(base["seed"])), delta=delta,threshold=threshold))
        summaries.append(dict(anchor=anchor,requested=base["phase"],actual=base["actual_phase"],
            noise=abs(base["mc"]-repeat["mc"]) if repeat else None,
            arms={key:{k:row[k] for k in ("reliable","mc","full","actual_phase","error")} for key,row in arms.items()}))
    changed=sum(row.get("recorded_anchor",row["anchor"])!=row["anchor"] for row in branches)
    write("paired-audit.json",dict(anchors=summaries,branches=len(branches),anchor_labels_recovered_from_seed=changed,valid_non_tie=non_tie,ties=ties,
        reliable=sum(row["reliable"] for row in branches),phases=dict(Counter(row["phase"] for row in branches))))

if __name__=="__main__":
    protection()
    policy_results()
    t2_summary()
    counters()
