"""Same-state ranking, Wilson intervals and Actor release criteria."""
from collections import defaultdict
import math
from dataset import OUT, PROTOCOL
from audit import jsonl as read_jsonl

def wilson(correct,n):
    if not n:
        return None
    z=1.96
    p=correct/n
    scale=1+z*z/n
    middle=(p+z*z/(2*n))/scale
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return [middle-radius,middle+radius]


def paired_rows():
    rows=[]
    for run in ("paired","paired-clean","paired-fresh"):
        path=OUT/run/"branches.jsonl"
        if (OUT/run/"summary.json").exists() and path.exists():
            for row in read_jsonl(path):
                if run=="paired-clean":
                    row["recorded_anchor"]=row["anchor"]
                    row["anchor"]=row["seed"]-PROTOCOL["anchor_seed_base"]
                rows.append(row)
    return rows


def ranking(score, branches):
    records = []
    by_anchor=defaultdict(dict)
    for row in branches:
        by_anchor[row["anchor"]][row["branch"]]=row
    for anchor, arms in by_anchor.items():
        if not {"T0","T0-repeat"}.issubset(arms):
            continue
        base, repeat = arms["T0"], arms["T0-repeat"]
        noise = abs(base["mc"]-repeat["mc"])
        threshold = max(PROTOCOL["tie_floor"],noise)
        for name in ("Oracle","T2","perturb"):
            if name not in arms:
                continue
            alt = arms[name]
            qb,qa = score([base["x"],base["x"]],[base["action"],alt["action"]])
            dq, dg = qa-qb, alt["mc"]-base["mc"]
            reliable=all(row["reliable"] for row in (base,repeat,alt))
            tie=abs(dg)<=threshold
            records.append(dict(anchor=anchor, phase=base["phase"], candidate=name, layout=base.get("layout",str(base["seed"])),
                q_t0=qb, q_action=qa, q_gap=dq, mc_gap=dg, threshold=threshold, reliable=reliable, tie=tie,
                active=dq>=0, correct=(dq>=0)==(dg>0) if reliable and not tie else None))
    valid=[r for r in records if r["correct"] is not None]
    sections={}
    for stage in ("all","approach","close","transport","hold","Oracle"):
        subset=[r for r in valid if stage=="all" or stage in (r["phase"],r["candidate"])]
        right=sum(r["correct"] for r in subset)
        sections[stage] = dict(n=len(subset),anchors=len({r["anchor"] for r in subset}),layouts=len({r["layout"] for r in subset}),correct=right,
            accuracy=right/len(subset) if subset else None, pair_wilson95=wilson(right,len(subset)),
            false_activation=sum(r["active"] and not r["correct"] for r in subset),
            false_suppression=sum(not r["active"] and not r["correct"] for r in subset))
    return dict(sections=sections,records=records)


def assess(results, before, after):
    gate=PROTOCOL["gate"]
    checks=[]
    v0=results["V0"][0]["mc"]["mae"]
    for name, points in results.items():
        if name=="V0":
            continue
        # Pick a checkpoint using grouped value validation alone, before accepting ranking.
        eligible=[p for p in points if p["updates"]>(PROTOCOL["mc_warm_updates"] if name=="V3" else 0)]
        best=min(eligible, key=lambda x:x["mc"]["mae"])
        ranks=best["ranking"]["sections"]
        rank=ranks["all"]
        conditions=dict(frozen=before==after,finite=best["finite"],
            bounds=best["bounds"]["allowed"] and best["target_bounds"]["allowed"],
            mc_gain=best["mc"]["mae"] <= v0*(1-gate["minimum_mae_relative_gain"]),
            coverage=rank["n"]>=gate["minimum_non_tie_pairs"] and rank["layouts"]>=gate["minimum_independent_anchors"],
            ranking=rank["accuracy"] is not None and rank["accuracy"]>=gate["minimum_accuracy"],
            critical=all(ranks[stage]["n"]>=gate["minimum_per_critical_stage"] and
                ranks[stage]["accuracy"]>=gate["minimum_accuracy"] for stage in ("approach","close")))
        observed=dict(mc_mae=best["mc"]["mae"], v0_mae=v0, accuracy=rank["accuracy"],
            reliable_non_tie_pairs=rank["n"], independent_layouts=rank["layouts"],
            approach=ranks["approach"], closing=ranks["close"],
            critic_bounds=best["bounds"], target_bounds=best["target_bounds"])
        checks.append(dict(group=name, updates=best["updates"],checks=conditions, observed=observed,
                           pass_gate=all(conditions.values())))
    enough=any(row["checks"]["coverage"] for row in checks)
    status="PASS" if any(row["pass_gate"] for row in checks) else "FAIL" if enough else "BLOCKED"
    return dict(status=status,actor_release=status=="PASS",limits=gate,scores=checks,
                actor_steps=0, before=before,after=after)


