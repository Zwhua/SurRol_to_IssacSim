"""Aggregate frozen historical observations and native evaluation journals."""
import json
import math
import shutil
from collections import Counter, defaultdict
from statistics import mean
from freeze_history import ROOT, REPO, OUT, dump, sha
from sealed import SOURCE, PLAN, EPISODES, read

R=ROOT/"reports/lp6"
R.mkdir(exist_ok=True)

def rows(path):
    if path.suffix==".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    value=read(path)
    return value if isinstance(value,list) else value["rows"]

def report(name,title,*body):
    (R/(name+".md")).write_text("# "+title+"\n\n"+"\n\n".join(body)+"\n",encoding="utf-8")

def table(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |"]+
        ["| "+" | ".join(map(str,line))+" |" for line in rows])

def wilson(k,n):
    if not n:
        return None
    z=1.95996398454
    d=1+z*z/n
    p=k/n
    c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,c-h), min(1,c+h)]

def pair_stats(policies,seeds):
    a,b=policies
    matched=[seed for seed in seeds if seed in a and seed in b]
    c=Counter(str(int(a[s]["full"]))+str(int(b[s]["full"])) for s in matched)
    n=len(matched)
    added,lost=c["01"],c["10"]
    d=added+lost
    p=min(1.,2*sum(math.comb(d,j) for j in range(min(added,lost)+1))/2**d) if d else (1. if n else None)
    return dict(n=n, M0=c["11"]+lost, M1=c["11"]+added, kept=c["11"], recovered=added, forgotten=lost,
        prior_success=c["11"]+lost, prior_failure=c["00"]+added, net=added-lost, paired_rd=(added-lost)/n if n else None,
        mcnemar_p=p, wilson_M0=wilson(c["11"]+lost,n),wilson_M1=wilson(c["11"]+added,n),
        transitions={k:c[k] for k in ("00","01","10","11")})

def collect_sealed():
    plan=read(PLAN)
    wanted={x["seed"]:x for x in plan["layouts"]}
    assert all(all(math.isclose(5*a,b,rel_tol=0,abs_tol=1e-10) for a,b in zip(x["goal_m"],x["source_layout"]["desired_goal"])) for x in wanted.values())
    source=read(SOURCE/"evaluation/trained.json")
    original=read(SOURCE/"TEST_LAYOUT_MANIFEST.json")
    assert sha(SOURCE/"TEST_LAYOUT_MANIFEST.json")==plan["layout_sha"]
    assert source["checkpoint_sha256"]==read(SOURCE/"MODEL_FREEZE_MANIFEST.json")["models"]["trained"]["sha256"]
    assert list(wanted)==original["seeds"][:30] and plan["policy_order"]==["M0","M1"]
    assert [r["seed"] for r in source["rows"]]==original["seeds"]
    assert all(x["source_layout"]==original["layouts"][str(seed)] for seed,x in wanted.items())
    dump(OUT/"sealed-plan-verification.json",dict(source_results_sha256=sha(SOURCE/"evaluation/trained.json"),
         plan_sha256=sha(PLAN),manifest_sha256=plan["layout_sha"],order_verified=True))
    assert all(r["layout"]==original["layouts"][str(r["seed"])] for r in source["rows"])
    assert all(all(x["constraint_matches"] for x in r["trace"]) for r in source["rows"])
    policies={p:{} for p in plan["policy_order"]}
    flat=[]
    for f in sorted(EPISODES.glob("*.json")):
        r=read(f)
        s,p=r["seed"],r["policy"]
        steps=rows(ROOT/r["steps"].replace(chr(92),"/"))
        assert s in wanted and s not in policies[p] and r["category"]==wanted[s]["category"]
        assert [x["step"] for x in steps]==list(range(51))
        assert all("teacher_action" not in x and "teacher_control" not in x for x in steps)
        assert r["full"]==steps[-1]["complete_success"]
        r["reset"]=steps[0]["reset"]
        policies[p][s]=r
        flat.append(r)
    paired=pair_stats((policies["M0"],policies["M1"]), list(wanted))
    categories={category:pair_stats((policies["M0"],policies["M1"]),[s for s,r in wanted.items() if r["category"]==category])
           for category in sorted({r["category"] for r in wanted.values()})}
    dump(OUT/"org-layout-results.json",flat)
    bullet={r["seed"]:r["stages"]["stable"] for r in source["rows"]}
    cross={str(i)+str(j):0 for i in range(2) for j in range(2)}
    for s,row in policies["M0"].items():
        cross[str(int(bullet[s]))+str(int(row["full"]))]+=1
    return dict(plan_n=len(wanted),paired=paired,categories=categories,
        marginals={p:dict(n=len(rs),success=sum(r["full"] for r in rs.values()),
           metrics={k:sum(r[k] for r in rs.values()) for k in ("approach","aligned","jaw_closed","same_object_contact","ever_grasp","ever_lift","is_success","final","hold5","full")},
           mean_final_mm=mean(r["final_mm"] for r in rs.values()) if rs else None,
           mean_reward=mean(r["average_reward"] for r in rs.values()) if rs else None,
           pending=[s for s in wanted if s not in rs]) for p,rs in policies.items()},
        source=dict(n=100,full=sum(bullet.values()),subset_n=len(wanted),subset_full=sum(bullet[s] for s in wanted),
           paired_bullet_to_isaac_M0=cross,paired_n=len(policies["M0"]),source="../3D-Final-Evaluation/evaluation/trained.json"))

def histories():
    items=[]
    def rec(task,model,group,algorithm,cost,path,metric,policy=None,role="Isaac 开发",unique=None):
        full=REPO/path if path.startswith(("1B-Final","2-Final","3D-Final")) else ROOT/path
        if not full.is_file():
            raise FileNotFoundError(full)
        rr=rows(full)
        if policy:
            rr=[x for x in rr if x["policy"]==policy]
        def get(row,key):
            for part in key.split("."):
                row=row[part]
            return row
        vals=[bool(get(r,metric)) for r in rr]
        item=dict(task=task,model=model,group=group,algorithm=algorithm,cost=cost,source=path,role=role,
            n=len(vals),success=sum(vals),unique_layouts=unique if unique is not None else len(vals),metric=metric)
        if task=="Reach" and rr:
            item["reach_stats"]={k:sum(row.get(k,False) for row in rr) for k in ("ever","final","hold5")}
            if "final_mm" in rr[0]:
                item["reach_stats"]["mean_final_mm"]=mean(row["final_mm"] for row in rr)
                item["reach_stats"]["mean_return"]=mean(row["episode_return"] for row in rr)
        items.append(item)
    def reach(*a,**kw):rec("Reach",*a,**kw)
    def fix(*a,**kw):rec("Fixed",*a,**kw)
    def org(*a,**kw):rec("Org",*a,**kw)
    reach("71254","A","DDPG/HER","历史选中检查点","1B-Final/evaluation/test_trained_71254.json","final_success",role="Bullet 历史测试")
    reach("Random","控制","随机","0","runs/local/reach-dev-01/episodes.json","final","random")
    reach("Oracle","控制","规则","0","runs/local/reach-dev-01/episodes.json","final","oracle")
    for model,g,base,cost in (("71254","B","historical","同一历史检查点"),("Isaac1000","C","after","1000 环境步"),("Isaac5000","C","5000","5000 环境步")):
        reach(model,g,"DDPG/HER",cost,f"runs/local/rl-eval-{base}/episodes.json","final")
    for model,algorithm,path in (("BC","BC","bc"),("72411","DDPGBC","ddpgbc_72411"),("72412","DDPGBC","ddpgbc_72412")):
        fix(model,"A",algorithm,"历史检查点",f"2-Final/evaluation/test_{path}.json","stages.stable",role="Bullet 固定重复",unique=1)
    for name,p,g in (("Random","random","控制"),("Oracle","oracle","控制"),("BC","bc","B"),("72411","ddpgbc_72411","B"),("72412","ddpgbc_72412","B")):
        fix(name,g,"规则" if g=="控制" else "BC" if name=="BC" else "DDPGBC","固定布局重复","runs/lp1/"+("pick-dev-01" if g=="控制" else "pick-history-01")+"/episodes.json","full",p,unique=1)
    for model,g,algo,folder,cost in (
      ("T1","D","监督适配","lp2/eval-t1-01","1500 条动作、100 次更新"),
      ("T2","E","DDPGBC 微调","lp2/eval-ddpgbc-t2-01","250 环境步"),
      ("C4-hold","C","改进 BC","lp2/eval-c4-hold-01","1000 次更新、143 条新恢复标签"),
      ("DDPG/HER","C","DDPG/HER","lp1/pick-her-eval-01","1000 环境步"),
      ("DDPGBC","C","DDPGBC","lp2/eval-ddpgbc-scratch-01","1000 环境步")):
        fix(model,g,algo,cost,f"runs/{folder}/episodes.json","hold5" if model=="DDPG/HER" else "full",unique=1)
    org("M0","A","DDPGBC","30000 步拓展","3D-Final-Evaluation/evaluation/trained.json","stages.stable",role="Bullet 历史封存")
    for model,g,algo,cost,folder,p in (
      ("Random","控制","随机","0","development","random"),("Oracle","控制","规则","0","development","oracle"),
      ("M0","B","DDPGBC","30000 步拓展","policies","historical_trained"),
      ("连续 BC","C","BC","1200 条训练动作","bc-evaluation","bc_continuous"),
      ("分类 BC","C","BC","1200 条训练动作","bc-evaluation","bc_classifier"),
      ("纠正 BC","C","BC","5 个纠正布局","correction-evaluation",None),
      ("DDPG/HER","C","DDPG/HER","1000 环境步","rl-evaluation",None)):
        org(model,g,algo,cost,f"runs/lp4/{folder}/episodes.jsonl","full",p)
    org("M1","D","监督适配","24 布局、1200 条动作、100 次更新","runs/lp5/phase1-1/episodes.jsonl","full","M1")
    return items
