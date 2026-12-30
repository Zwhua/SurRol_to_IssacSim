"""Publication figures from LP6 and the frozen mechanism experiments."""
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from freeze_history import ROOT, OUT
from sealed import read

F=ROOT/"figures/lp6"
F.mkdir(exist_ok=True)

def finish(fig,name,note):
    fig.text(.02,.025,note,fontsize=8,color="#445161",wrap=True)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(F/(name+".png"),dpi=170)
    plt.close(fig)

def main():
    s=read(OUT/"summary.json")
    p=s["paired"]["paired"]
    d=s["models"]
    fig,ax=plt.subplots(1,3,figsize=(13,4.5),sharey=True)
    for a,task,selected in zip(ax,("Reach","Fixed","Org"),(("Oracle","71254","Isaac5000"),("Oracle","72411","C4-hold"),("Oracle","M0","M1"))):
        rows=[next(r for r in d if r["task"]==task and r["model"]==m and r["role"]=="Isaac 开发") for m in selected]
        a.bar(range(3),[r["success"]/r["n"] for r in rows],color=["#4a718b","#3350a1","#c66c47"])
        a.set_xticks(range(3),selected)
        a.set_title(task)
        for i,r in enumerate(rows):a.text(i,r["success"]/r["n"]+.03,f"{r['success']}/{r['n']}",ha="center")
        a.set_ylim(0,1.2)
    ax[0].set_ylabel("Endpoint success fraction")
    finish(fig,"01_three_tasks","Isaac development. Reach DDPG/HER 5000 steps (Final); fixed C4-hold BC 1000 updates, one layout; Org M1 supervised 100 updates (Full). Source: summary.json.")
    fig,axes=plt.subplots(2,1,figsize=(14,7.6))
    names={"连续 BC":"BC-cont","分类 BC":"BC-jaw","纠正 BC":"BC-corr"}
    for axis,title,roles in (
        (axes[0],"Archived source tests and Isaac development",{"Bullet 历史测试","Bullet 固定重复","Bullet 历史封存","Isaac 开发"}),
        (axes[1],"LP6 independent conditions",{"Isaac 封存探索","Isaac 新独立工况","Isaac 独立合法小扰动"})):
        axis.axis("off")
        axis.set_title(title,loc="left",fontsize=12,fontweight="bold")
        matrix=[]
        for task in ("Reach","Fixed","Org"):
            matrix.append(["\n".join(f'{names.get(x["model"],x["model"])}  {x["success"]}/{x["n"]}'
                   for x in d if x["task"]==task and x["group"]==g and x["role"] in roles and x["n"])
                   or "—" for g in "ABCDEF"])
        chart=axis.table(cellText=matrix,colLabels=list("ABCDEF"),rowLabels=["Reach","Fixed","Org"],
                         bbox=[.07,.09,.92,.82],cellLoc="center")
        chart.auto_set_font_size(False)
        chart.set_fontsize(9)
        for (i,j),cell in chart.get_celld().items():
            cell.set_edgecolor("#c9d3dc")
            cell.set_facecolor("#e4ecf5" if i==0 or j==-1 else "#ffffff" if i%2 else "#f2f5f8")
    finish(fig,"02_cross_engine_matrix","A Bullet→Bullet, B Bullet→Isaac, C Isaac learning, D supervision, E RL adaptation, F reverse transfer. Full protocols and costs: LP6_CROSS_ENGINE_MATRIX.md.")
    fig,a=plt.subplots(figsize=(7,4.5))
    if p["n"]:
        for i,model in enumerate(("M0","M1")):
            k=p[model]; q=k/p["n"]; lo,hi=p["wilson_"+model]
            a.errorbar(i,q,yerr=[[max(0,q-lo)],[max(0,hi-q)]],fmt="o",capsize=5,color=["#3350a1","#c66c47"][i])
            a.text(i+.03,q,f'{k}/{p["n"]}')
    a.set(xticks=[0,1],xticklabels=["M0","M1"],xlim=(-.4,1.45),ylim=(0,1.03),ylabel="Full success fraction",title="Isaac paired sealed subset")
    finish(fig,"03_sealed_comparison","Original cohort first 30. M0 source DDPGBC; M1 100 supervised updates. Wilson 95% marginal intervals. Source: paired-summary.json.")
    fig,a=plt.subplots(figsize=(5.6,4.5))
    z=np.array([[p["transitions"][str(i)+str(j)] for j in (0,1)] for i in (0,1)])
    a.imshow(z,cmap="Blues",vmin=0,vmax=max(1,z.max()))
    for i in range(2):
        for j in range(2):a.text(j,i,z[i,j],ha="center",va="center",color="white" if z[i,j]>z.max()/2 else "#222222")
    a.set(xticks=[0,1],yticks=[0,1],xticklabels=["Fail","Success"],yticklabels=["Fail","Success"],xlabel="M1",ylabel="M0",title=f"Sealed transitions, paired n={p['n']}")
    finish(fig,"04_paired_transitions","Full physical success over matched layouts. M0 DDPGBC and M1 supervised 100 updates. Source: paired-summary.json.")
    fig,a=plt.subplots(figsize=(8,4.5))
    cat=s["paired"]["categories"]
    for i,m in enumerate(("M0","M1")):
        a.bar(np.arange(len(cat))+(i-.5)*.34,[v[m]/v["n"] if v["n"] else 0 for v in cat.values()],width=.34,label=m)
    a.set_xticks(range(len(cat)),[f"{k}\nn={v['n']}" for k,v in cat.items()])
    a.set(ylim=(0,1),ylabel="Full success fraction",title="Sealed layout categories")
    a.legend()
    finish(fig,"05_layout_categories","Matched exploratory subset. M0 DDPGBC; M1 supervised 100 updates. Categories defined by source needle yaw. Source: paired-summary.json.")
    x=read(ROOT/"runs/lp5/cross-engine.json")["rows"]
    fig,a=plt.subplots(figsize=(9,4.4))
    for k,label in (("first_action_step","Action"),("first_eef_step","EEF"),("first_marker_step","Marker")):
        a.plot([r["seed"]-720000 for r in x],[r[k] if r[k] is not None else np.nan for r in x],".",label=label)
    a.set(xlabel="Matched development layout index",ylabel="First divergent step",title="First Bullet–Isaac divergence")
    a.legend()
    finish(fig,"06_first_divergence","n=30 development layouts under historical DDPGBC 30k extension. Action L-inf >0.1; EEF or marker >2 mm. Missing means threshold not crossed. Source: LP5 cross-engine.json.")
    for src,dst in (("08_updates_success","07_fixed_actor_degradation"),("02_td_mc","09_critic_td_mc")):
        shutil.copyfile(ROOT/f"figures/lp3/{src}.png",F/(dst+".png"))
    fig,a=plt.subplots(figsize=(7.5,4.5))
    diag=read(ROOT/"runs/lp5/bc-diagnosis.json")
    offline=[diag[k]["validation"]["close_recall"] for k in ("BC","BC-classifier")]
    closed=[next(r for r in d if r["task"]=="Org" and r["model"]==m) for m in ("连续 BC","分类 BC")]
    a.bar(np.arange(2)-.18,offline,width=.36,label="Offline close recall")
    a.bar(np.arange(2)+.18,[r["success"]/r["n"] for r in closed],width=.36,label="Native full success")
    a.set(xticks=[0,1],xticklabels=["Continuous BC","Classifier BC"],ylim=(0,1),ylabel="Fraction")
    a.legend()
    finish(fig,"08_bc_offline_closed_loop","BC: 24 training layouts (1200 actions). Offline 6 validation layouts; native 30 development layouts/model. Distinct denominators and metrics. Source: LP5 bc-diagnosis.json and LP4 bc-evaluation.")
    fig,(a,cost)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={"width_ratios":[1.4,1]})
    res=s["resource_batches"]
    a.plot(range(1,len(res)+1),[r["min_free_mib"] for r in res],"o-",label="Min free")
    a.plot(range(1,len(res)+1),[r["peak_private_mib"] for r in res],"s-",label="Peak Kit private")
    a.axhline(1024,color="#a33c35",linestyle="--",label="1 GiB boundary")
    a.set(xlabel="Native batch",ylabel="MiB",title="Inference resource use")
    a.legend(fontsize=8)
    timings=s["training_wall_seconds"]
    yy=np.arange(len(timings))
    values=[v for _,v,_ in timings]
    cost.barh(yy,values,color="#527893")
    cost.set_yticks(yy,["Reach HER 5k","Fixed DDPGBC 1k","Fixed T2 250","M1 100","M1 500","M1 1000"])
    cost.invert_yaxis()
    cost.set_xscale("log")
    cost.set(xlabel="Wall time (s, log scale)",title="Training and adaptation costs")
    for i,v in enumerate(values):
        cost.text(v*1.06,i,f"{v:.2f}",va="center",fontsize=8)
    cost.set_xlim(max(.1,min(values)/2),max(values)*2)
    finish(fig,"10_batch_resources","Kit/Python measurements come from actual native inference. Training or adaptation timings were captured independently in prior runs. Source: summary.json.")
    (F/"README.md").write_text(
      "07 and 09 reuse the frozen LP3 figures. Sources: runs/lp3/policy-comparison.json and critics. "
      "Historical training wall times: runs/local/rl-extended-01/integrity.json; runs/lp2/ddpgbc-t2-01/integrity.json; "
      "runs/lp5/phase1-training.json. Isaac LP6 batch timing and memory: runs/lp6/resource-summary.json.\n",encoding="utf-8")

if __name__=="__main__":main()
