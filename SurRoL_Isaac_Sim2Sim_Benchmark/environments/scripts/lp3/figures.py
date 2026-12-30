"""Render LP3 plots from completed numerical and native-run artifacts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit import OUT, ROOT, jsonl, read

DEST=ROOT/"figures/lp3"


def draw(name, fn):
    fig,ax=plt.subplots(figsize=(8,4.4),layout="constrained")
    ax.grid(alpha=.20)
    fn(ax)
    fig.savefig(DEST/(name+".png"),dpi=160)
    plt.close(fig)


def run():
    if (OUT/"critics/metrics.json").exists():
        report=read(OUT/"critics/metrics.json")
        metrics=report["results"]
        gate=read(ROOT/"reports/lp3/LP3_CRITIC_GATE.json")
        choice={r["group"]:r["updates"] for r in gate["scores"]}
        choice["V0"]=0
        picks={name:next(r for r in points if r["updates"]==choice[name])
                 for name,points in metrics.items()}
        def values(ax):
            for name,rows in metrics.items():
                ax.plot([r["updates"] for r in rows],[r["mc"]["mae"] for r in rows],marker="o",label=name)
            ax.set(xlabel="Critic Adam steps",ylabel="Held-out finite MC MAE")
            ax.legend()
        draw("01_critic_mae",values)
        def td_mc(ax):
            for name,r in picks.items():
                ax.scatter(r["mc"]["mae"],r["td"]["mae"],label=name,s=55)
            ax.set(xlabel="Finite MC MAE",ylabel="Own bootstrapped TD residual MAE")
            ax.legend()
        draw("02_td_mc",td_mc)
        def scatter(ax):
            for name,r in picks.items():
                ax.scatter(report["labels"],r["prediction"],label=name,s=12,alpha=.5)
            ax.plot([-40,0],[-40,0],color="0.3",linewidth=1)
            ax.set(xlabel="Observed discounted return",ylabel="Critic Q")
            ax.legend()
        draw("03_return_vs_q",scatter)
        def rank(ax):
            groups=("all","approach","close","transport","hold")
            plotted=False
            for model_index, (name, r) in enumerate(picks.items()):
                data=r["ranking"]["sections"]
                if data["all"]["n"]:
                    plotted=True
                    pairs=[(index,data[key]["accuracy"]) for index,key in enumerate(groups) if data[key]["n"]]
                    ax.scatter([i+(model_index-1.5)*.10 for i,_ in pairs],[p for _,p in pairs],label=name)
            ax.axhline(.8,color="0.4",linestyle="--",label="Gate")
            if not plotted:
                ax.text(.5,.5,"No reliable non-tie pairs",ha="center",transform=ax.transAxes)
            counts=picks["V0"]["ranking"]["sections"]
            ax.set(ylabel="Reliable non-tie accuracy",ylim=(0,1.08),xticks=range(len(groups)),
                   xticklabels=[f"{key}\n(n={counts[key]['n']})" for key in groups],xlim=(-.4,len(groups)-.6))
            ax.legend()
        draw("04_paired_ranking",rank)
        def filter_ax(ax):
            groups=("approach","align","close","grasp","transport","hold")
            for name,r in picks.items():
                ax.plot(groups,[r["oracle"].get(k,{}).get("active") for k in groups],
                        marker="o",label=name+" demo active")
                paired=r["ranking"]["sections"]
                if paired["Oracle"]["n"]:
                    ax.plot(groups,[paired[k]["accuracy"] if k in paired else None for k in groups],
                            marker="x",linestyle=":",label=name+" all paired correct")
            ax.set(ylabel="Fraction",ylim=(0,1.04))
            ax.legend(fontsize=8,ncol=2)
        draw("05_q_filter_by_phase",filter_ax)
    training=OUT/"t2-reproduction/actor_substeps.jsonl"
    if training.exists():
        logs=jsonl(training)
        def gradients(ax):
            ax.plot([r["actor_step"] for r in logs],[r["rl_norm"] for r in logs],label="RL gradient")
            demo=[r for r in logs if r["batch"]=="demo"]
            x=[r["actor_step"] for r in demo]
            ax.plot(x,[r["weighted_bc_norm"] for r in demo],label="Weighted BC")
            twin=ax.twinx()
            twin.plot(x,[r["cosine"] for r in demo],color="tab:green",alpha=.6,label="Cosine")
            twin.set(ylabel="Cosine",ylim=(-1,1))
            ax.set(xlabel="Actor Adam step",ylabel="L2 norm")
            ax.legend(loc="upper left")
        draw("06_gradients",gradients)
        def drift(ax):
            report=read(OUT/"t2-mechanism.json")
            for i,t in enumerate((0,4,12,30,46)):
                ax.plot([r["step"] for r in report["probes"]],[r["norm"][i] for r in report["probes"]],label=f"Probe t={t}")
            ax.set(xlabel="Actor Adam step",ylabel="Action drift L2")
            ax.legend()
        draw("07_t2_action_drift",drift)
    if (OUT/"policy-comparison.json").exists():
        rows=read(OUT/"policy-comparison.json")
        def success(ax):
            milestones=[(0,rows["fixed"]["T0"])]
            milestones.extend((i,rows["fixed"][f"T2 step {i}"]) for i in (2,10,20,50,100)
                              if f"T2 step {i}" in rows["fixed"])
            ax.plot([i for i,_ in milestones],[r["full"]/r["n"] for _,r in milestones],marker="o")
            for i,r in milestones:
                ax.annotate(f'{r["full"]}/{r["n"]}',(i,r["full"]/r["n"]),xytext=(4,5),textcoords="offset points")
            ax.set(xlabel="Actor Adam steps",ylabel="Native fixed-layout full success",ylim=(-.05,1.14))
        draw("08_updates_success",success)
        def compare(ax):
            fixed=rows["fixed"]
            perturb=rows["perturbed"]
            names=[k for k in ("Oracle","T0","T1","LP2 T2","C4-hold","scratch") if k in fixed]
            for i,k in enumerate(names):
                f=fixed[k]
                ax.bar(i-.17,f["full"]/f["n"],.32,color="tab:blue",label="Fixed" if not i else None)
                other=perturb.get("T2" if k=="LP2 T2" else k)
                if other:
                    ax.bar(i+.17,other["full"]/other["n"],.32,color="tab:orange",
                        label="Archived perturbation" if k=="T0" else None)
            ax.set(xticks=range(len(names)),xticklabels=names,ylabel="Full success fraction",ylim=(0,1.06))
            ax.legend()
        draw("09_fixed_perturbed",compare)
    def resources(ax):
        for name in ("t0-repeat-r2","t2-reproduction","paired","paired-clean","paired-fresh","t0-development"):
            path=OUT/name/("memory.jsonl" if name=="t2-reproduction" else "resources.jsonl")
            if not path.exists():
                continue
            rows=jsonl(path)
            ax.plot([r.get("elapsed_s",r.get("wall_s")) for r in rows],[r.get("free_mib",r.get("windows_available_mib")) for r in rows],label=name)
        ax.axhline(1536,color="tab:orange",linestyle="--",label="Warning")
        ax.axhline(1024,color="tab:red",linestyle="--",label="Two boundaries stop")
        ax.set(xlabel="Elapsed time in run (s)",ylabel="Windows available RAM (MiB)")
        ax.legend(fontsize=8)
    draw("10_resources",resources)


if __name__=="__main__":
    run()
