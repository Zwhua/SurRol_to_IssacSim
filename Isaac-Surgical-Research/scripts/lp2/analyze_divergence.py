"""Use saved states for synchronized, nearest-state, and shadow-Oracle comparison."""
import json
from collections import defaultdict
from audit_bc import root,out,demos,rows,np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def shadow_label(trace):
    x=trace[0]["observation"]["observation"]
    g=np.array(trace[0]["observation"]["desired_goal"])/5
    marker=np.asarray(x[13:16])/5
    wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
    yaw=min((x[18],wrap(x[18]+np.pi)),key=lambda a:abs(wrap(a-x[5])))
    route=[np.r_[marker+[0,0,.0145],yaw,.5],np.r_[marker+[0,0,.0095],yaw,.5],
           np.r_[marker+[0,0,.0095],yaw,-.5],np.r_[g+[0,0,.0102],yaw,-.5]]
    i=0
    result=[]
    for row in trace[:-1]:
        obs=row["observation"]["observation"]
        if i==4:
            result.append([0,0,0,0,-.5])
            continue
        wp=route[i]
        d=(wp[:3]-np.asarray(obs[:3])/5)/.01
        d/=max(1,np.abs(d).max())
        dy=np.clip(wp[3]-obs[5],-.4,.4)
        result.append(np.r_[.4*d,dy,wp[4]].tolist())
        if np.linalg.norm(d)*.01<.0001 and abs(dy)<.01:
            i+=1
    return np.asarray(result),i


def run():
    groups,_=demos()
    tracks=defaultdict(list)
    for r in rows(root/"runs/lp1/pick-bc-eval-01/steps.jsonl"):
        tracks[r["seed"]].append(r)
    reference=next(iter(groups.values()))
    truth=np.array([r["action"] for r in reference[1:]])
    x=np.array([r["observation"]["observation"] for r in reference[:-1]])
    analysis=[]
    with (out/"shadow_oracle.jsonl").open("w") as stream:
        for seed,track in tracks.items():
            state=np.array([r["observation"]["observation"] for r in track[:-1]])
            actions=np.array([r["action"] for r in track[1:]])
            y,phase=shadow_label(track)
            err=np.linalg.norm(state[:,:3]-x[:,:3],axis=1)*200
            act=np.max(np.abs(actions-truth),axis=1)
            ref_close=np.flatnonzero(truth[:,4]<0)[0]
            fit=np.linalg.norm((state[:,:3]-state[:,13:16])-(x[ref_close,:3]-x[ref_close,13:16]),axis=1)*200
            k=int(fit.argmin())
            analysis.append(dict(seed=seed,first_eef_diverge_gt1mm=next((i+1 for i,d in enumerate(err) if d>1),None),
                        first_action_diverge_gt_point1=next((i+1 for i,d in enumerate(act) if d>.1),None),
                        oracle_first_close=int(ref_close+1),phase_reached=phase,
                        shadow_close_count=int((y[:,4]<0).sum()),closest_relative_eef_mm=float(fit[k]),
                        closest_step=k+1,actual_jaw_at_closest=float(actions[k,4])))
            for i,(a,b) in enumerate(zip(actions,y),1):
                stream.write(json.dumps(dict(seed=seed,step=i,bc=a.tolist(),shadow_oracle=b.tolist()))+"\n")
    (out/"divergence.json").write_text(json.dumps(analysis,indent=2))
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True)
    teacher=np.load(out/"teacher_forced.npz")["prediction"].reshape(30,50,5)[0,:,4]
    bc=np.array([r["action"][4] for r in next(iter(tracks.values()))[1:]])
    steps=np.arange(1,51)
    axes[0].step(steps,truth[:,4],where="mid",label="Oracle")
    axes[0].plot(steps,teacher,label="BC on Oracle observations")
    axes[0].plot(steps,bc,label="BC closed loop")
    axes[0].axhline(0,color="grey",lw=.75)
    axes[0].set_ylabel("Jaw command")
    axes[0].legend()
    for label,track in (("Oracle",reference),("BC closed loop",next(iter(tracks.values())))):
        axes[1].plot(steps,[r["grasp_error_m"]*1000 for r in track[1:]],label=label)
    axes[1].set(yscale="log",xlabel="Control step",ylabel="EEF to grasp pose (mm)")
    axes[1].legend()
    for ax in axes:
        ax.axvline(33,color="grey",linestyle=":")
    fig.tight_layout()
    fig.savefig(root/"figures/lp2/bc_switch.png",dpi=150)


if __name__=="__main__":
    run()


