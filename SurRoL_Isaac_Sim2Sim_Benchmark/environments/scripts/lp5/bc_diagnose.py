"""Teacher forcing, shadow labels, and exact shared trunk loss gradients."""
from collections import defaultdict
from scipy.spatial.transform import Rotation
from common5 import *
from audit import models,forward

def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi

def oracle_labels(episode):
    initial=episode[0]["observation"]
    marker=np.array(initial["achieved_goal"])/5
    goal=np.array(initial["desired_goal"])/5
    # LP4 obtains marker and yaw from the same measured body transform at reset.
    yaw=initial["observation"][18]
    yaw0=initial["observation"][5]
    opposite=wrap(yaw+np.pi)
    yaw=yaw if abs(wrap(yaw-yaw0))<abs(wrap(opposite-yaw0)) else opposite
    waypoints=[(marker+[0,0,z],jaw) for z,jaw in ((.0145,.5),(.0095,.5),(.0095,-.5))]+[(goal+[0,0,.0102],-.5)]
    index=0
    output=[]
    for r in episode[:-1]:
        if index==4:
            output.append([0,0,0,0,-.5])
            continue
        target,jaw=waypoints[index]
        obs=r["observation"]["observation"]
        delta=(target-np.array(obs[:3])/5)/.01
        delta/=max(1,np.abs(delta).max())
        dyaw=float(np.clip(yaw-obs[5],-.4,.4))
        if np.linalg.norm(delta)*.01<1e-4 and abs(dyaw)<.01:index+=1
        output.append([*(delta*.4),dyaw,jaw])
    return np.array(output,dtype=np.float32)

def grad(model,x,a):
    values=[np.clip((x-model["mean"])/model["std"],-model["limit"],model["limit"]).astype(np.float32)]
    for i in (0,2,4,6):
        y=values[-1]@model[f"weight{i}"].T+model[f"bias{i}"]
        values.append(np.maximum(y,0) if i<6 else y)
    z=values[-1]
    u=np.tanh(z)
    dm=np.zeros_like(z)
    dm[:,:4]=2*(u[:,:4]-a[:,:4])*(1-u[:,:4]**2)/(len(x)*4)
    dj=np.zeros_like(z)
    dj[:,4]=(1/(1+np.exp(-np.clip(z[:,4],-60,60)))-(a[:,4]>=0))/len(x)
    m,j=[],[]
    for layer in (3,2,1,0):
        if layer<3:
            m.extend([(dm.T@values[layer]).ravel(),dm.sum(0)])
            j.extend([(dj.T@values[layer]).ravel(),dj.sum(0)])
        if layer:
            dm=(dm@model[f"weight{2*layer}"])*(values[layer]>0)
            dj=(dj@model[f"weight{2*layer}"])*(values[layer]>0)
    u,v=np.concatenate(m),np.concatenate(j)
    u0,v0=float(np.linalg.norm(u)),float(np.linalg.norm(v))
    return dict(motion_norm=u0,jaw_norm=v0,cosine=float(u@v/(u0*v0)) if u0*v0 else None)

def main():
    split=read(ROOT/"reports/lp4/LP4_DATA_SPLIT.json")
    demo=traces(OLD/"demonstrations/steps.jsonl")
    native={}
    for row in rows(OLD/"bc-evaluation/steps.jsonl"):
        native.setdefault(row["key"],[]).append(row)
    results={}
    for name,policy in (("BC","bc_continuous"),("BC-classifier","bc_classifier")):
        with np.load(models[name]) as model:
            subsets={k:[(demo[l],np.asarray([r["action"] for r in demo[l][1:]],dtype=np.float32)) for l in split[k]] for k in ("train","validation")}
            subsets["closed_loop_shadow"]=[(rr,oracle_labels(rr)) for k,rr in native.items() if k.startswith(policy+":")]
            entries={}
            for tag,episodes in subsets.items():
                x=np.asarray([features(r["observation"]) for rr,a in episodes for r in rr[:-1]],dtype=np.float32)
                y=np.concatenate([a for rr,a in episodes])
                pred=forward(model,x)[1]
                truth=y[:,4]<0
                closed=pred[:,4]<0
                close_steps=[]
                ref_steps=[]
                windows=np.zeros(len(y),dtype=bool)
                for i in range(len(episodes)):
                    for target,seen in ((closed,close_steps),(truth,ref_steps)):
                        z=np.flatnonzero(target[i*50:(i+1)*50])
                        seen.append(int(z[0]+1) if len(z) else None)
                    k=ref_steps[-1]
                    if k is not None:windows[i*50+max(0,k-3):i*50+min(50,k+2)]=True
                mse=lambda mask: ((pred[mask]-y[mask])**2).mean(0).tolist() if np.any(mask) else None
                rng=np.random.RandomState(CFG["seed"])
                gradients=[]
                if name=="BC-classifier":
                    for i in range(8):
                        idx=rng.randint(len(x),size=128)
                        gradients.append(grad(model,x[idx],y[idx]))
                entries[tag]=dict(layouts=len(episodes),samples=len(y),mse=mse(slice(None)) if False else mse(np.ones(len(y),dtype=bool)),
                      jaw_accuracy=float(np.mean(closed==truth)),close_recall=float(np.mean(closed[truth])) if truth.any() else None,
                      first_predicted_close=close_steps,first_teacher_close=ref_steps,switch_mse=mse(windows),
                      yaw_bins={k:mse(m) for k,m in (("negative",x[:,18]<-np.pi/6),("middle",abs(x[:,18])<=np.pi/6),("positive",x[:,18]>np.pi/6))},
                      gradients=gradients)
            results[name]=entries
    save(OUT/"bc-diagnosis.json",results)

if __name__=="__main__":
    main()
