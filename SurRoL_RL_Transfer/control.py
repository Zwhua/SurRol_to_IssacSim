from pathlib import Path
import json,sys,numpy as np
D=Path(__file__).resolve().parent
out=D/'control'
sys.path.insert(0,str(D/'environments/scripts/local'))
from physics_only import open_app
def run(env,s,mode):
 o,_=env.reset(seed=620001)
 if s:
  with np.load(out/('policy_%d.npz'%s)) as z:p=dict(z)
 events=[]
 for t in range(50):
  x=o['observation'].copy()
  if not s:a=env.oracle(o)
  else:
   if mode=='all' or (mode=='first' and t==0):x[[9,12,15]]+=p['delta']
   a=np.clip((np.r_[x,o['desired_goal']]-p['mean'])/p['std'],-5,5).astype('float32')
   for j in range(4):
    a=a@p['w%d'%j].T+p['b%d'%j]
    a=np.maximum(a,0) if j<3 else np.tanh(a)
  assert np.isfinite(a).all() and np.abs(a).max()<=1
  before=o['observation'].tolist()
  o,r,term,trunc,q=env.step(a)
  assert not term and trunc==(t==49)
  mm=float(np.linalg.norm(o['achieved_goal']-o['desired_goal'])*200)
  assert r==int(mm<5)-1
  joint=bool(q['grasp_constraint_exists']);touch=any(q['contacts'])
  events.append(dict(before=before,action=a.tolist(),distance=mm,reward=r,joint=joint,touch=touch,lift=float(q['lift_m']*1000),stable=bool(joint and touch and a[4]<0 and mm<5)))
 report=dict(seed=s,mode=mode,ret=sum(e['reward'] for e in events),mm=mm,touches=sum(e['touch'] for e in events),full=int(all(e['stable'] for e in events[-5:]) and max(e['lift'] for e in events)>5))
 (out/('%s_%s.json'%(s,mode))).write_text(json.dumps(dict(report=report,events=events),allow_nan=False))
 print(report,flush=True)
 return report
app=open_app()
try:
 sys.path.insert(0,str(D/'environments/scripts/lp1'))
 from needle_pick import NeedlePick
 env=NeedlePick(lambda x:None)
 try:
  rows=[run(env,0,'oracle')]
  for s in (72411,72412,72413):
   for mode in ('raw','first','all'):rows.append(run(env,s,mode))
  (out/'summary.json').write_text(json.dumps(rows,indent=2))
 finally:env.close()
finally:app.close()
