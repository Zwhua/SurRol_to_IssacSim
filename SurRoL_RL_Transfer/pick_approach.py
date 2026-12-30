"""Measure physical approach and contact from paired saved trajectories, with no new rollouts."""
from audit import D,save
import csv,numpy as np
rows=[]
for seed in (72411,72412,72413,73501,73502,73503):
 f=D/'pick_runs'/str(seed)
 if not (f/'verified.csv').exists():continue
 for r in csv.DictReader((f/'verified.csv').open()):
  if r['phase']=='train':continue
  path=f/('%s_%s_%04d_%s.npz'%(r['engine'],r['phase'],int(r['step'])//50,r['layout']))
  with np.load(path) as z:
   p=z['x'][:,:3]*200;marker=z['ag'][0]*200
   c=z['contact'];a=z['a']
   goal=z['goal'];d=np.linalg.norm(z['ag'][1:]-goal,axis=1)*200
   xy=np.linalg.norm(p[1:,:2]-marker[:2],axis=1)
   dz=p[1:,2]-marker[2]
   close=np.where(a[:,4]<0)[0]
   first=close[0] if close.size else None
   rows.append(dict(seed=seed,engine=r['engine'],phase=r['phase'],step=r['step'],layout=r['layout'],
    xy_min_mm=xy.min(),z_min_mm=dz.min(),close_step=first+1 if first is not None else '',
    xy_close_mm=xy[first] if first is not None else '',z_close_mm=dz[first] if first is not None else '',
    contact_frames=c[:,:2].any(1).sum(),both_frames=c[:,:2].all(1).sum(),
    joint_frames=(c[:,2]>0).sum(),max_lift_mm=c[:,3].max(),goal_frames=(d<5).sum(),full=r['full']))
save(D/'reports/pick_approach.csv',rows)
for r in rows:
 if r['seed']==72411 and r['phase']=='val' and r['layout']==rows[0]['layout']:print(r)
