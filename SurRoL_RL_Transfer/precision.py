from audit import *
from collections import defaultdict
out=D/'reports'
details=[]; seen=defaultdict(set); coords={}
for seed in C['train_seeds']:
 folder=D/'runs'/str(seed)
 assert (folder/'done.json').exists()
 for e in 'BI':
  with (folder/'verified.csv').open() as stream:
   rows=[r for r in csv.DictReader(stream) if r['engine']==e]
  assert len(rows)==770
  for r in rows:
   phase,ep,s=r['phase'],int(r['step'])//50,int(r['layout'])
   fn=folder/('%s_%s_%04d_%d.npz'%(e,phase,ep,s))
   with np.load(fn) as ar:
    g=ar['goal']*200
    seen[phase].add(s)
    if s in coords:assert np.max(np.abs(coords[s]-g))<1e-6
    else:coords[s]=g
    if phase=='train' and ep<=20:
     assert np.array_equal(np.random.RandomState(s).uniform(-1,1,(50,5)).astype(np.float32),ar['a'])
    if phase!='test':continue
    ag,a=ar['ag']*200,ar['a']
    d=np.linalg.norm(ag[1:]-g,axis=1)
    travel=np.linalg.norm(np.diff(ag,axis=0),axis=1)
    details.append(dict(seed=seed,engine=e,layout=s,final_mm=d[-1],min_mm=d.min(),last10_tip_step_mm=travel[-10:].mean(),last10_request_mm=np.linalg.norm(a[-10:,:3]*10,axis=1).mean(),path_mm=travel.sum(),first_step=np.flatnonzero(d<5)[0]+1 if (d<5).any() else 51,**{'below_'+str(j):int(d[-1]<j) for j in [2,3,4,5]}))
assert [len(seen[k]) for k in ['train','val','test']]==[1200,30,100]
assert len(coords)==1330 and len(set(tuple(np.round(v,4)) for v in coords.values()))==1330
assert len(details)==600
save(out/'reach_precision.csv',details)
summary=[]
for s in C['train_seeds']:
 for e in 'BI':
  block=[r for r in details if r['engine']==e and r['seed']==s]
  assert len(block)==100
  summary.append(dict(seed=s,engine=e,**{k:np.mean([r[k] for r in block]) for k in list(details[0])[3:]}))
save(out/'reach_precision_summary.csv',summary)
print('1330 distinct matched goals, 600 test episodes')
for e in 'BI':
 print(e,{k:round(np.mean([r[k] for r in details if r['engine']==e]),5) for k in list(details[0])[3:]})
