from audit import D,read
import numpy as np,csv
stage=D.parent/'毕业设计'/'3B-RandomLayout-DDPGBC'
ds=set(read(stage/'demonstrations/manifest.json')['qualified_seeds'])
print('demos',len(ds))
byphase={t:set() for t in ('train','test','val')}
byid={}
for s in [73501,73502,73503]:
 f=D/'pick_runs'/str(s)
 for r in csv.DictReader((f/'verified.csv').open()):
  if r['engine']!='B':continue
  k=int(r['layout']);phase=r['phase']
  if k in byid:assert byid[k][0]==phase
  assert k not in ds
  with np.load(f/('B_%s_%04d_%d.npz'%(phase,int(r['step'])//50,k))) as z:
   state=tuple(np.r_[z['ag'][0],z['goal']].round(5))
  if k in byid:assert state==byid[k][1]
  byid[k]=(phase,state)
  byphase[phase].add(state)
print({k:len(v) for k,v in byphase.items()})
assert len(set.union(*byphase.values()))==len(byid)==1330
