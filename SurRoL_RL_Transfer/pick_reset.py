import numpy as np
from audit import D
for s in [88001,88002,72411,72412,72413,73501,73502,73503]:
 f=D/'pick_runs'/str(s)
 paths=sorted(f.glob("I_train_*.npz"))[:20]
 if not paths:continue
 delta=[]
 for p in paths:
  with np.load(p) as i,np.load(f/('B'+p.name[1:])) as b:
   assert np.allclose(i["goal"],b["goal"],atol=1e-12,rtol=0)
   delta.append(np.r_[i['ag'][0]-b['ag'][0],i['x'][0,:3]-b['x'][0,:3]]*200)
 print(s,len(paths),'marker then eef delta xyz mm',np.round(np.mean(delta,0),5),'sd',np.round(np.std(delta,0),5))
