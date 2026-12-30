from audit import D
import sys,numpy as np
sys.path.insert(0,str(D.parent/'毕业设计/1A/.deps'))
import torch
out=D/'control';out.mkdir(exist_ok=True)
for s in (72411,72412,72413):
 f=D/'pick_runs'/str(s)
 if not (f/'done.json').exists():continue
 data=torch.load(str(f/'I_020000.pt'),map_location='cpu',weights_only=True)
 z=data['model'];norm=data['normalizers']
 a={}
 for n in ('mean','std'):
  a[n]=np.concatenate([norm[k][n].numpy().flatten() for k in ('observation','goal')])
 for j,key in enumerate(k for k in z if k.startswith('actor.') and k.endswith('weight')):
  a['w%d'%j]=z[key].numpy();a['b%d'%j]=z[key[:-6]+'bias'].numpy()
 with np.load(f/('B_train_0001_%d.npz'%(s*10000))) as b,np.load(f/('I_train_0001_%d.npz'%(s*10000))) as i:
  a['delta']=b['ag'][0,2]-i['ag'][0,2]
 with np.load(next(f.glob('I_val_0400_*.npz'))) as v:
  y=np.clip((np.c_[v['x'][:-1],np.tile(v['goal'],(50,1))]-a['mean'])/a['std'],-5,5).astype('float32')
  for j in range(4):
   y=y@a['w%d'%j].T+a['b%d'%j]
   y=np.maximum(y,0) if j<3 else np.tanh(y)
  assert abs(y-v['a']).max()<5e-5
 np.savez(out/('policy_%d.npz'%s),**a)
 print('exported',s)
