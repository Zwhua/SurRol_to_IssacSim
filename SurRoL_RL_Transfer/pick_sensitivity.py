"""First action sensitivity on recorded validation states. No fitting or environment intervention."""
from audit import D,save
import sys,numpy as np,csv
sys.path.insert(0,str(D.parent/'毕业设计/1A/.deps'))
import torch
torch.set_num_threads(1)
rows=[]
for s in [72411,72412,72413,73501,73502,73503]:
 f=D/'pick_runs'/str(s)
 if not (f/'verified.csv').exists():continue
 valid=[r for r in csv.DictReader((f/'verified.csv').open()) if r['phase']=='val' and r['engine']=='I']
 for step in sorted(set(int(r['step']) for r in valid)):
  for k in 'BI':
   ck=torch.load(str(f/('%s_%06d.pt'%(k,step))),map_location='cpu',weights_only=True)
   norm=ck['normalizers'];model=ck['model']
   def pred(x,g):
    vals=[]
    for key,v in [('observation',x),('goal',g)]:
     vals.append((v-norm[key]['mean'].numpy())/norm[key]['std'].numpy())
    u=np.clip(np.concatenate(vals,axis=-1),-5,5).reshape(1,-1).astype('float32')
    for name,w in model.items():
     if name.startswith('actor.') and name.endswith('weight'):
      u=u@w.numpy().T+model[name[:-6]+'bias'].numpy()
      u=np.tanh(u) if u.shape[-1]==5 else np.maximum(u,0)
    return u.ravel()
   for r in valid:
    if int(r['step'])!=step:continue
    data={}
    for arm in 'BI':
     with np.load(f/('%s_val_%04d_%s.npz'%(arm,step//50,r['layout']))) as z:
      data[arm]=(z['x'][0].copy(),z['goal'].copy(),z['a'][0].copy())
    x,g,a=data[k];other=data['I' if k=='B' else 'B'][0]
    base=pred(x,g)
    assert np.allclose(base,a,atol=5e-5,rtol=0)
    for name,indices in [('vertical',[9,12,15]),('jaw',[6]),('angles',[16,17,18]),('all',list(range(19)))]:
     alt=x.copy();alt[indices]=other[indices]
     b=pred(alt,g)
     rows.append(dict(seed=s,step=step,model=k,layout=r['layout'],swap=name,base_dz_mm=10*base[2],swap_dz_mm=10*b[2],delta_xyz_mm=10*np.linalg.norm(b[:3]-base[:3]),jaw_sign_change=int((base[4]<0)!=(b[4]<0))))
save(D/'reports/pick_sensitivity.csv',rows)
