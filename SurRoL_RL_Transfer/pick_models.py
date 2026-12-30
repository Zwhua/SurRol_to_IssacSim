"""Independently replay actor forward passes and verify initializations."""
from pathlib import Path
import json,sys,hashlib,numpy as np
D=Path(__file__).resolve().parent
H=D.parent/'毕业设计'
sys.path[:0]=[str(H/'1A/.deps')]
import torch
torch.set_num_threads(1)
def digest(model):
 h=hashlib.sha256()
 for key,t in sorted(model.items()):h.update(key.encode());h.update(t.numpy().tobytes())
 return h.hexdigest()
def run(seed):
 f=D/'pick_runs'/str(seed)
 if not (f/'I_000000.pt').exists():return
 complete=(f/'done.json').exists()
 results=[]
 for p in sorted(f.glob('?_*.pt')):
  k=p.name[0];step=int(p.stem[2:])
  data=torch.load(str(p),map_location='cpu',weights_only=True)
  z=data['model'];norm=data['normalizers']
  assert step==data['environment_steps']
  assert data['optimizer_updates']==(80 if seed in (88001,88002) and step else max(0,step-1000)*40//50)
  assert all(torch.isfinite(t).all() for t in z.values())
  if step==0:
   h=hashlib.sha256(digest(z).encode())
   for key in ['observation','goal']:
    for item in ['mean','std']:h.update(norm[key][item].numpy().tobytes())
   assert h.hexdigest()==json.loads((f/'freeze.json').read_text())['init']
  weights=[(v.numpy(),z[n[:-6]+'bias'].numpy()) for n,v in z.items() if n.startswith('actor.') and n.endswith('weight')]
  assert len(weights)==4,list(z)
  def actor(x,g):
   u=[]
   for v,n in [(x,'observation'),(g,'goal')]:
    w=norm[n];u.append((v-w['mean'].numpy())/w['std'].numpy())
   y=np.clip(np.concatenate(u,axis=-1),-5,5).astype(np.float32)
   for j,(w,b) in enumerate(weights):
    y=y@w.T+b
    y=np.maximum(0,y) if j<3 else np.tanh(y)
   return y
  pr=data['probe']
  pred=actor(pr['observation'].numpy(),pr['desired_goal'].numpy())
  assert np.max(abs(pred-data['probe_action'].numpy()))<5e-5
  err=[];hold=set()
  if step:
   for phase in ['val','test']:
    for meta in f.glob('%s_%s_%04d_*.json'%(k,phase,step//50)):
     with np.load(meta.with_suffix('.npz')) as ar:
      a=actor(ar['x'][:-1],np.tile(ar['goal'],(50,1)))
      err.append(float(np.max(abs(a-ar['a']))))
      hold.add(meta.stem)
  assert not err or max(err)<5e-5,(p,max(err))
  if complete and step:assert len(hold)==(1 if seed in (88001,88002) else ((130 if step==20000 else 30) if seed in (73501,73502,73503) else (13 if step==20000 else 3)))
  results.append(dict(file=p.name,digest=digest(z),episodes=len(hold),max_error=max(err or [0.])))
 if complete:assert len(results)==(4 if seed in (88001,88002) else 10)
 init=[r['digest'] for r in results if r['file'].endswith('_000000.pt')]
 assert len(set(init))==1
 print(seed,'checkpoints',len(results),'episodes',sum(q['episodes'] for q in results),'max error',max(q['max_error'] for q in results))
 (f/'checkpoint_check.json').write_text(json.dumps(results,indent=2))
for s in [88001,88002,72411,72412,72413,73501,73502,73503]:run(s)
