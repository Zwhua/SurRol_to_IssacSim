"""Offline replay audit. Only matched pairs are reported while a run is live."""
import json,csv,hashlib,sys,math
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
C=json.loads((D/'protocol.json').read_text())
points=[20,40,60,80,100,150,200,300,400]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(path,rows):
 if not rows:return
 tmp=path.with_suffix('.pending')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.replace(path)
def load(p):
 d=read(p);f=p.with_suffix('.npz')
 assert sha(f)==d['hash']
 with np.load(f) as z:x,a,g,ag,r=[z[k] for k in ('x','a','goal','ag','r')]
 assert x.shape==(51,7) and a.shape==(50,5) and g.shape==(3,) and ag.shape==(51,3) and r.shape==(50,)
 assert all(np.isfinite(v).all() for v in [x,a,g,ag,r]) and abs(a).max()<=1
 err=np.linalg.norm(ag[1:]-g,axis=1)*200
 assert np.array_equal(r,(err<5).astype(int)-1)
 assert (d['ret'],d['final'],d['ever'],d['hold5'])==(sum(r),int(err[-1]<5),int(err.min()<5),int(max(err[-5:])<5))
 assert abs(d['mm']-err[-1])<1e-6
 d.update(min_mm=float(err.min()),update_s=d['total_s']-d['rollout_s'])
 m=d.pop('metrics')
 assert all(np.isfinite(v) for row in m for v in row.values())
 assert all(row['batch_size']==128 for row in m)
 d.update(n_updates=len(m),her_count=sum(row['relabeled'] for row in m))
 return d,a,g,ag,x
def audit(seed):
 folder=D/'runs'/str(seed)
 smoke=seed==88000;budget=2 if smoke else 400
 if not (folder/'freeze.json').exists():return []
 lock=read(folder/'freeze.json')
 for name,h in lock['files'].items():assert sha(D.parent/name)==h,name
 assert lock['seed']==seed
 complete=(folder/'done.json').exists()
 sets={k:{} for k in 'BI'}
 plan=[]
 for ep in range(1,budget+1):
  plan.append(('train',ep,seed*10000+ep-1))
  if ep in points or ep==budget:
   plan.extend(('val',ep,s) for s in ([890001] if smoke else C['validation_seeds']))
 if not smoke:plan.extend(('test',budget,s) for s in C['test_seeds'])
 rows=[];paired=[];updates=0
 for phase,ep,s in plan:
  files=[folder/('%s_%s_%04d_%d.json'%(k,phase,ep,s)) for k in 'BI']
  if not all(p.exists() for p in files):
   assert not complete
   break
  b,i=map(load,files)
  assert np.allclose(b[2],i[2],atol=1e-12,rtol=0)
  n=40 if phase=='train' and (smoke or ep>20) else 0
  updates+=n
  for k,z in zip('BI',[b,i]):
   d=z[0]
   assert (d['engine'],d['phase'],d['layout'],d['step'],d['updates'],d['n_updates'])==(k,phase,s,ep*50,updates,n)
   if phase=='train':sets[k][ep]=z
   rows.append(dict(seed=seed,**d))
  if phase=='train' and ep<=20:assert np.array_equal(b[1],i[1])
  paired.append(dict(seed=seed,phase=phase,ep=ep,layout=s,delta_return=i[0]['ret']-b[0]['ret'],delta_final=i[0]['final']-b[0]['final'],delta_mm=i[0]['mm']-b[0]['mm'],initial_tip_gap_mm=float(np.linalg.norm(b[3][0]-i[3][0])*200),action_gap=float(np.mean(np.abs(i[1]-b[1])))))
 if complete:
  assert len(rows)==2*len(plan) and read(folder/'done.json')['updates']==updates
  assert len(list(folder.glob('?_train_*.json')))==2*budget
  assert len(list(folder.glob('?_*.pt')))==2*(2 if smoke else 10)
  prior=None
  for k in 'BI':
   with np.load(folder/(k+'_her.npz')) as z:draws=z['draws']
   assert draws.shape==(updates,128,5)
   if prior is not None:assert np.array_equal(prior,draws[:,:,:3])
   prior=draws[:,:,:3]
   arr=np.stack([z[3] for z in sets[k].values()]);goals=np.stack([z[2] for z in sets[k].values()])
   for start in range(0,updates,40):
    ep,t,f,r,ro=draws[start:start+40].reshape(-1,5).astype(int).T
    assert ep.min()>=0 and ep.max()<=start//40+(0 if smoke else 20)
    assert t.min()>=0 and t.max()<50 and np.all((f==-1)|((f>t)&(f<=50)))
    def reward(g):return (np.linalg.norm(arr[ep,t+1]-g,axis=1)<.025).astype(int)-1
    assert np.array_equal(reward(goals[ep]),ro)
    assert np.array_equal(reward(np.where((f>=0)[:,None],arr[ep,f],goals[ep])),r)
    assert (f>=0).sum()==sets[k][start//40+(1 if smoke else 21)][0]['her_count']
  assert all(read(folder/'done.json')['digests'][j]!=lock['init'] for j in range(2))
 print(seed,'complete' if complete else 'partial',len(paired),'paired episodes,',updates,'updates per arm')
 save(folder/'paired.csv',paired);save(folder/'verified.csv',rows)
 return rows
if __name__=='__main__':
 for s in [88000]+C['train_seeds']:audit(s)
