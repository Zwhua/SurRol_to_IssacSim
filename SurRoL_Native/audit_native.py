from pathlib import Path
import sys,csv,json,hashlib,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'毕业设计/1A/.deps'))
import torch
torch.set_num_threads(1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def verify(pick,z):
 x,ag,g,a,r,c=[z[k] for k in ('x','ag','goal','a','r','contact')]
 assert x.shape==(51,19 if pick else 7) and ag.shape==(51,3) and a.shape==(50,5)
 assert all(np.isfinite(v).all() for v in (x,ag,g,a,r,c)) and abs(a).max()<=1
 mm=np.linalg.norm(ag[1:]-g,axis=1)*200
 assert np.array_equal((mm<5).astype(int)-1,r)
 full=mm[-1]<5
 if pick:
  assert np.allclose(x[:,13:16],ag,rtol=0,atol=1e-6)
  up=(ag[1:,2]-ag[0,2])*200
  assert np.allclose(up,c[:,3],atol=.001)
  stable=(mm<5)&(a[:,4]<0)&(c[:,2]>0)&c[:,:2].any(1)
  assert np.array_equal(stable,c[:,4])
  full=stable[-5:].all() and up.max()>5
 return dict(full=int(full),final=int(mm[-1]<5),mm=float(mm[-1]),ret=float(r.sum()),touch=int(c[:,:2].any()) if pick else '',grasp=int(c[:,2].any()) if pick else '',lift=int(c[:,3].max()>5) if pick else '')
def actor(ck,z):
 n=ck['normalizers'];m=ck['model']
 y=np.clip(np.concatenate([(v-n[k]['mean'].numpy())/n[k]['std'].numpy() for k,v in [('observation',z['x'][:-1]),('goal',np.tile(z['goal'],(50,1)))]],1),-5,5).astype('float32')
 for key,w in m.items():
  if key.startswith('actor.') and key.endswith('weight'):
   y=y@w.numpy().T+m[key[:-6]+'bias'].numpy()
   y=np.tanh(y) if y.shape[1]==5 else np.maximum(y,0)
 return float(abs(y-z['a']).max())
def one(k,task,s,smoke):
 f=D/('smoke' if smoke else 'runs')/k/task/str(s)
 if not (f/'freeze.json').exists():return
 lock=read(f/'freeze.json')
 for name,h in lock['files'].items():assert sha(D/name)==h,name
 cfg=read(D/(task+'.json'));pick=task!='reach'
 complete=(f/'done.json').exists()
 ag=[];goals=[];rows=[];err=0
 if pick:
  d=D/'demo'/k/task
  for seed in read(d/'accepted.json'):
   with np.load(d/('%s.npz'%seed)) as z:
    assert verify(pick,z)['full']
    ag.append(z['ag']);goals.append(z['goal'])
  assert len(ag)==30
 plan=[];checks={0:0};n=0
 for ep in range(1,3 if smoke else 401):
  draw=40 if smoke or ep>20 else 0;n+=draw
  plan.append(('train',ep,s*10000+ep-1,n,draw))
  if ep in ([2] if smoke else [100,200,300,400] if pick else [20,40,60,80,100,150,200,300,400]):
   checks[ep]=n
   plan.extend(('val',ep,j,n,0) for j in ([890099] if smoke else cfg['validation_seeds'][:3 if task=='fixed' else 30]))
 if not smoke:plan.extend(('test',400,j,n,0) for j in (range(730001,730101) if task=='random' else cfg['test_seeds'][:10 if task=='fixed' else 100]))
 ck={}
 for ep,updates in checks.items():
  p=f/('%06d.pt'%(50*ep))
  if not p.exists():
   assert not complete;continue
  v=torch.load(str(p),map_location='cpu',weights_only=True)
  assert v['updates']==updates and v['step']==ep*50
  h=hashlib.sha256()
  for key,w in sorted(v['model'].items()):
   assert torch.isfinite(w).all();h.update(key.encode());h.update(w.numpy().tobytes())
  if not ep:assert h.hexdigest()==lock['initial']
  else:
   assert (h.hexdigest()!=lock['initial']) == (updates>0), (k,task,s,ep,updates)
   h=hashlib.sha256(h.hexdigest().encode())
   for key in ['observation','goal']:
    for part in ['mean','std']:h.update(v['normalizers'][key][part].numpy().tobytes())
   assert h.hexdigest()==read(f/('train_%04d_%d.json'%(ep,s*10000+ep-1)))['after']
  ck[ep]=v
 for tag,ep,j,updates,draw in plan:
  p=f/('%s_%04d_%d.json'%(tag,ep,j))
  if not p.exists() or (tag!='train' and ep not in ck):break
  r=read(p);path=p.with_suffix('.npz')
  assert (r['phase'],r['step'],r['layout'],r['updates'],len(r['metrics']),r['hash'])==(tag,ep*50,j,updates,draw,sha(path))
  assert all(np.isfinite(list(m.values())).all() for m in r['metrics'])
  with np.load(path) as z:
   score=verify(pick,z)
   for key in ('ret','full','final'):assert r[key]==score[key]
   if tag=='train':
    ag.append(z['ag']);goals.append(z['goal'])
    if ep<=20:assert np.array_equal(z['a'],np.random.RandomState((j+1800000000)%2**32).uniform(-1,1,(50,5)).astype('float32'))
   else:err=max(err,actor(ck[ep],z))
   rows.append(dict(engine=k,task=task,seed=s,phase=tag,step=ep*50,layout=j,updates=updates,seconds=r['seconds'],rollout=r['rollout'],goal=str(z['goal'].tolist()),**score))
 assert err<5e-5
 sig=''
 if complete:
  done=read(f/'done.json')
  assert bool(done['bullet'])==(k=='B') and done['updates']==n and len(rows)==len(plan)
  if pick:assert done['bc']['bc_actor']==n and done['bc']['critic']==2*n and done['bc']['bc_effective']>0
  ag=np.array(ag);goals=np.array(goals)
  with np.load(f/'her.npz') as z:tape=z['draws']
  assert tape.shape==(n*(1+pick),128,5)
  sig=hashlib.sha256(tape[:,:,:3].tobytes()).hexdigest()
  for a in range(0,len(tape),40*(1+pick)):
   for offset in range(1+pick):
    e,t,u,h,raw=tape[a+offset:a+40*(1+pick):1+pick].reshape(-1,5).T
    assert e.min()>=0 and e.max()<(30 if offset else 30*pick+(0 if smoke else 20)+1+a//(40*(1+pick)))
    assert t.min()>=0 and t.max()<50 and ((u==-1)|((u>t)&(u<=50))).all()
    for ref,label in [(goals[e],raw),(np.where((u==-1)[:,None],goals[e],ag[e,u]),h)]:
     assert np.array_equal((np.linalg.norm(ag[e,t+1]-ref,axis=1)<.025).astype(int)-1,label)
 print(k,task,s,len(rows),len(plan),len(ck),err,complete,flush=True)
 return rows,lock['initial'],sig
smoke='--smoke' in sys.argv
allrows=[];finished=0
for task,first,trial in [('random',73501,88002),('fixed',72411,88001),('reach',71254,88003)]:
 for s in ([trial] if smoke else range(first,first+3)):
  a,b=[one(k,task,s,smoke) for k in 'BI']
  for block in [a,b]:
   if block:allrows.extend(block[0])
  if a and b:
   assert a[1]==b[1]
   for u,v in zip(a[0],b[0]):
    assert u['layout']==v['layout']
    if task!='reach':assert np.allclose(json.loads(u['goal']),json.loads(v['goal']),atol=1e-10,rtol=0)
   if a[2] and b[2]:
    assert a[2]==b[2];finished+=1
if allrows:
 with (D/('smoke.csv' if smoke else 'verified.csv')).open('w',newline='') as stream:
  w=csv.DictWriter(stream,allrows[0].keys());w.writeheader();w.writerows(allrows)
print('complete pairs',finished)
if smoke or '--final' in sys.argv:assert finished==(3 if smoke else 9)

