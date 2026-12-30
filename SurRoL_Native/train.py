from pathlib import Path
from types import SimpleNamespace
import sys,json,hashlib,time,random,os
D=Path(__file__).resolve().parent
arm,task,seed=sys.argv[1:4];seed=int(seed)
assert arm in ('B','I') and task in ('fixed','random','reach')
smoke='--smoke' in sys.argv
if arm=='I':
 class Block:
  def find_spec(self,name,path=None,target=None):
   if name.split('.')[0].startswith(('pybullet','surrol')):raise RuntimeError('forbidden '+name)
 sys.meta_path.insert(0,Block())
sys.path[:0]=[str(D/'rl'),str(D.parent/'毕业设计/1A/.deps')]
import numpy as np,torch
from agents.ddpg import DDPG
from audited import InspectedDDPGBC
from her import AuditedSampler,repository_buffer,weights_digest,AttrDict
if arm=='B':
 from bullet_env import Bullet
 env=Bullet(task)
def rpc(op,arg):
 print('@@'+json.dumps([op,arg],allow_nan=False),flush=True)
 return json.loads(sys.stdin.readline())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
 tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,allow_nan=False));tmp.replace(p)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def reward(a,g,info=None):return (np.linalg.norm(a-g,axis=-1)<.025).astype(np.float32)-1.
def batch(z):
 return AttrDict(obs=z['x'][None],ag=z['ag'][None],g=np.tile(z['goal'],(1,50,1)),actions=z['a'][None],dones=np.eye(1,50,49).reshape(1,50,1))
def check(z):
 assert z['x'].shape==(51,dims['obs']) and z['a'].shape==(50,5) and z['ag'].shape==(51,3)
 assert all(np.isfinite(v).all() for v in z.values()) and abs(z['a']).max()<=1
 assert np.array_equal(reward(z['ag'][1:],z['goal']),z['r'])
 if not pick:return int(z['r'][-1]==0)
 c=z['contact']
 st=(z['r']==0)&(z['a'][:,4]<0)&c[:,:2].any(1)&(c[:,2]>0)
 assert np.array_equal(st,c[:,4]) and np.allclose(c[:,3],(z['ag'][1:,2]-z['ag'][0,2])*200,atol=.001)
 return int(st[-5:].all() and c[:,3].max()>5)
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
pick=task!='reach'
cfg=read(D/(task+'.json'))
out=D/('smoke' if smoke else 'runs')/arm/task/str(seed);out.mkdir(exist_ok=True,parents=True)
dims=dict(obs=19 if pick else 7,act=5,goal=3,max_action=1.,act_rand_sampler=lambda:np.random.uniform(-1,1,5).astype(np.float32))
sampler=AuditedSampler(SimpleNamespace(compute_reward=reward),cfg['experiment_her'],seed+2)
buf=repository_buffer(dims,cfg,sampler);buf.source='mixed'
expert=None
agent=InspectedDDPGBC(dims,sampler,cfg['agent']) if pick else DDPG(dims,sampler,SimpleNamespace(**cfg['agent']))
init=weights_digest(agent.state_dict())
files=[D/(task+'.json'),D/'train.py',D/'her.py',D/'audited.py']+list((D/'rl').rglob('*.py'))
if arm=='B':files.append(D/'bullet_env.py')
else:files.append(D/'kit_manifest.json')
if pick:
 expert=repository_buffer(dims,cfg,sampler);expert.source='demo'
 f=D/'demo'/arm/task
 demos=read(f/'accepted.json');assert len(set(demos))==len(demos)==30
 files.append(f/'accepted.json')
 for s in demos:
  p=f/('%d.npz'%s);files.append(p)
  with np.load(p) as data:
   assert check(data)==1
   b=batch(data)
   buf.store_episode(b);expert.store_episode(b);agent.update_normalizer(b)
 assert buf.current_size==expert.current_size==30
sampler.records.clear()
lock=dict(arm=arm,task=task,seed=seed,initial=init,files={str(p.relative_to(D)):sha(p) for p in files},torch=torch.__version__,numpy=np.__version__)
if (out/'freeze.json').exists():assert read(out/'freeze.json')==lock
else:write(out/'freeze.json',lock)
n=0
def digest():
 h=hashlib.sha256(weights_digest(agent.state_dict()).encode())
 for norm in (agent.o_norm,agent.g_norm):
  for v in (norm.mean,norm.std):h.update(v.tobytes())
 return h.hexdigest()
def snapshot(ep):
 p=out/('%06d.pt'%(50*ep))
 if p.exists():return
 tmp=p.with_suffix('.tmp')
 torch.save(dict(model=agent.state_dict(),updates=n,step=ep*50,normalizers={k:{'mean':torch.tensor(v.mean),'std':torch.tensor(v.std)} for k,v in [('observation',agent.o_norm),('goal',agent.g_norm)]}),tmp);tmp.replace(p)
def episode(tag,ep,s):
 global n
 start=time.monotonic()
 train=tag=='train'
 p=out/('%s_%04d_%d.npz'%(tag,ep,s));meta=p.with_suffix('.json')
 prior=meta.exists()
 if prior:
  old=read(meta);assert old['hash']==sha(p)
  with np.load(p) as data:z=dict(data)
 else:
  o=env.start(s) if arm=='B' else {k:np.array(v) for k,v in rpc('reset',s).items()}
  x=[o['observation']];ag=[o['achieved_goal']];aa=[];rr=[];cc=[];goal=o['desired_goal'].copy()
  rng=np.random.RandomState((s+1800000000)%2**32)
  for t in range(50):
   if train and ep<=20:a=rng.uniform(-1,1,5).astype(np.float32)
   else:
    np.random.set_state(rng.get_state());a=agent.get_action(o,noise=train);rng.set_state(np.random.get_state())
   if arm=='B':o,r,end,c=env.step(a)
   else:
    d,r,end,c=rpc('step',a.tolist());o={k:np.array(v) for k,v in d.items()}
   assert bool(end)==(t==49) and np.array_equal(o['desired_goal'],goal)
   x.append(o['observation']);ag.append(o['achieved_goal']);aa.append(a);rr.append(r);cc.append(c)
  z=dict(x=np.array(x),ag=np.array(ag),goal=goal,a=np.array(aa),r=np.array(rr),contact=np.array(cc))
 rollout=time.monotonic()-start
 full=check(z);metrics=[]
 if train:
  b=batch(z);buf.store_episode(b);agent.update_normalizer(b)
  assert buf.n_transitions_stored==50*(ep+30*pick)
  if ep>20 or smoke:
   for _ in range(40):
    agent.row={};q=agent.update(buf,expert);n+=1
    if pick:
     assert agent.audit['critic']==2*n and agent.audit['bc_actor']==n
     q=agent.row
    assert all(np.isfinite(v) for v in q.values())
    metrics.append({k:float(v) for k,v in q.items()})
 secs=time.monotonic()-start
 after=digest()
 if prior:assert old['after']==after and old['updates']==n
 else:
  tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**z);tmp.replace(p)
  write(meta,dict(layout=s,phase=tag,step=ep*50,updates=n,hash=sha(p),after=after,ret=float(z['r'].sum()),full=full,final=int(z['r'][-1]==0),seconds=secs,rollout=rollout,metrics=metrics))
 print(tag,ep,s,int(z['r'].sum()),full,n,flush=True)
try:
 snapshot(0)
 for ep in range(1,3 if smoke else 401):
  episode('train',ep,seed*10000+ep-1)
  if ep in ([2] if smoke else [100,200,300,400] if pick else [20,40,60,80,100,150,200,300,400]):
   snapshot(ep);before=digest()
   for s in ([890099] if smoke else cfg['validation_seeds'][:3 if task=='fixed' else 30]):episode('val',ep,s)
   assert digest()==before
 if not smoke:
  for s in (range(730001,730101) if task=='random' else cfg['test_seeds'][:10 if task=='fixed' else 100]):episode('test',400,s)
 assert n==(80 if smoke else 15200) and weights_digest(agent.state_dict())!=init
 tape=np.stack([x for x in sampler.records if len(x)==128])
 assert tape.shape==(n*(1+int(pick)),128,5)
 np.savez_compressed(out/'her.npz',draws=tape)
 pb=[m for m in sys.modules if m.startswith('pybullet')]
 assert bool(pb)==(arm=='B')
 write(out/'done.json',dict(updates=n,after=digest(),bullet=pb,bc=dict(agent.audit) if pick else {}))
 if arm=='I':rpc('done',None)
finally:
 if arm=='B':env.close()

