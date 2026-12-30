"""Shared SurRoL trainer. Run under the original WSL environment."""
import json,sys,time,hashlib,inspect,os,random
from pathlib import Path
from types import SimpleNamespace
D=Path(__file__).resolve().parent
H=D.parent/'毕业设计'
sys.path[:0]=[str(H/p) for p in ['1A/.deps','1A','1B','1B-HER']]
from common import gym,DDPG,initialize,reset,forbid_oracle,np,torch,save_checkpoint,dimensions,bullet
from her_replay import AuditedSampler,repository_buffer,weights_digest
from utils.general_utils import AttrDict
cfg=json.loads((H/'1B-Final/configs/protocol.json').read_text())
assert (D/'protocol.json').read_bytes()==(H/'1B-Final/configs/protocol.json').read_bytes()
seed=int(sys.argv[1]);smoke=seed==88000
assert smoke or seed in cfg['train_seeds']
out=D/'runs'/str(seed);out.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,data):
 tmp=p.with_suffix('.pending')
 tmp.write_text(json.dumps(data,allow_nan=False,indent=1))
 tmp.replace(p)
def rpc(op,data):
 print('@@'+json.dumps([op,data],allow_nan=False),flush=True)
 s=sys.stdin.readline()
 if not s:raise RuntimeError('server disconnected')
 return json.loads(s)
def rew(a,g,info):return (np.linalg.norm(a-g,axis=-1)<.025).astype(np.float32)-1.
initialize(seed,2)
env=gym.make(cfg['env']);forbid_oracle(env)
probe=reset(env,seed);dims=dimensions(env,probe)
assert dims==dict(obs=7,goal=3,act=5,max_action=1.) and env.spec.max_episode_steps==50
assert env.unwrapped.SCALING==5 and abs(env.unwrapped.distance_threshold-.025)<1e-8
class Train:
 def __init__(self,key):
  self.key=key
  self.sampler=AuditedSampler(SimpleNamespace(compute_reward=rew),cfg['experiment_her'],seed+2)
  self.buf=repository_buffer(dims,cfg,self.sampler)
  torch.manual_seed(seed)
  self.agent=DDPG(dict(dims,act_rand_sampler=env.action_space.sample),self.sampler,SimpleNamespace(**cfg['agent']))
  self.n=0
 def update(self,z,ep):
  batch=AttrDict(obs=z['x'][None],ag=z['ag'][None],g=np.tile(z['goal'],(1,50,1)),actions=z['a'][None],dones=np.eye(1,50,49).reshape(1,50,1))
  self.buf.store_episode(batch)
  assert self.buf.n_transitions_stored==ep*50
  self.agent.update_normalizer(batch)
  metrics=[]
  if ep>cfg['warmup_steps']//50 or smoke:
   for _ in range(cfg['updates_per_episode']):
    q=self.agent.update(self.buf,None)
    assert all(np.isfinite(v) for v in q.values())
    metrics.append(dict(self.sampler.last,**{k:float(v) for k,v in q.items()}));self.n+=1
  assert all(torch.isfinite(p).all().item() for p in self.agent.parameters())
  return metrics
 def digest(self):
  h=hashlib.sha256(weights_digest(self.agent.state_dict()).encode())
  for norm in [self.agent.o_norm,self.agent.g_norm]:
   for v in [norm.mean,norm.std]:h.update(v.tobytes())
  return h.hexdigest()
A={k:Train(k) for k in 'BI'}
assert A['B'].digest()==A['I'].digest()
files=[Path(__file__),D/'protocol.json',D/'server.py',D/'run.ps1',D/'PLAN.md']
for obj in [DDPG,AuditedSampler,reset,type(A['I'].buf),type(A['I'].agent.actor),type(A['I'].agent.critic),type(A['I'].agent.o_norm),type(env.unwrapped)]:
 files.append(Path(inspect.getfile(obj)))
files+=list((D/'environments/scripts/local').glob('*.py'))+[D/'psm.usdc',D/'environments/configs/local/physics_only.kit']+list((D/'assets').rglob('*.urdf'))
lock=dict(seed=seed,init=A['B'].digest(),versions=[torch.__version__,np.__version__,gym.__version__],files={str(p.resolve().relative_to(D.parent)):sha(p) for p in files})
if (out/'freeze.json').exists():assert json.loads((out/'freeze.json').read_text())==lock
else:write(out/'freeze.json',lock)
def run(k,layout,tag,ep,bulletgoal=None):
 obj=A[k];agent=obj.agent
 train=tag=='train'
 stem=out/('%s_%s_%04d_%d'%(k,tag,ep,layout))
 p=stem.with_suffix('.npz');meta=stem.with_suffix('.json')
 prior=p.exists() and meta.exists()
 start=time.monotonic()
 if prior:
  record=json.loads(meta.read_text());assert record['hash']==sha(p)
  with np.load(p) as f:z=dict(f)
 else:
  if k=='B':
   o=reset(env,layout)
  else:
   o={n:np.array(v) for n,v in rpc('reset',[layout,(bulletgoal/5).tolist()]).items()}
   np.testing.assert_allclose(o['desired_goal'],bulletgoal,rtol=0,atol=1e-12)
  goal=o['desired_goal'].copy()
  xs=[o['observation']];ags=[o['achieved_goal']];acts=[];rs=[]
  rng=np.random.RandomState(seed*10000+ep-1)
  for t in range(50):
   if train and ep<=cfg['warmup_steps']//50:
    a=rng.uniform(-1,1,5).astype(np.float32)
   else:
    if train:np.random.set_state(rng.get_state())
    a=agent.get_action(o,noise=train)
    if train:rng.set_state(np.random.get_state())
   if k=='B':
    o,r,done,info=env.step(a.copy())
    assert bool(done)==bool(info.get('TimeLimit.truncated',False))==(t==49)
   else:
    d,r,term,trunc=rpc('step',a.tolist())
    o={n:np.array(v) for n,v in d.items()}
    assert not term and trunc==(t==49)
   assert np.array_equal(o['desired_goal'],goal) and r==rew(o['achieved_goal'],goal,None)
   xs.append(o['observation']);ags.append(o['achieved_goal']);acts.append(a);rs.append(float(r))
  z=dict(x=np.array(xs),ag=np.array(ags),goal=goal,a=np.array(acts),r=np.array(rs))
  assert all(np.isfinite(a).all() for a in z.values())
 rollout=time.monotonic()-start
 metrics=obj.update(z,ep) if train else []
 elapsed=time.monotonic()-start
 if prior:
  if train:assert obj.digest()==record['after'],('replay divergence',ep,k)
 else:
  tmp=stem.with_suffix('.tmp.npz');np.savez_compressed(tmp,**z);tmp.replace(p)
  record=dict(engine=k,layout=layout,phase=tag,step=ep*50,updates=obj.n,ret=float(z['r'].sum()),final=int(z['r'][-1]==0),ever=int(z['r'].max()==0),hold5=int(z['r'][-5:].min()==0),mm=float(np.linalg.norm(z['ag'][-1]-z['goal'])*200),rollout_s=rollout,total_s=elapsed,metrics=metrics,after=obj.digest(),hash=sha(p))
  write(meta,record)
 return z
def pair(layout,tag,ep):
 b=run('B',layout,tag,ep)
 i=run('I',layout,tag,ep,b['goal'])
 assert np.allclose(i['goal'],b['goal'],rtol=0,atol=1e-12)
 if tag=='train' and ep<=20:assert np.array_equal(b['a'],i['a'])
 return b,i
def snapshot(ep):
 for k,obj in A.items():
  path=out/('%s_%06d.pt'%(k,ep*50))
  if path.exists():continue
  tmp=path.with_suffix('.pending')
  save_checkpoint(tmp,obj.agent,cfg,dims,probe,obj.n,ep*50);tmp.replace(path)
try:
 snapshot(0)
 budget=2 if smoke else cfg['train_budget']//50
 for ep in range(1,budget+1):
  b,i=pair(seed*10000+ep-1,'train',ep)
  print('paired',ep,b['r'].sum(),i['r'].sum(),A['B'].n,flush=True)
  if ep in [20,40,60,80,100,150,200,300,400] or ep==budget:
   snapshot(ep)
   before=[q.digest() for q in A.values()]
   for layout in ([890001] if smoke else cfg['validation_seeds']):pair(layout,'val',ep)
   assert before==[q.digest() for q in A.values()]
 if not smoke:
  for layout in cfg['test_seeds']:pair(layout,'test',budget)
 for k,obj in A.items():
  assert obj.n==(80 if smoke else 15200)
  assert obj.digest()!=lock['init']
  np.savez_compressed(out/(k+'_her.npz'),draws=np.stack([r for r in obj.sampler.records if len(r)==128]))
 assert all(np.array_equal(x[:,:3],y[:,:3]) for x,y in zip(A['B'].sampler.records,A['I'].sampler.records))
 write(out/'done.json',dict(steps=budget*50,updates=A['I'].n,digests=[q.digest() for q in A.values()]))
 rpc('done',None)
finally:env.close()

