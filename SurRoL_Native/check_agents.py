"""Exercise the original agent factory on native random-layout episodes, without a simulator."""
import json,sys,traceback,yaml,numpy as np,torch
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'framework'))
from agents.factory import AGENTS,make_agent
from agents.bc import BC
from utils.general_utils import AttrDict,set_seed_everywhere
from modules.replay_buffer import get_buffer_sampler,HerReplayBuffer
torch.set_num_threads(2)
AGENTS['BC']=BC
f=D/'demo/I/random'
rows={}
def reward(a,g,info=None):return -(np.linalg.norm(a-g,axis=-1)>=.025).astype(np.float32)
for p in sorted((D/'framework/configs/agent').glob('*.yaml')):
 try:
  set_seed_everywhere(811)
  cfg=AttrDict(yaml.safe_load(p.read_text()))
  for k,v in list(cfg.items()):
   if isinstance(v,str) and 'e-' in v:cfg[k]=float(v)
  cfg.device='cpu';cfg.sampler=AttrDict(cfg.sampler);cfg.update_epoch=1
  dims=AttrDict(obs=19,goal=3,achieved_goal=3,act=5,max_action=1.,max_timesteps=50,act_rand_sampler=lambda:np.random.uniform(-1,1,5))
  sampler=get_buffer_sampler(AttrDict(compute_reward=reward),cfg.sampler)
  agent=make_agent(dims,sampler,cfg)
  bufs=[HerReplayBuffer(dims,5000,128,sampler) for j in range(2)]
  for s in json.loads((f/'accepted.json').read_text()):
   with np.load(f/('%s.npz'%s)) as z:
    b=AttrDict(obs=z['x'][None],ag=z['ag'][None],g=np.tile(z['goal'],(1,50,1)),actions=z['a'][None],dones=np.eye(1,50,49).reshape(1,50,1))
    for buf in bufs:buf.store_episode(b)
    agent.update_normalizer(b)
    state=dict(observation=z['x'][0],achieved_goal=z['ag'][0],desired_goal=z['goal'])
  before=[q.detach().clone() for q in agent.actor.parameters()]
  scores=agent.update(*bufs)
  x=agent.get_action(state,noise=False)
  assert x.shape==(5,) and np.isfinite(x).all() and np.abs(x).max()<=1.000001
  assert any(not torch.equal(q,v) for q,v in zip(before,agent.actor.parameters()))
  assert all(torch.isfinite(q).all() for q in agent.parameters())
  rows[p.stem]='ok'
 except Exception:
  rows[p.stem]=traceback.format_exc()
 print(p.stem,rows[p.stem],flush=True)
(D/'agent_checks.json').write_text(json.dumps(rows,indent=1))
