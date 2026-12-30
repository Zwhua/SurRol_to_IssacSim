import numpy as np, json, logging, contextlib
from gymnasium.spaces import Box
logger=logging.getLogger('surrol-native')
def mpi_sum(n):return n
def update_mpi_config(cfg):
 assert cfg.mpi.num_workers==1 and not cfg.use_wb
 cfg.mpi.rank=0;cfg.mpi.is_chef=True
class Logger:
 def __init__(self,folder):self.path=folder/'metrics.jsonl'
 def log_metrics(self,metrics,step,ty):
  with self.path.open('a') as f:f.write(json.dumps(dict(step=step,phase=ty,metrics={k:float(v) for k,v in metrics.items()}),allow_nan=False)+'\n')
 @contextlib.contextmanager
 def log_and_dump_ctx(self,step,ty):
  row={}
  yield lambda key,v:row.update({key:v})
  self.log_metrics(row,step,ty)
class Adapter:
 def __init__(self,env,task,seeds,seed):
  self.env=env;self.task=task;self.seeds=iter(seeds);self._max_episode_steps=50
  self.action_space=Box(-1.,1.,shape=(5,),dtype=np.float32,seed=seed)
  self.compute_reward=env.compute_reward
 def reset(self):
  from native_env import reset
  self.seed=next(self.seeds)
  return reset(self.env,self.task,self.seed)
 def step(self,a):
  from extensions import transition as step
  o,r,end,c=step(self.env,a)
  return o,r,end,dict(is_success=float(r==0),contact=c)
class Registry:
 def make(self,task):
  assert task==self.task
  return Adapter(self.env,task,range(self.seed*10000-1,self.seed*10000+10000),self.seed)
 def evaluation(self,train):
  return Adapter(self.env,self.task,iter(self.validation*1000),self.seed+1)
environments=Registry()

