import sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
H=D.parent/'毕业设计'
sys.path[:0]=[str(H/p) for p in ('1A/.deps','1A','2-NeedlePick','3B-RandomLayout-DDPGBC')]
from common import gym,reset,forbid_oracle
import instrument
class Bullet:
 def __init__(self,task):
  self.task=task
  if task=='random':import org_adapter
  self.manager=instrument.Episodes() if task!='reach' else None
  if not self.manager:self.env=gym.make('NeedleReachRL-v0')
 def start(self,s,demo=False):
  if self.manager:self.env,o=self.manager.start(s)
  else:o=reset(self.env,s)
  if not demo:forbid_oracle(self.env)
  self.t=0
  return o
 def step(self,a):
  self.t+=1
  o,r,end,info=self.env.step(a.copy());c=[]
  if self.manager:
   q=instrument.sample(self.env,o,a,self.t,float(r),info['is_success'],None)
   c=[*map(bool,q['finger_counts']),q['grasped'],q['lift_mm'],q['stable_step']]
  assert bool(end)==bool(info.get('TimeLimit.truncated',False))==(self.t==50)
  return o,float(r),end,c
 def close(self):
  (self.manager or self.env).close()
if __name__=='__main__':
 task=sys.argv[1];env=Bullet(task)
 f=D/'demo'/'B'/task;f.mkdir(parents=True,exist_ok=True)
 ok=[]
 try:
  first=710001 if task=='random' else 621001
  for s in range(first,first+100):
   o=env.start(s,True);x=[o['observation']];ag=[o['achieved_goal']];aa=[];cc=[];rr=[]
   for t in range(50):
    a=env.env.unwrapped.get_oracle_action(o)
    o,r,end,c=env.step(a)
    x.append(o['observation']);ag.append(o['achieved_goal']);aa.append(a);cc.append(c);rr.append(r)
   c=np.asarray(cc)
   full=bool(c[-5:,4].all() and c[:,3].max()>5)
   np.savez_compressed(f/('%d.npz'%s),x=x,ag=ag,goal=o['desired_goal'],a=aa,r=rr,contact=c,full=full)
   if full:ok.append(s)
   print('demo',task,s,full,len(ok),flush=True)
   if len(ok)==30:break
  assert len(ok)==30
  (f/'accepted.json').write_text(json.dumps(ok))
 finally:env.close()
