from pathlib import Path
import sys,json
D=Path(__file__).resolve().parent
class NoBullet:
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0].startswith('pybullet'):raise RuntimeError('Bullet import prohibited '+fullname)
sys.meta_path.insert(0,NoBullet())
sys.path[:0]=[str(D/'environments/scripts'/x) for x in ('local','lp1','lp4')]
from physics_only import open_app
import numpy as np
def reset(env,task,s):
 rng=np.random.RandomState(s)
 yaw=(rng.rand()-.5)*np.pi
 xy=[.55,0]+(rng.rand(2)-.5)*.02
 layout=dict(layout_id=str(s),source_pose_unsettled_m=[*xy,.6872,0,0,np.sin(yaw/2),np.cos(yaw/2)])
 if task=='random':layout['goal_m']=[.55+.01*rng.randn(),.01*rng.randn(),.7152]
 return env.reset(seed=s,options=dict(layout=layout))[0]
def step(env,a):
 o,r,term,trunc,q=env.step(a)
 c=[]
 if 'grasp_constraint_exists' in q:
  lr=q['contacts'] if 'contacts' in q else [q['left_contact'],q['right_contact']]
  c=[bool(lr[0]),bool(lr[1]),bool(q['grasp_constraint_exists']),float(q['lift_m']*1000),bool(q.get('stable',q.get('stable_step')))]
 assert not term and r==int(np.linalg.norm(o['achieved_goal']-o['desired_goal'])<.025)-1
 return o,float(r),trunc,c
def demos(env,task):
 f=D/'demo'/'I'/task;f.mkdir(parents=True,exist_ok=True)
 ok=[]
 for s in range(710001 if task=='random' else 621001,710101 if task=='random' else 621101):
  o=reset(env,task,s);x=[o['observation']];ag=[o['achieved_goal']];aa=[];cc=[];rr=[]
  for t in range(50):
   a=env.oracle(o);o,r,end,c=step(env,a)
   assert end==(t==49)
   x.append(o['observation']);ag.append(o['achieved_goal']);aa.append(a);cc.append(c);rr.append(r)
  c=np.asarray(cc)
  full=bool(c[-5:,4].all() and c[:,3].max()>5)
  np.savez_compressed(f/('%d.npz'%s),x=x,ag=ag,goal=o['desired_goal'],a=aa,r=rr,contact=c,full=full)
  if full:ok.append(s)
  print('demo',task,s,full,len(ok),flush=True)
  if len(ok)==30:break
 assert len(ok)==30
 (f/'accepted.json').write_text(json.dumps(ok))
if __name__=='__main__':
 app=open_app()
 try:
  from needle_pick import NeedlePick
  from org_task import OrgNeedlePick
  for task,cls in [('random',OrgNeedlePick),('fixed',NeedlePick)]:
   env=cls(lambda x:None)
   try:demos(env,task)
   finally:env.close()
  assert not any(k.startswith('pybullet') for k in sys.modules)
 finally:app.close()
