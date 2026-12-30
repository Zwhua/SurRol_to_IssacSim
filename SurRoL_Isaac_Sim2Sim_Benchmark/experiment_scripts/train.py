from pathlib import Path
import sys,os,json
B=Path(__file__).resolve().parents[1]
os.chdir(B)
sys.path.insert(0,str(B/'environments/scripts/local'))
import numpy as np
if os.name=='nt':
 import train_ddpg_her as server
 from physics_only import open_app
 app=open_app()
 try:
  for s in [911,912,913]:
   p=B/'training_logs'/('I'+str(s))
   if (p/'integrity.json').exists():continue
   p.mkdir()
   server.run(p,'sprint',[])
 finally:app.close()
else:
 import learner
 from common import gym,reset
 s=int(sys.argv[1])
 out=B/'training_logs'/('B'+str(s))
 out.mkdir()
 env=gym.make('NeedleReachRL-v0')
 def rpc(op,value):
  if op=='reset':
   state=np.random.get_state()
   o=reset(env,value)
   np.random.set_state(state)
   (out/('%s.json'%value)).write_text(json.dumps({'goal_m':(o['desired_goal']/5).tolist()}))
   return o
  if op=='step':
   o,r,d,_=env.step(np.array(value))
   return o,float(r),False,bool(d)
 learner.rpc=rpc
 learner.run(out,'sprint',None)
 env.close()
