from pathlib import Path
import json,os,sys,time,subprocess,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'environments/scripts/local'))
from physics_only import open_app
import numpy as np
root='/home/zwh/work/SurRoL-SR-VPPV/SurRoL_RL_Transfer'
def train(env,seed):
 cmd=['wsl.exe','-d','Ubuntu','--cd',root,'--exec','env','PYTHONDONTWRITEBYTECODE=1','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=1','LP_NUM_THREADS=2','/home/zwh/miniconda3/envs/SurRoL/bin/python','-u','pick_learner.py',str(seed)]
 with (D/('pick_%s.log'%seed)).open('a',encoding='utf8',buffering=1) as log:
  proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf-8')
  count=0;finished=False
  try:
   for line in proc.stdout:
    if '@@' in line and not line.startswith('@@'):
     prefix,line=line.split('@@',1);log.write(prefix+'\n');line='@@'+line
    if not line.startswith('@@'):
     log.write(line);continue
    op,val=json.loads(line[2:])
    if op=='reset':
     s,g=val;r=np.random.RandomState(s);yaw=(r.rand()-.5)*np.pi
     xy=[.55,0]+(r.rand(2)-.5)*.02
     o,info=env.reset(seed=s,options={'layout':dict(layout_id=str(s),goal_m=g,source_pose_unsettled_m=[*xy,.6872,0,0,np.sin(yaw/2),np.cos(yaw/2)])})
     ans={k:v.tolist() for k,v in o.items()}
    elif op=='step':
     prior=env.frame
     o,r,term,trunc,info=env.step(np.array(val))
     assert env.frame==prior+48
     touch=info['contacts'] if 'contacts' in info else (info['left_contact'],info['right_contact'])
     signals=[bool(touch[0]),bool(touch[1]),bool(info['grasp_constraint_exists']),float(info['lift_m']*1000),bool(info.get('stable',info.get('stable_step')))]
     ans=[{k:v.tolist() for k,v in o.items()},float(r),bool(term),bool(trunc),signals];count+=1
    elif op=='done':finished=True;ans=True
    else:raise ValueError(op)
    proc.stdin.write(json.dumps(ans,allow_nan=False)+'\n');proc.stdin.flush()
   assert proc.wait()==0 and finished,('learner exit',proc.returncode)
   log.write('finished live steps %d\n'%count)
  finally:
   proc.stdin.close()
   if proc.poll() is None:proc.wait(timeout=45)
app=open_app()
try:
 sys.path[:0]=[str(D/'environments/scripts'/x) for x in ['lp1','lp4']]
 from needle_pick import NeedlePick
 from org_task import OrgNeedlePick
 for arg in sys.argv[1:]:
  seed=int(arg)
  cls=OrgNeedlePick if seed in [88002,73501,73502,73503] else NeedlePick
  env=cls(lambda x:None)
  try:train(env,seed)
  finally:env.close()
finally:app.close()

