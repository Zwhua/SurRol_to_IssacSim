from native_env import *
import subprocess,hashlib
smoke='--smoke' in sys.argv
root='/home/zwh/work/SurRoL-SR-VPPV/SurRoL_Native'
def run(env,task,seed):
 cmd=['wsl.exe','-d','Ubuntu','--cd',root,'--exec','env','PYTHONDONTWRITEBYTECODE=1','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','/home/zwh/miniconda3/envs/SurRoL/bin/python','-u','train.py','I',task,str(seed)]
 if smoke:cmd.append('--smoke')
 with (D/('I_%s_%d.log'%(task,seed))).open('a',encoding='utf8',buffering=1) as log:
  proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf8')
  done=False
  try:
   for line in proc.stdout:
    if '@@' not in line:log.write(line);continue
    op,arg=json.loads(line.split('@@',1)[1])
    if op=='reset':
     o=reset(env,task,arg)
     ans={k:v.tolist() for k,v in o.items()}
    elif op=='step':
     before=env.physical_steps if task=='reach' else env.frame
     o,r,end,c=step(env,np.array(arg))
     assert (env.physical_steps if task=='reach' else env.frame)==before+48
     ans=[{k:v.tolist() for k,v in o.items()},r,bool(end),c]
    elif op=='done':ans=True;done=True
    else:raise ValueError(op)
    proc.stdin.write(json.dumps(ans,allow_nan=False)+'\n');proc.stdin.flush()
   assert proc.wait()==0 and done
   assert not any(m.startswith('pybullet') for m in sys.modules)
   log.write('done without PyBullet\n')
  finally:
   proc.stdin.close();proc.wait(timeout=60)
app=open_app()
try:
 from needle_pick import NeedlePick
 from org_task import OrgNeedlePick
 from needle_reach import NeedleReach
 for task,cls,base,trial in [('random',OrgNeedlePick,73501,88002),('fixed',NeedlePick,72411,88001),('reach',NeedleReach,71254,88003)]:
  if len(sys.argv)>1 and not smoke and task not in sys.argv[1:]:continue
  env=cls() if task=='reach' else cls(lambda x:None)
  try:
   for seed in ([trial] if smoke else range(base,base+3)):run(env,task,seed)
  finally:env.close()
finally:app.close()
