"""Independent cross-check of mixed and expert HER samples."""
from pathlib import Path
import numpy as np, json
def check_draws(tape,expert,online,warmup):
 ag=np.concatenate([expert['achieved_goal'],np.stack([v['ag'] for v in online])])
 goals=np.concatenate([expert['desired_goal'][:,:50],np.stack([np.tile(v['goal'],(50,1)) for v in online])])
 n=len(expert['achieved_goal'])
 assert n==30 and len(tape)==(len(online)-warmup)*80
 result=[]
 for j in (0,1):
  samples=tape[j::2]
  changed=0;positive=0
  for i in range(0,len(samples),40):
   ep,t,f,r,raw=samples[i:i+40].reshape(-1,5).astype(int).T
   assert np.all((ep>=0)&(ep<(n if j else n+warmup+i//40+1)))
   assert np.all((t>=0)&(t<50)) and np.all((f==-1)|((f>t)&(f<=50)))
   next_ag=ag[ep,t+1]
   old=goals[ep,t]
   new=np.where((f!=-1)[:,None],ag[ep,f],old)
   for label,target in [(r,new),(raw,old)]:
    calc=(np.linalg.norm(next_ag-target,axis=1)<.025).astype(int)-1
    assert np.array_equal(calc,label),(j,i,int(np.count_nonzero(calc!=label)))
   changed+=int((f!=-1).sum());positive+=int((r==0).sum())
  result.append(dict(pool=['mixed','expert'][j],draws=int(np.prod(samples.shape[:2])),relabeled=changed,positive=positive))
 return result
if __name__=='__main__':
 import sys,hashlib
 D=Path(__file__).resolve().parent
 for seed in map(int,sys.argv[1:]):
  org=seed in [73501,73502,73503,88002]
  stage=D.parent/'毕业设计'/('3B-RandomLayout-DDPGBC' if org else '2-Final')
  root=D/'pick_runs'/str(seed)
  demo='demonstrations/oracle_numeric_transitions.npz'
  expected=json.loads((stage/'demonstrations/manifest.json').read_text())['files'][demo]
  assert hashlib.sha256((stage/demo).read_bytes()).hexdigest()==expected
  report={}
  with np.load(stage/demo) as z:
   expert=dict(z)
  for k in 'BI':
   online=[]
   for path in sorted(root.glob(k+'_train_*.npz')):
    with np.load(path) as z:online.append(dict(ag=z['ag'],goal=z['goal']))
   with np.load(root/(k+'_her.npz')) as z:
    report[k]=check_draws(z['draws'],expert,online,0 if seed in (88001,88002) else 20)
  assert report['B'][1]==report['I'][1]
  (root/'dual_her_check.json').write_text(json.dumps(report,indent=2))
  print(seed,report)
