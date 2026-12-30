import sys,json,glob,hashlib,subprocess,csv
from pathlib import Path as P
sys.path.insert(0,'../毕业设计/1A/.deps')
import torch,numpy as np
for d in sorted(P('training_logs').glob('B*')):
 i=d.with_name('I'+d.name[1:])
 def read(p):
  return torch.load(str(p/'step_000000.pt'),map_location='cpu',weights_only=True)['model']
 b,a=map(read,[d,i])
 assert all(torch.equal(v,a[k]) for k,v in b.items())
 for k in ['steps','updates']:
  z=[(p/(k+'.jsonl')).read_text().splitlines() for p in [d,i]]
  assert [len(v) for v in z]==([1000]*2 if k=='steps' else [400]*2)
  if k=='steps':
   for m,n in zip(*z):
    x,y=map(json.loads,[m,n])
    assert x['seed']==y['seed'] and np.allclose(x['goal'],y['goal'])
 print(d,'initial state & goals match')
for t in 'RP':
 z=[json.loads(p.read_text()) for p in P('benchmark_cases/heldout_test').glob(t+'*.json')]
 assert len(set(tuple(a['source_pose_unsettled_m']) for a in z))==200
for p in P('videos').glob('*.mp4'):
 info=subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames','-of','csv=p=0',str(p)]).decode().strip()
 print(p,info)
 assert info=='1280,720,51'
