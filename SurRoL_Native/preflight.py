import numpy as np,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
for task,seed in [('fixed',88001),('random',88002),('reach',88003)]:
 roots=[D/'smoke'/k/task/str(seed) for k in 'BI']
 assert len({read(p/'freeze.json')['initial'] for p in roots})==1
 for k,f in zip('BI',roots):
  done=read(f/'done.json')
  assert bool(done['bullet'])==(k=='B') and done['updates']==80
  if task!='reach':assert done['bc']['bc_actor']==80 and done['bc']['bc_effective']>0
  print(task,k,done['bc'])
 for p in roots[0].glob('train_*.npz'):
  with np.load(p) as a,np.load(roots[1]/p.name) as b:
   assert np.array_equal(a['a'],b['a'])
   print('target delta mm',(a['goal']-b['goal'])*200)
   if task!='reach':assert np.allclose(a['goal'],b['goal'],atol=1e-10,rtol=0)
 if task=='reach':continue
 for s in read(D/'demo'/'I'/task/'accepted.json'):
  a,b=[D/'demo'/k/task/('%s.npz'%s) for k in 'BI']
  with np.load(a) as za,np.load(b) as zb:
   assert np.allclose(za['goal'],zb['goal'],atol=1e-10,rtol=0) and not np.array_equal(za['a'],zb['a'])
   assert np.linalg.norm(za['ag'][0,:2]-zb['ag'][0,:2])*200<.05
print('PASS')
