import json,numpy as np
from pathlib import Path
f=next(Path('IsaacNative/standalone').glob('random_ddpgbc_73501*'))
def read(n):return json.loads((f/n).read_text())
cfg=read('config.json');done=read('done.json')
assert done['steps']==20000 and done['buffer']==430 and done['demos']==30 and not done['quick']
assert cfg['agent']['update_epoch']==40 and cfg['n_seed_steps']==1000
rows=read('evaluation.json');assert [x['layout'] for x in rows]==list(range(730001,730101))
for row in rows:
 with np.load(f/('eval_%d.npz'%row['layout'])) as z:
  d=np.linalg.norm(z['ag']-z['goal'],axis=1)*200
  c=z['contact'];a=z['actions'];r=z['reward']
  assert np.array_equal(r,(d<5).astype(int)-1)
  assert len(a)==50 and sum(r)==row['reward']
  assert row['full']==int(c[:,3].max()>5 and ((d[-5:]<5)&(a[-5:,4]<0)&(c[-5:,2]>0)&c[-5:,:2].any(1)).all())
assert np.mean([x['full'] for x in rows])==done['held_out']
metrics=[json.loads(l) for l in (f/'metrics.jsonl').read_text().splitlines()]
assert [x['step'] for x in metrics if x['phase']=='eval']==[5000,10000,15000,20000]
print(done)
print('avg return',np.mean([x['reward'] for x in rows]),'final',sum(x['final'] for x in rows))
print('validation',[(x['step'],x['metrics']['episode_sr']) for x in metrics if x['phase']=='eval'])
print('PASS')
