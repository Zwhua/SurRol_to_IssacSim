import sys,hashlib,json,os
from pathlib import Path as P
G=P('../毕业设计')
sys.path.insert(0,str(G/'1A/.deps'))
import torch,numpy as np
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for t,name in zip('RFP',['1B-Final/checkpoints/seed_71254/step_005000.pt','2-Final/checkpoints/seed_72411/step_020000.pt','3C-RandomLayout-Extension/checkpoints/seed_73501/step_030000.pt']):
 p=G/name
 a=torch.load(str(p),map_location='cpu',weights_only=True)
 z=P('checkpoints/'+t+'.npz')
 v=np.load(z)
 cfg=json.loads(a['config_json'])
 P('configs/'+t+'.json').write_text(json.dumps(cfg,indent=2))
 print(name,sha(p),sha(z),v.files,flush=True)
 for k in ('mean','std'):
  assert np.array_equal(v[k],np.concatenate([a['normalizers'][u][k].numpy() for u in ['observation','goal']]))
 assert v['limit']==cfg['agent']['norm_clip']
 for j in '0246':
  for k in ['weight','bias']:assert np.array_equal(v[k+j],a['model']['actor.trunk.mlp.'+j+'.'+k].numpy())
 print('PASS', [v['weight'+j].shape for j in '0246'],v['limit'])
