import numpy as np,sys,json
from pathlib import Path as P
sys.path.insert(0,'../毕业设计/1A/.deps')
import torch
for t,base in [("F",1000),("P",2000)]:
 for s in range(base+911,base+914):
  for side in sys.argv[1]:
   a=torch.load('training_logs/'+side+str(s)+'/step_001000.pt',map_location='cpu',weights_only=True)
   v={k:np.concatenate([a['normalizers'][u][k].numpy() for u in ['observation','goal']]) for k in ['mean','std']}
   v['limit']=json.loads(a['config_json'])['agent']['norm_clip']
   for j in '0246':
    for k in ['weight','bias']:v[k+j]=a['model']['actor.trunk.mlp.'+j+'.'+k].numpy()
   np.savez('checkpoints/'+t+side+str(s)[-1]+'.npz',**v)
