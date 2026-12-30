from audit import D
import numpy as np
f=D/'pick_runs/72411'
for key in 'BI':
 with np.load(next(f.glob(key+'_val_0200*.npz'))) as z:
  print(key,np.round(z['x'][0],5))
  print(np.round(z['a'][:3],3))
  print('angles',np.round(np.ptp(z['x'][:,[3,4,5,16,17,18]],axis=0),3))
