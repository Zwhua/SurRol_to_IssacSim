import numpy as np
a=np.load('recheck/original_72412.npz');b=np.load('recheck/72412_630003.npz')
for key,x,y in [('x',a['x'][:-1],b['obs']),('a',a['a'],b['a']),('ag',a['ag'][1:],b['ag']),('contact',a['contact'][:,:3],b['c'][:,:3])]:
 d=np.max(abs(x-y),axis=1)
 print(key,'initial',d[0],'maximum',d.max(),'first >1e-5',np.flatnonzero(d>1e-5)[:1]+1)
for z,k in [(a,'contact'),(b,'c')]:
 print('grasp frames',z[k][:,2].sum(),'peak lift',z[k][:,3].max(),'return',z['r'].sum())
