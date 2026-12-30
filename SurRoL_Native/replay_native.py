from native_env import *
import csv,hashlib
app=open_app()
try:
 import torch
 from extensions import create
 torch.set_num_threads(2)
 with (D/'verified.csv').open() as f:rows=list(csv.DictReader(f))
 out=D/'recheck';out.mkdir(exist_ok=True)
 results=[]
 for task,base in [('fixed',72411),('random',73501),('reach',71254)]:
  env=create(task)
  try:
   for s in range(base,base+3):
    path=D/'models'/(str(s)+'.pt')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    n=ck['normalizers'];m=ck['model']
    assert ck['step']==20000 and ck['updates']==15200
    for row in [x for x in rows if x['engine']=='I' and int(x['seed'])==s and x['phase']=='test'][:3]:
     layout=int(row['layout']);o=reset(env,task,layout)
     assert np.allclose(o['desired_goal'],json.loads(row['goal']),atol=1e-5,rtol=0)
     r=[];a=[];c=[];obs=[];ag=[]
     for t in range(50):
      obs.append(o['observation'])
      y=torch.from_numpy(np.concatenate([(o[k]-n[key]['mean'].numpy())/n[key]['std'].numpy() for k,key in [('observation','observation'),('desired_goal','goal')]]).clip(-5,5).astype('float32')).reshape(1,-1)
      for name,w in m.items():
       if name.startswith('actor.') and name.endswith('weight'):
        y=torch.nn.functional.linear(y,w,m[name[:-6]+'bias'])
        y=y.tanh() if y.shape[1]==5 else y.relu()
      action=y.numpy().flatten()
      o,v,end,q=step(env,action)
      assert end==(t==49)
      ag.append(o['achieved_goal']);a.append(action);r.append(v);c.append(q)
     c=np.asarray(c);a=np.asarray(a);r=np.asarray(r)
     full=int(r[-1]==0) if task=='reach' else int(c[:,3].max()>5 and ((r[-5:]==0)&c[-5:,:2].any(1)&(c[-5:,2]>0)&(a[-5:,4]<0)).all())
     np.savez_compressed(out/('%d_%d.npz'%(s,layout)),obs=obs,ag=ag,a=a,r=r,c=c,goal=o['desired_goal'])
     results.append(dict(seed=s,layout=layout,task=task,full=full,original=int(row['full']),ret=float(r.sum()),original_ret=float(row['ret']),model=hashlib.sha256(path.read_bytes()).hexdigest()))
     print('checked',s,layout,full,row['full'],flush=True)
  finally:env.close()
 assert len(results)==27 and not any(k.startswith('pybullet') for k in sys.modules)
 (out/'summary.json').write_text(json.dumps(results,indent=1))
finally:app.close()
