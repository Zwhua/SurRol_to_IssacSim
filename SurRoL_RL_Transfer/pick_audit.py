from audit import D,sha,read,save
import json,sys,numpy as np
def check(seed):
 org=seed in [88002,73501,73502,73503]
 smoke=seed in (88001,88002)
 f=D/'pick_runs'/str(seed)
 if not (f/'freeze.json').exists():return False
 lock=read(f/'freeze.json')
 for n,h in lock['files'].items():assert sha(D.parent/n)==h,n
 cfg=read(D.parent/'毕业设计'/('3B-RandomLayout-DDPGBC' if org else '2-Final')/'configs/protocol.json')
 plan=[]
 for ep in range(1,3 if smoke else 401):
  plan.append(('train',ep,seed*10000+ep-1))
  if ep%100==0 or (smoke and ep==2):
   plan.extend(('val',ep,s) for s in ([890001] if smoke else cfg['validation_seeds'][:30 if org else 3]))
 if not smoke:plan.extend(('test',400,s) for s in (list(range(730001,730101)) if org else cfg['test_seeds'][:10]))
 table=[];count=0
 for tag,ep,s in plan:
  paths=[f/('%s_%s_%04d_%d.json'%(m,tag,ep,s)) for m in 'BI']
  if not all(p.exists() for p in paths):break
  draw=40 if tag=='train' and (smoke or ep>20) else 0
  count+=draw
  for m,p in zip('BI',paths):
   r=read(p);data=p.with_suffix('.npz')
   assert (r['layout'],r['step'],r['phase'],r['engine'],r['updates'])==(s,ep*50,tag,m,count)
   assert sha(data)==r['hash']
   metrics=r.pop('metrics')
   assert len(metrics)==draw
   assert all(0<=z['q_filter_count']<=128 and all(np.isfinite(v) for v in z.values()) for z in metrics)
   with np.load(data) as z:
    x,g,ag,a,c,reward=[z[key] for key in ['x','goal','ag','a','contact','r']]
   assert all(np.isfinite(v).all() for v in [x,g,ag,a,c,reward])
   assert x.shape==(51,19) and a.shape==(50,5) and c.shape==(50,5) and abs(a).max()<=1
   assert np.allclose(x[:,13:16],ag,atol=1e-6,rtol=0)
   dist=np.linalg.norm(ag[1:]-g,axis=1)*200
   assert np.array_equal((dist<5).astype(int)-1,reward)
   assert r['ret']==sum(reward) and r['final']==int(dist[-1]<5)
   assert np.allclose((ag[1:,2]-ag[0,2])*200,c[:,3],atol=.001)
   stable=(dist<5)&c[:,:2].any(1)&(c[:,2]>0)&(a[:,4]<0)
   assert np.array_equal(stable,c[:,4])
   assert int(stable[-5:].all() and c[:,2].any() and c[:,3].max()>5)==r['full']
   if m=='B':ref=(g,a)
   else:
    assert np.allclose(g,ref[0],atol=1e-12,rtol=0)
    if tag=='train' and ep<=20:assert np.array_equal(a,ref[1])
   table.append(r)
 save(f/'verified.csv',table)
 print(seed,'verified',len(table),'of',len(plan)*2,'cycles',count)
 if not (f/'done.json').exists():return False
 assert len(table)==len(plan)*2 and count==read(f/'done.json')['updates']
 assert all(h!=lock['init'] for h in read(f/'done.json')['digests'])
 indices=None
 for m in 'BI':
  with np.load(f/(m+'_her.npz')) as z:arr=z['draws']
  assert arr.shape==(count*2,128,5)
  assert np.all((arr[:,:,2]==-1)|((arr[:,:,2]>arr[:,:,1])&(arr[:,:,2]<=50)))
  assert np.all((arr[:,:,1]>=0)&(arr[:,:,1]<50)) and arr[:,:,0].min()>=0
  assert arr[1::2,:,0].max()<30
  assert (arr[::2,:,0].max(1)<30+(np.arange(count)//40+1)+(0 if smoke else 20)).all()
  if indices is not None:assert np.array_equal(indices,arr[:,:,:3])
  indices=arr[:,:,:3]
 return True
if __name__=='__main__':
 for seed in map(int,sys.argv[1:]):
  if not check(seed):raise SystemExit(1)
