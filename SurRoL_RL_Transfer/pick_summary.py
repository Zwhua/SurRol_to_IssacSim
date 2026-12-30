from audit import D,save
from pick_audit import check
import csv,sys,numpy as np
O=D/'reports';O.mkdir(exist_ok=True)
from pick_details import details
diagnostics=[]
windows=[];panels=[];costs=[];pairs=[]
for seed in (72411,72412,72413,73501,73502,73503):
 f=D/'pick_runs'/str(seed)
 if not (f/'freeze.json').exists():continue
 org=seed>=73501
 task='random' if org else 'fixed'
 complete=check(seed)
 if not (f/'verified.csv').exists():continue
 with (f/'verified.csv').open() as stream:rows=list(csv.DictReader(stream))
 measure=['full','final','hold5','bilateral','grasp','lift','mm','ret']
 def avg(a):
  return {k:np.mean([float(x[k]) for x in a]) for k in measure}
 def total(a,k):return sum(float(x[k]) for x in a)
 starts={}
 for m in 'BI':
  r=[x for x in rows if x['engine']==m]
  tr=[x for x in r if x['phase']=='train']
  if not tr:continue
  label=dict(task=task,seed=seed,engine=m)

  for x in r:
   extra,start,goal=details(f,x)
   key=(x['phase'],x['step'],x['layout'])
   if m=='B':starts[key]=start
   diagnostics.append(dict(**label,phase=key[0],step=key[1],layout=key[2],initial_gap_mm=np.linalg.norm(start-starts[key])*200 if m=='I' else '',start_mm=np.linalg.norm(start-goal)*200,**extra))
  for j,x in enumerate(tr):windows.append(dict(**label,step=int(x['step']),reward=x['ret'],**avg(tr[max(0,j-19):j+1])))
  passed=[]
  for phase,step in [('val',i) for i in (5000,10000,15000,20000)]+[('test',20000)]:
   block=[x for x in r if x['phase']==phase and int(x['step'])==step]
   if len(block)!=({'val':30,'test':100} if org else {'val':3,'test':10})[phase]:continue
   if phase=='test' and not complete:continue
   metrics=avg(block)
   panels.append(dict(**label,phase=phase,step=step,n=len(block),unique_layouts=len(block) if org else 1,**metrics))
   if phase=='val':passed.append((step,metrics['full']>=.9))
  t=next(((p[0],q[0]) for p,q in zip(passed,passed[1:]) if p[1] and q[1]),('',''))
  costs.append(dict(**label,steps=tr[-1]['step'],cycles=tr[-1]['updates'],seconds=total(tr,'total_s'),rollout_s=total(tr,'rollout_s'),first_step=t[0],confirm_step=t[1],**avg(tr)))
 if complete:
  b,i=[{int(x['layout']):int(x['full']) for x in rows if x['phase']=='test' and x['engine']==k} for k in 'BI']
  assert set(i)==set(b)
  d=np.array([i[s]-b[s] for s in sorted(b)])
  lo,hi=np.percentile(np.random.RandomState(761).choice(d,(10000,len(d))).mean(1),[2.5,97.5]) if org else ('','')
  pairs.append(dict(task=task,seed=seed,n=len(b),unique_layouts=len(b) if org else 1,delta=d.mean(),isaac_only=sum(d==1),bullet_only=sum(d==-1),layout_lo=lo,layout_hi=hi))
for name,rows in [('diagnostics',diagnostics),('curves',windows),('assessment',panels),('costs',costs),('pairs',pairs)]:save(O/('pick_'+name+'.csv'),rows)


