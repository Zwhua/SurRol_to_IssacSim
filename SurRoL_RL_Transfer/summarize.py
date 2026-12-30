"""Compute paired learning curves from independently verified trajectories only."""
import sys,math,json,csv
from pathlib import Path
import numpy as np
from audit import C,D,save,audit
O=D/'reports';O.mkdir(exist_ok=True)
curves=[];validation=[];endpoint=[];effects=[];training=[];all_tests=[]
for seed in C['train_seeds']:
 rows=audit(seed)
 if not rows:continue
 for engine in 'BI':
  group=[r for r in rows if r['engine']==engine]
  tr=[r for r in group if r['phase']=='train']
  if not tr:continue
  avg=lambda seq,k:float(np.mean([x[k] for x in seq]))
  for j,r in enumerate(tr):
   window=tr[max(0,j-19):j+1]
   curves.append(dict(seed=seed,engine=engine,step=r['step'],reward=r['ret'],**{k:avg(window,k) for k in ['ret','final','hold5','mm']}))
  val=[]
  for step in sorted({r['step'] for r in group if r['phase']=='val'}):
   vs=[r for r in group if r['phase']=='val' and r['step']==step]
   if len(vs)!=30:continue
   assert [r['layout'] for r in vs]==C['validation_seeds']
   val.append(dict(seed=seed,engine=engine,step=step,n=30,**{k:avg(vs,k) for k in ['ret','final','ever','hold5','mm']},median_mm=float(np.median([r['mm'] for r in vs]))))
  validation.extend(val)
  threshold=next(((a['step'],b['step']) for a,b in zip(val,val[1:]) if min(a['final'],b['final'])>=.9),('',''))
  tm=sum(r['total_s'] for r in tr)
  training.append(dict(seed=seed,engine=engine,steps=tr[-1]['step'],updates=tr[-1]['updates'],ret=avg(tr,'ret'),final=avg(tr,'final'),first_positive_episode=next((r['step']//50 for r in tr if r['ever']),''),threshold_step=threshold[0],confirmation_step=threshold[1],last_val=val[-1]['step'] if val else 0,seconds=tm,step_s=tr[-1]['step']/tm,rollout_s=sum(r['rollout_s'] for r in tr),optimizer_and_buffer_s=sum(r['update_s'] for r in tr)))
  test=[r for r in group if r['phase']=='test']
  if len(test)!=100 or not (D/'runs'/str(seed)/'done.json').exists():continue
  assert [r['layout'] for r in test]==C['test_seeds']
  all_tests.extend(test)
  p=avg(test,'final');z=1.95996398454;den=1+z*z/100;mu=(p+z*z/200)/den
  radius=z*math.sqrt(p*(1-p)/100+z*z/40000)/den
  endpoint.append(dict(seed=seed,engine=engine,n=100,lo=max(0,mu-radius),hi=min(1,mu+radius),**{k:avg(test,k) for k in ['final','ever','hold5','mm','ret','min_mm']}))
 if len([x for x in endpoint if x['seed']==seed])==2:
  b,i=[[x['final'] for x in all_tests if x['engine']==k and x['seed']==seed] for k in 'BI']
  delta=np.subtract(i,b);wins=int(sum(delta>0));losses=int(sum(delta<0));n=wins+losses
  from math import factorial
  p=min(1,2*sum(factorial(n)//(factorial(j)*factorial(n-j)) for j in range(min(wins,losses)+1))/2**n)
  lo,hi=np.percentile(np.random.RandomState(761).choice(delta,(10000,100)).mean(1),[2.5,97.5])
  effects.append(dict(seed=seed,success_gap=float(delta.mean()),layout_lo=lo,layout_hi=hi,isaac_only=wins,bullet_only=losses,exact_p=p))
for name,data in [('curves',curves),('validation',validation),('training',training),('terminal_test',endpoint),('paired_effect',effects)]:
 save(O/(name+'.csv'),data)
print('verified final seed pairs',len(effects),'of 3')
if len(effects)==3:
 for k in ['ret','final','hold5','mm']:
  b,i=[np.array([x[k] for x in endpoint if x['engine']==e]) for e in 'BI']
  print(k,'B',b.mean(),b.std(ddof=1),'I',i.mean(),i.std(ddof=1),'paired I-B',(i-b).mean(),(i-b).std(ddof=1))
