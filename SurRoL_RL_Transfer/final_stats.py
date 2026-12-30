from pathlib import Path
import numpy as np,pandas as pd,json
D=Path(__file__).resolve().parent
R=D/'reports'
a=pd.read_csv(R/'pick_assessment.csv')
t=a[a.phase=='test']
c=pd.read_csv(R/'pick_costs.csv')
d=pd.read_csv(R/'pick_diagnostics.csv')
u=d[d.phase=='test']
assert len(t)==12 and len(d)==6252 and len(c)==12 and (c.steps==20000).all() and (c.cycles==15200).all()
print(t.groupby(['task','engine'])[['full','final','bilateral','grasp','lift','mm','ret']].mean().round(4).to_string())
print(c.groupby(['task','engine'])[['seconds','rollout_s','ret','full']].mean().round(3))
print(pd.crosstab([u.task,u.engine],u.failure).to_string())
print(u.groupby(['task','engine']).initial_gap_mm.agg(['min','mean','max']))
print(a[(a.phase=='val')&(a.task=='random')].groupby(['step','engine'])[['full','ret']].mean())
m=u[u.task=='random'].copy()
m['ok']=(m.failure=='complete').astype(int)
p=m.pivot(index='seed',columns=['engine','layout'],values='ok')
delta=(p['I']-p['B']).values
assert delta.shape==(3,100)
rng=np.random.RandomState(3102)
boot=rng.choice(delta.mean(0),(20000,100)).mean(1)
print(delta.mean(),delta.mean(1).std(ddof=1),np.percentile(boot,[2.5,97.5]))
print('counts across seeds',np.bincount(-delta.sum(0)))
print('control')
for r in json.loads((D/'control/summary.json').read_text()):
 q=json.loads((D/'control'/('%s_%s.json'%(r['seed'],r['mode']))).read_text())['events']
 assert len(q)==50 and sum(x['reward'] for x in q)==r['ret']
 assert int(max(x['lift'] for x in q)>5 and all(x['distance']<5 and x['joint'] and x['touch'] and x['action'][4]<0 for x in q[-5:]))==r['full']
if (D/'control/random_oracle.json').exists():
 rows=json.loads((D/'control/random_oracle.json').read_text())
 for z in rows:
  q=z['events'];assert len(q)==50
  assert int(max(x['lift'] for x in q)>5 and all(x['distance']<5 and x['joint'] and x['contact'] and x['action'][4]<0 for x in q[-5:]))==z['full']
 print('oracle',len(rows),sum(x['full'] for x in rows))
