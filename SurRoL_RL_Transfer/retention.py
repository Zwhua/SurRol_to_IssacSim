"""Paired distance traces for complete evaluation panels only."""
from audit import *
out=D/'reports'
out.mkdir(exist_ok=True)
rows=[];summary=[]
for seed in C['train_seeds']:
 f=D/'runs'/str(seed)
 if not (f/'verified.csv').exists():continue
 with (f/'verified.csv').open() as h: records=list(csv.DictReader(h))
 for phase,steps,layouts in [('val',points,C['validation_seeds']),('test',[400],C['test_seeds'])]:
  for ep in steps:
   pool=[q for q in records if q['phase']==phase and int(q['step'])==ep*50]
   if len(pool)!=2*len(layouts):continue
   for k in 'BI':
    block=[]
    for q in pool:
     if q['engine']!=k:continue
     stem=f/('%s_%s_%04d_%s.npz'%(k,phase,ep,q['layout']))
     assert sha(stem)==q['hash']
     with np.load(stem) as z:
      err=(z['ag'][1:]-z['goal'])*200
      a=z['a']
     dist=np.linalg.norm(err,axis=1);hits=np.flatnonzero(dist<5)
     assert (dist[-1]<5)==bool(int(q['final']))
     row=dict(seed=seed,phase=phase,step=ep*50,engine=k,layout=int(q['layout']),first=int(hits[0]+1) if len(hits) else 0,final=int(dist[-1]<5),lost=int(len(hits)>0 and dist[-1]>=5),reentries=int(np.sum((dist[1:]<5)&(dist[:-1]>=5)))-int(len(hits)>0 and hits[0]!=0),n_hit=len(hits),last10_mm=float(dist[-10:].mean()),tip_move_mm=float(np.linalg.norm(np.diff(err[-10:],axis=0),axis=1).mean()),command_mm=float(np.linalg.norm(a[-10:,:3],axis=1).mean()*10),dx=err[-1,0],dy=err[-1,1],dz=err[-1,2])
     block.append(row);rows.append(row)
    assert sorted(r['layout'] for r in block)==sorted(layouts)
    first=[q['first'] for q in block if q['first']]
    summary.append(dict(seed=seed,phase=phase,step=ep*50,engine=k,n=len(block),ever=len(first),end=sum(q['final'] for q in block),lost=sum(q['lost'] for q in block),median_first=np.median(first) if first else '',**{m:np.mean([q[m] for q in block]) for m in ['n_hit','reentries','last10_mm','tip_move_mm','command_mm','dx','dy','dz']}))
save(out/'entry.csv',rows);save(out/'retention.csv',summary)
