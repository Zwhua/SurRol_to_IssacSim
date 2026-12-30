from pathlib import Path
import csv,json,numpy as np,hashlib
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for task,start in [('random',73501),('fixed',72411),('reach',71254)]:
 for arm in 'BI':
  sets={x:set() for x in ('train','val','test','demo')}
  if task!='reach':
   f=D/'demo'/arm/task
   sets['demo'].update(read(f/'accepted.json'))
   assert len(sets['demo'])==30
  for s in range(start,start+3):
   p=D/'runs'/arm/task/str(s);data=read(p/'done.json')
   assert data['updates']==15200 and bool(data['bullet'])==(arm=='B')
   last=read(next(p.glob('test_0400_*.json')))['after']
   assert last==data['after']==read(next(p.glob('train_0400_*.json')))['after']
   counts=[]
   for tag in ['train','val','test']:
    paths=list(p.glob(tag+'_*.json'));counts.append(len(paths))
    sets[tag].update(int(x.stem.split('_')[-1]) for x in paths)
    if tag!='train':
     for x in paths:
      ep=int(x.stem.split('_')[1])
      assert read(x)['after']==read(next(p.glob('train_%04d_*.json'%ep)))['after']
   rows.append(dict(task=task,engine=arm,seed=s,updates=data['updates'],bc_active=data['bc'].get('bc_effective',0),train=counts[0],val=counts[1],test=counts[2],model=sha(p/'020000.pt'),her=sha(p/'her.npz')))
  assert len(set.union(*sets.values()))==sum(map(len,sets.values()))
  print(task,arm,{k:len(v) for k,v in sets.items()})
with (D/'evidence.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
print('BC active min max',min(r['bc_active'] for r in rows if r['task']!='reach'),max(r['bc_active'] for r in rows))
