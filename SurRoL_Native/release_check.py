from pathlib import Path
import csv,hashlib,json,zipfile,numpy as np
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
P=D/'IsaacNative'
with zipfile.ZipFile('IsaacNative.zip') as z:
 assert z.testzip() is None
 for name,h in read(P/'SHA256.json').items():
  assert sha(P/name)==h==hashlib.sha256(z.read('IsaacNative/'+name)).hexdigest(),name
print('Verified packaged files',len(read(P/'SHA256.json')))
for row in csv.DictReader(open('results/evidence.csv')):
 if row['engine']=='I':assert sha(P/'models'/(row['seed']+'.pt'))==row['model']
done=[p for p in P.glob('standalone/*/done.json') if read(p)['quick']]
assert {read(p)['task'] for p in done}=={'random','fixed','reach','peg','gauze'}
for p in done:
 x=read(p);task=x['task'];folder=p.parent
 assert x['quick'] and x['steps']==100 and x['buffer']==x['demos']+2
 assert (folder/'model/weights_ep2.pth').is_file() and len(read(folder/'evaluation.json'))==1
 assert np.load(folder/'eval_899901.npz')['actions'].shape==(50,5)
 print('Windows test',task,x['steps'],x['demos'],x['buffer'])
 if task=='reach':continue
 f=P/'demo'/'I'/task;ids=read(f/'accepted.json')
 assert len(ids)==len(set(ids))==30
 for s in ids:
  with np.load(f/('%d.npz'%s)) as z:
   a,c,r=z['a'],z['contact'],z['r'];d=z['ag'][1:]-z['goal']
   assert a.shape==(50,5) and c[:,3].max()>5 and np.isfinite(a).all()
   if task=='peg':
    hit=(np.linalg.norm(d[:,:2],axis=1)<.025)&(abs(d[:,2])<.02)
    assert hit[-1] and c[:,2].any() and not c[-1,2]
   else:
    hit=np.linalg.norm(d,axis=1)<.025
    assert (hit[-5:]&(a[-5:,4]<0)&c[-5:,:2].any(1)&(c[-5:,2]>0)).all()
   assert np.array_equal(hit.astype(int)-1,r)
rep=read(D/'recheck/summary.json')
assert len(rep)==27
for row in rep:
 assert sha(P/'models'/(str(row['seed'])+'.pt'))==row['model']
 with np.load('recheck/%d_%d.npz'%(row['seed'],row['layout'])) as z:
  assert sum(z['r'])==row['ret'] and z['a'].shape==(50,5)
print('replay',sum(r['full']==r['original'] for r in rep),len(rep))
print('PASS')

