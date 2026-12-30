from pathlib import Path as P
from collections import defaultdict,Counter
import numpy as np, json,csv,hashlib,math
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import binom
def table(name,data):
 if not data:return
 with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def first(xs):return next((i for i,x in enumerate(xs,1) if x),0)
def wil(k,n):
 if n<2:return 'N/A'
 p=k/n;z=1.959964
 a=p+z*z/2/n;b=z*np.sqrt((p*(1-p)+z*z/4/n)/n)
 return '%.2f–%.2f'%(max(0,a-b)*100/(1+z*z/n),(a+b)*100/(1+z*z/n))
def load(f):return json.loads(P(f).read_text())
def read(c,tag):return load('trajectories/'+c+tag+'.json')['rows']
def arr(r,k):return np.array([x[k] for x in r])
def xyz(r):return arr(r,'observation')[:,:3]*200
def needle(r):return arr(r,'achieved_goal')*200
def metrics(r,t):
 y=r[1:];e=arr(y,'err');a=arr(y,'a')
 assert len(y)==50 and np.isfinite(a).all() and abs(a).max()<=1.000001
 assert np.array_equal(e<5,arr(y,'r')==0)
 hit=e<5;g=arr(y,'gr');touch=arr(y,'touch');closed=a[:,4]<0
 lift=(needle(r)[1:,2]-needle(r)[0,2])>5
 ok=bool(hit[-1])
 stages={}
 if t!='R':
  obs=arr(y,'observation')
  dist=np.linalg.norm(xyz(y)-needle(y)-[0,0,9.5],axis=1)
  yaw=abs((obs[:,5]-obs[:,18]+np.pi/2)%np.pi-np.pi/2)
  ok=bool(g.any() and lift.any() and (hit & g & closed & touch.any(1))[-5:].all())
  for name,flag in zip(keys,[dist<=8,(dist<=4)&(yaw<=np.pi/12),closed,touch.all(1),g,lift,g&hit,[ok]]):
   stages[name]=int(any(flag))
 failure='success' if ok else next((k for k,v in stages.items() if not v),'goal')
 return dict(success=int(ok),failure=failure,final_mm=e[-1],ret=sum(arr(y,'r')),first_goal=first(hit),first_contact=first(touch.all(1)),first_grasp=first(g),drop=int(any(g[:-1]&~g[1:])),**{k:stages.get(k,'') for k in keys})
keys='approach align close contact grasp lift transport hold'.split()
labels=dict(R='NeedleReach',F='Fixed NeedlePick',P='Randomized NeedlePick')
groups=defaultdict(list);db={};logs=[]
for f in sorted(P('trajectories').glob('*.json')):
 x=load(f);c=x['id'];t=c[:2] if c[1] in 'JD' else c[0];tag=x['platform']+x['policy'];r=x['rows']
 m=metrics(r,t)
 rec=dict(case=c,split=x['split'],task=t,tag=tag,experiment={'BO':'E01','IO':'E02','BU':'E03','IU':'E04','BA':'E05','IA':'E06','IN':'E07','BN':'E08','IM':'E09','IX':'E10'}.get(tag,'retrain'),**m,step_s=x['step_s'],latency_ms=x['infer_s']*20,start=x['start'],end=x['end'],memory_MiB=x['mem']['kit_working_set_mib'] if tag[0]=='I' else x['mem']/1024,model=x['sha256'],file=str(f),trace_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
 logs.append(rec)
 if x['split']=='heldout_test':db[c,tag]=rec;groups[t,tag].append(rec)
table('EXPERIMENT_MANIFEST',logs)
def aggregate(g):
 a=sum(x['success'] for x in g)
 return dict(n=len(g),wins=a,SR=100*a/len(g),Wilson95=wil(a,len(g)) if g[0]['task']!='FD' else 'N/A',steps_s=50*len(g)/sum(x['step_s'] for x in g),inference_ms=np.mean([x['latency_ms'] for x in g]),mean_final_mm=np.mean([x['final_mm'] for x in g]),memory_MiB=max(x['memory_MiB'] for x in g),**{k:sum(x[k] or 0 for x in g) if g[0]['task']!='R' else '' for k in keys+['drop']})
agg=[dict(task=t,tag=p,**aggregate(g)) for (t,p),g in sorted(groups.items())]
table('evaluation_results/groups',agg)
pairs=[];core=[];replay=[];recovery=[]
rng=np.random.RandomState(142)
def diff(b,i):
 dx=np.linalg.norm(xyz(b)-xyz(i),axis=1)
 dr=(Rot.from_euler('xyz',arr(b,'observation')[:,3:6]).inv()*Rot.from_euler('xyz',arr(i,'observation')[:,3:6])).magnitude()
 obj=np.linalg.norm(needle(b)-needle(i),axis=1)
 return dict(initial_eef_mm=dx[0],initial_ag_mm=obj[0],eef_rmse_mm=np.mean(dx**2)**.5,rot_rmse_deg=np.mean(dr**2)**.5*180/np.pi,ag_rmse_mm=np.mean(obj**2)**.5,jaw_rmse_rad=np.mean((arr(b,'observation')[:,6]-arr(i,'observation')[:,6])**2)**.5)
for t in ['R','F','P','FD','FJ']:
 ids=sorted(c for c,k in db if k=='IA' and db[c,k]['task']==t and (c,'BA') in db)
 if not ids:continue
 for c in ids:
  b,i=db[c,'BA'],db[c,'IA']
  assert b['model']==i['model']
  br,ir=read(c,'BA'),read(c,'IA')
  assert np.allclose(br[0]['desired_goal'],ir[0]['desired_goal'],atol=1e-6,rtol=0)
  pairs.append(dict(case=c,B=b['success'],I=i['success'],source_failure=b['failure'],target_failure=i['failure'],**diff(br,ir)))
  if (c,'IX') in db:
   xr=read(c,'IX')
   assert np.array_equal(arr(br[1:],'a'),arr(xr[1:],'a'))
   replay.append(dict(case=c,**diff(br,xr),Bcontact=b['first_contact'],Icontact=db[c,'IX']['first_contact'],Bgrasp=b['first_grasp'],Igrasp=db[c,'IX']['first_grasp']))
  if (c,'IM') in db:recovery.append(dict(case=c,base=i['success'],adapt=db[c,'IM']['success']))
 n=len(ids)
 b,i=np.array([[db[c,k]['success'] for c in ids] for k in ['BA','IA']])
 both=int(sum(b*i));l=int(sum(b)-both);u=int(sum(i)-both)
 draws=rng.randint(n,size=(5000,n));a=b[draws].mean(1);d=i[draws].mean(1)
 ci=lambda x:'%.2f–%.2f'%tuple(np.percentile(x*100,[2.5,97.5])) if t!='FD' and n>1 and len(x) else 'N/A'
 def extra(tag):
  z=groups.get((t,tag),[])
  return str(sum(x['success'] for x in z))+'/'+str(len(z)) if z else 'NOT RUN'
 core.append(dict(task=labels.get(t,t),source={'R':'DDPG+HER 71254','F':'DDPG+HER+BC 72411','P':'DDPG+HER+BC 73501'}[t[0]],n=n,B=int(sum(b)),I=int(sum(i)),Bullet_pct=b.mean()*100,Isaac_pct=i.mean()*100,PRR_pct=100*sum(i)/sum(b) if sum(b) else 'N/A',delta_pp=100*(i-b).mean(),retained_pct=100*both/sum(b) if sum(b) else 'N/A',native=extra('IN'),adapted=extra('IM'),both=both,lost=l,gained=u,neither=n-both-l-u,B95=wil(sum(b),n) if t!='FD' else 'N/A',I95=wil(sum(i),n) if t!='FD' else 'N/A',PRR95=ci(d[a>0]/a[a>0]),delta95=ci(d-a),McNemar=min(1,2*binom.cdf(min(l,u),l+u,.5)) if n>1 and l+u else 'N/A'))
table('FINAL_RESULTS',[x for x in core if len(x['task'])>2]);table('evaluation_results/fixed_extra',[x for x in core if len(x['task'])==2])
for k,x in [('pairs',pairs),('replay',replay),('recovery',recovery)]:table('evaluation_results/'+k,x)
for x in core:print(x)

def qerr(b,i):
 q=arr(b,'q')[:,:6];q[:,2]/=5
 v=arr(i,'q')[:,[0,2,6,7,8,9]]
 e=q-v
 return dict(insertion_mm=1000*np.mean(e[:,2]**2)**.5,rotary_deg=np.rad2deg(np.mean(e[:,[0,1,3,4,5]]**2)**.5))
for a in replay:
 c=a['case'];a.update(qerr(read(c,'BA'),read(c,'IX')))
table('evaluation_results/replay',replay)
abl=[]
for path in sorted(P('raw_data/ablation').glob('*.json')):
 x=load(path);a,b,_=path.stem.split('_')
 abl.append(dict(case=x['id'],block=a,jaw_mu=.4 if a=='1' else .5,order=b,tag=x['policy'],**metrics(x['rows'],x['id'][0])))
table('evaluation_results/ablation',abl)
lost=[x for x in pairs if x['B'] and not x['I']]
table('evaluation_results/lost',lost)
train=[]
for t,offset in zip('RFP',[0,1000,2000]):
 for s in [911,912,913]:
  for plat in 'BI':
   path=P('training_logs')/(plat+str(s+offset))
   if not (path/'integrity.json').exists():continue
   it=load(path/'integrity.json')
   g=groups.get((t,plat+str(s-910)),[])
   a=load(path/'episodes.json')
   assert it['updates']==400 and len(a)==20
   train.append(dict(task=t,platform=plat,seed=s+offset,steps=1000,physics_ex_reset=48000,updates=400,seconds=it['elapsed_s'],train_hits=sum(r['final'] for r in a),test_n=len(g),test_success=sum(x['success'] for x in g) if g else '',initial_hash=hashlib.sha256((path/'step_000000.pt').read_bytes()).hexdigest(),model_hash=hashlib.sha256((path/'step_001000.pt').read_bytes()).hexdigest()))
table('evaluation_results/train',train)
events=[]
for t in ['P','FJ']:
 for k in ['BA','IA']:
  g=groups.get((t,k),[])
  if not g:continue
  for i,key in enumerate(keys):
   events.append(dict(task=t,platform=k,n=len(g),event=key,marginal=sum(x[key] for x in g),cumulative=sum(all(x[v] for v in keys[:i+1]) for x in g),first_missing=sum(x['failure']==key for x in g)))
table('evaluation_results/stages',events)

