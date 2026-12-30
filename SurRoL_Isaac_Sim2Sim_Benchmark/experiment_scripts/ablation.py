from pathlib import Path
import sys,os,json,time,hashlib,datetime
import numpy as np
B=Path(__file__).resolve().parents[1]
os.chdir(B)
G=B.parent/'毕业设计'
win=os.name=='nt'
plat='I' if win else 'B'
if win:
 sys.path[:0]=[str(B/'environments/scripts'/x) for x in ['lp4','local','lp1','lp2']]
 from evaluate import OrgNeedlePick,open_app,kit_memory,available_mib
 from needle_reach import NeedleReach
 from needle_pick import NeedlePick
 app=open_app()
else:
 sys.path[:0]=[str(G/x) for x in ['1A','1A/.deps','2-NeedlePick','3D-Final-Evaluation']]
 import org_adapter,instrument
 from common import gym,reset,bullet as pb,initialize
 initialize(0,1)
def js(x):return json.dumps(x,default=lambda a:a.tolist(),allow_nan=False)
def save(p,x):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(js(x))
 tmp.replace(p)
def run(t,n,pols):
 reach=t=='R'
 if win:env=NeedleReach() if reach else (NeedlePick if t=='F' else OrgNeedlePick)(lambda x:None)
 else:
  instrument.ENV='NeedlePickRL-v0' if t=='F' else org_adapter.ENV
  ep=instrument.Episodes()
  if reach:env=gym.make('NeedleReachRL-v0')
 for i in range(-4,-2):
  if t=='F' and i in [-3,-1]:continue
  seed=8610000+'RFP'.index(t)*10000+i
  part='development' if i< -2 else 'validation' if i<0 else 'heldout_test'
  cid=t+str(seed)
  series=os.environ.get('SERIES','')
  
  path=Path('benchmark_cases')/part/(cid+'.json')
  for pol in pols:
   out=Path('raw_data/ablation')/(series+cid+plat+pol+'.json')
   if out.exists():continue
   start=time.time()
   rng=np.random.RandomState(seed+11111)
   src=Path('trajectories')/(cid+'BA.json')
   if pol=='X':
    if not src.exists():continue
    replay=json.loads(src.read_text())['rows'][1:]
   actor=Path('checkpoints')/((t if pol in 'AXOU' else t+pol)+'.npz')
   with np.load(actor) as z:w=dict(z)
   if win:
    if available_mib()<550:raise MemoryError('low system memory')
    if not path.exists():continue
    c=json.loads(path.read_text())
    o,info=env.reset(seed=seed,options={'layout':c})
    mem=kit_memory()
   else:
    if reach:o=reset(env,seed)
    else:env,o=ep.start(seed)
    u=env.unwrapped
    r=np.random.RandomState(seed)
    yaw=np.pi*.1 if t=='F' else (r.rand()-.5)*np.pi
    xy=[.55,0] if t=='F' else [.55,0]+(r.rand(2)-.5)*.02
    pose=[*xy,.6872,0,0,np.sin(yaw/2),np.cos(yaw/2)]
    c=dict(seed=seed,layout_id=cid,task=t,split=part,source_yaw_rad=yaw,source_pose_unsettled_m=pose,goal_m=o['desired_goal']/5,initial=o)
    import resource
    mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
   if series=='J':
    pre=np.r_[np.random.RandomState(seed).uniform(-1,1,4)*[.4,.4,.22,.15],.5]
    for _ in range(2):o=env.step(pre.copy())[0]
    if win:env.episode_step=0
    else:env._elapsed_steps=0
    c.update(prelude=[pre.tolist()]*2,initial=o)
   assert np.allclose(o['desired_goal']/5,c['goal_m'],atol=1e-7),(o,c)
   rows=[];elapsed=lat=0
   for k in range(51):
    a=None;reward=None;touch=[False,False];gr=False
    if k:
     now=time.perf_counter()
     if pol=='X':a=np.array(replay[k-1]['a'])
     elif pol=='U':a=rng.uniform(-1,1,5)
     elif pol=='O':
      if reach:
       d=(o['desired_goal']-o['achieved_goal'])/.01
       if np.linalg.norm(d)<1.5:d.fill(0)
       a=np.r_[.3*d/max(1,np.abs(d).max()),0,0]
      else:a=env.oracle(o) if win else u.get_oracle_action(o)
     else:
      v=np.clip((np.r_[o['observation'],o['desired_goal']]-w['mean'])/w['std'],-w['limit'],w['limit']).astype(np.float32)
      for j in '0246':
       v=w['weight'+j]@v+w['bias'+j]
       if j!='6':v=np.maximum(v,0)
      a=np.tanh(v)
     lat+=time.perf_counter()-now
     now=time.perf_counter()
     o,reward,*done,info=env.step(a.copy())
     elapsed+=time.perf_counter()-now
     assert done[-1]==(k==50)
    if win:
     q=env.robot.get_dof_positions()[0].copy()
     obj=env.needle.get_transforms()[0].copy()
     if k and not reach:
      touch=env.touches();gr=env.grasp.exists
    else:
     robot=u.psm1.body
     q=[pb.getJointState(robot,j)[0] for j in range(pb.getNumJoints(robot))]
     pos,rot=pb.getBasePositionAndOrientation(u.obj_id)
     obj=[*(np.array(pos)/5),*rot]
     if not reach:
      touch=[bool(pb.getContactPoints(robot,u.obj_id,linkIndexA=j)) for j in [6,7]]
      gr=u._contact_constraint is not None
    if k==0 and not win:
     c.update(q_bullet=q,settled_m=obj)
     if path.exists():assert np.allclose(np.asarray(o['desired_goal'])/5,c['goal_m'])
     else:save(path,c)
    rows.append(dict(k=k,a=a,q=q,obj=obj,touch=touch,gr=gr,r=reward,err=200*np.linalg.norm(o['achieved_goal']-o['desired_goal']),**o))
   if win and not reach:env.clear()
   save(out,dict(id=cid,split=part,platform=plat,policy=pol,start=start,end=time.time(),sha256=hashlib.sha256(actor.read_bytes()).hexdigest() if pol not in 'OU' else None,mem=mem,step_s=elapsed,infer_s=lat,rows=rows))
   print(out,elapsed,flush=True)
 if win or reach:env.close()
 else:ep.close()
import needle_pick,probe_contacts,importlib.util
path=B/'experiment_scripts/friction.py'
spec=importlib.util.spec_from_file_location('friction',path)
friction=importlib.util.module_from_spec(spec)
spec.loader.exec_module(friction)
for ix,mod in enumerate([probe_contacts,friction,probe_contacts]):
 needle_pick.build_scene=mod.build_scene
 for t in 'FP':
  for j,pol in enumerate(['A','X','A']):
   os.environ['SERIES']=str(ix)+'_'+str(j)+'_'
   run(t,2,pol)
app.close()
