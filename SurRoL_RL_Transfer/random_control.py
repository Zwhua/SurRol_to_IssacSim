from pathlib import Path
import numpy as np,json,sys
D=Path(__file__).resolve().parent
out=D/'control'
sys.path.insert(0,str(D/'environments/scripts/local'))
from physics_only import open_app
app=open_app()
try:
 sys.path[:0]=[str(D/'environments/scripts'/x) for x in ('lp1','lp4')]
 from org_task import OrgNeedlePick
 env=OrgNeedlePick(lambda x:None)
 try:
  reports=[]
  layouts=sorted((out/'validation').glob('I_val_0100_*.npz'))
  assert len(layouts)==30
  for path in layouts:
   s=int(path.stem.split('_')[-1])
   with np.load(path) as z:goal=z['goal']/5
   r=np.random.RandomState(s);yaw=(r.rand()-.5)*np.pi
   xy=[.55,0]+(r.rand(2)-.5)*.02
   o,_=env.reset(seed=s,options={'layout':dict(layout_id=str(s),goal_m=goal.tolist(),source_pose_unsettled_m=[*xy,.6872,0,0,np.sin(yaw/2),np.cos(yaw/2)])})
   events=[]
   for t in range(50):
    a=env.oracle(o)
    o,v,term,trunc,q=env.step(a)
    assert not term and trunc==(t==49)
    mm=float(np.linalg.norm(o['achieved_goal']-goal*5)*200)
    assert v==int(mm<5)-1
    contact=bool(q['left_contact'] or q['right_contact'])
    joint=bool(q['grasp_constraint_exists'])
    events.append(dict(action=a.tolist(),distance=mm,reward=v,lift=float(q['lift_m']*1000),contact=contact,joint=joint,stable=bool(mm<5 and a[4]<0 and joint and contact)))
   reports.append(dict(layout=s,full=int(all(x['stable'] for x in events[-5:]) and max(x['lift'] for x in events)>5),events=events))
   (out/'random_oracle.json').write_text(json.dumps(reports,allow_nan=False))
  print('success',sum(x['full'] for x in reports))
 finally:env.close()
finally:app.close()
