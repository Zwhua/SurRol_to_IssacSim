from native_env import D,np,sys,json,open_app,step
def create(task):
 if task=='reach':
  from needle_reach import NeedleReach
  return NeedleReach()
 if task=='fixed':
  from needle_pick import NeedlePick
  return NeedlePick(lambda x:None)
 if task=='random':
  from org_task import OrgNeedlePick
  return OrgNeedlePick(lambda x:None)
 if task=='gauze':
  from gauze import Gauze
  return Gauze()
 if task=='peg':
  from peg import Peg
  return Peg()
 raise ValueError(task)
def transition(env,a):
 if not getattr(env,'placement',False):return step(env,a)
 o,r,term,end,q=env.step(a)
 delta=(o['achieved_goal']-o['desired_goal'])/5
 assert not term and r==int(np.linalg.norm(delta[:2])<.005 and abs(delta[2])<.004)-1
 c=[q['left_contact'],q['right_contact'],q['grasp_constraint_exists'],q['lift_m']*1000,q['stable_step']]
 return o,r,end,c
def collect(task,start):
 env=create(task)
 f=D/'demo'/'I'/task;f.mkdir(exist_ok=True,parents=True)
 ok=[]
 try:
  for seed in range(start,start+150):
   o,_=env.reset(seed=seed);xx=[o['observation']];aa=[];rr=[];cc=[];ag=[o['achieved_goal']]
   for t in range(50):
    a=env.oracle(o);o,r,end,c=transition(env,a)
    assert end==(t==49)
    xx.append(o['observation']);aa.append(a);rr.append(r);cc.append(c);ag.append(o['achieved_goal'])
   c=np.array(cc);a=np.array(aa)
   stable=(np.array(rr)==0)&c[:,:2].any(1)&(c[:,2]>0)&(a[:,4]<0)
   assert np.array_equal(stable,c[:,4])
   full=bool(stable[-5:].all() and max(c[:,3])>5)
   if task=='peg':full=bool(rr[-1]==0 and c[:,2].any() and not c[-1,2] and max(c[:,3])>5)
   np.savez_compressed(f/('%d.npz'%seed),x=xx,a=a,r=rr,contact=c,goal=o['desired_goal'],ag=ag,full=full)
   if full:ok.append(seed)
   print(task,seed,full,len(ok),flush=True)
   if len(ok)==30:break
  assert len(ok)==30
  (f/'accepted.json').write_text(json.dumps(ok))
 finally:env.close()
if __name__=='__main__':
 app=open_app()
 try:collect(sys.argv[1],int(sys.argv[2]))
 finally:app.close()

