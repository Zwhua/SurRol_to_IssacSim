from native_env import *
app=open_app()
try:
 from peg import Peg
 env=Peg()
 try:
  out=D/'extension'/'peg';out.mkdir(parents=True,exist_ok=True)
  for s in range(840001,840006):
   o,info=env.reset(seed=s);xx=[o['observation']];aa=[];rr=[];cc=[];ag=[o['achieved_goal']]
   for t in range(50):
    a=env.oracle(o);o,r,term,end,q=env.step(a)
    assert not term and end==(t==49)
    xx.append(o['observation']);aa.append(a);rr.append(r);ag.append(o['achieved_goal'])
    cc.append([q['left_contact'],q['right_contact'],q['grasp_constraint_exists'],q['lift_m']*1000])
   np.savez_compressed(out/('%d.npz'%s),x=xx,a=aa,r=rr,contact=cc,ag=ag,goal=o['desired_goal'])
   print('peg',s,info,sum(rr),np.sum(np.array(cc),0),ag[-1]/5,o['desired_goal']/5,flush=True)
 finally:env.close()
finally:app.close()
