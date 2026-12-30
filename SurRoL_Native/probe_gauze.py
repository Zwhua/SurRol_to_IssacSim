from native_env import *
app=open_app()
try:
 from gauze import Gauze
 env=Gauze()
 try:
  out=D/'extension'/'gauze';out.mkdir(parents=True,exist_ok=True)
  for s in range(810001,810011):
   o,_=env.reset(seed=s);xx=[o['observation']];aa=[];rr=[];cc=[]
   for t in range(50):
    a=env.oracle(o);o,r,end,c=step(env,a)
    assert end==(t==49)
    xx.append(o['observation']);aa.append(a);rr.append(r);cc.append(c)
   np.savez_compressed(out/('%d.npz'%s),x=xx,a=aa,r=rr,contact=cc,goal=o['desired_goal'])
   print('gauze',s,sum(rr),np.sum(np.array(cc),0),flush=True)
 finally:env.close()
finally:app.close()
