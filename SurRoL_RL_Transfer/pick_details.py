import numpy as np
def details(f,x):
 path=f/("%s_%s_%04d_%s.npz"%(x["engine"],x["phase"],int(x["step"])//50,x["layout"]))
 with np.load(path) as z:
  c=z["contact"];ag=z["ag"];a=z["a"];goal=z["goal"]
 d=np.linalg.norm(ag[1:]-goal,axis=1)*200
 touch=c[:,:2]>0;grip=c[:,2]>0
 up=(ag[1:,2]-ag[0,2])*200
 held=(d<5)&grip&touch.any(1)&(a[:,4]<0)
 for key,value in dict(ever=(d<5).any(),hold5=(d[-5:]<5).all(),bilateral=touch.all(1).any(),grasp=grip.any(),lift=up.max()>5,full=held[-5:].all() and up.max()>5).items():
  assert int(x[key])==int(value),(path,key)
 assert abs(float(x['mm'])-d[-1])<1e-5
 stage=('complete' if int(x['full']) else 'no_contact' if not touch.any() else 'no_constraint' if not grip.any() else 'insufficient_lift' if up.max()<=5 else 'constraint_lost' if not grip[-1] else 'off_target' if d[-1]>=5 else 'unstable')
 return dict(touch=int(touch.any()),peak_mm=up.max(),constraint_frames=grip.sum(),failure=stage),ag[0],goal


