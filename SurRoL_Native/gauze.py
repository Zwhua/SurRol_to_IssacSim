"""GauzeRetrieveRL-v0 using the state_based PsmEnv defaults and URDF box geometry."""
from org_task import OrgNeedlePick,OrgGrasp,NEEDLE,Rotation,np,JOINT,ROBOT,EEF
class GauzeJoint(OrgGrasp):
 def after(self,touches,frame,eef,pose):
  if not self.activated:return
  if self.exists:
   if not any(touches):self.release('no contact',frame)
   return
  if pose[2]-self.start_z<=.0025:return
  self.attach(touches,frame,eef,pose)
 def attach(self,touches,frame,eef,needle):
        from pxr import Gf, UsdPhysics
        inv=Rotation.from_quat(eef[3:]).inv()
        pos=inv.apply(needle[:3]-eef[:3])
        rot=(inv*Rotation.from_quat(needle[3:])).as_quat()
        joint=UsdPhysics.FixedJoint.Define(self.stage, JOINT)
        joint.CreateBody0Rel().SetTargets([f"{ROBOT}/{EEF}"])
        joint.CreateBody1Rel().SetTargets([NEEDLE])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*pos))
        joint.CreateLocalRot0Attr(Gf.Quatf(float(rot[3]),Gf.Vec3f(*rot[:3])))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateCollisionEnabledAttr(True)
        joint.CreateExcludeFromArticulationAttr(True)
        self.exists=True
        self.report(dict(event="joint_authored",frame=frame,touches=touches,needle=NEEDLE,
                         local_pos_m=pos.tolist(),local_quaternion=rot.tolist(),break_force="USD default infinity"))


class Gauze(OrgNeedlePick):
 def __init__(self):
  super().__init__(lambda x:None)
  from pxr import UsdPhysics,UsdGeom,UsdShade,PhysxSchema,Gf
  stage=self.stage
  self.grasp=GauzeJoint(stage,self.report)
  prim=stage.GetPrimAtPath(NEEDLE)
  for child in list(prim.GetChildren()):stage.RemovePrim(child.GetPath())
  stage.RemovePrim('/World/Tray')
  mass=UsdPhysics.MassAPI.Apply(prim)
  mass.CreateMassAttr(.05)
  mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
  mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(.05*x/12) for x in (13e-6,25e-6,20e-6)]))
  mat=UsdShade.Material.Get(stage,'/World/Materials/NeedleTray')
  def box(path,xyz,dim):
   p=UsdGeom.Cube.Define(stage,path);p.CreateSizeAttr(1.)
   p.AddTranslateOp().Set(Gf.Vec3d(*xyz));p.AddScaleOp().Set(Gf.Vec3d(*dim))
   UsdPhysics.CollisionAPI.Apply(p.GetPrim())
   UsdShade.MaterialBindingAPI.Apply(p.GetPrim()).Bind(mat,materialPurpose='physics')
   api=PhysxSchema.PhysxCollisionAPI.Apply(p.GetPrim());api.CreateContactOffsetAttr(.0005);api.CreateRestOffsetAttr(0.)
  box(NEEDLE+'/Gauze',(0,0,0),(.004,.002,.003))
  UsdGeom.Xform.Define(stage,'/World/Tray')
  box('/World/Tray/Base',(.55,0,.678281),(.120,.196,.000362))
  for j,sign in enumerate([-1,1]):
   box('/World/Tray/X%d'%j,(.55+sign*.058,0,.6891),(.003,.196,.022))
   box('/World/Tray/Y%d'%j,(.55,sign*.095,.6891),(.120,.003,.022))
 def needle_state(self):
  p=self.needle.get_transforms()[0].copy()
  return p,p[:3],Rotation.from_quat(p[3:]).as_euler('xyz')
 def observe(self):
  o=super().observe();x=o['observation']
  x[7:10]=x[13:16];x[10:13]=x[7:10]-x[:3]
  return o
 def reset(self,*,seed=None,options=None):
  r=np.random.RandomState(seed);xy=np.array([.55,0])+(r.rand(2)-.5)*.02
  g=[.55+.02*r.randn(),.02*r.randn(),.7252]
  o,info=super().reset(seed=seed,options={'layout':dict(layout_id=str(seed),goal_m=g,source_pose_unsettled_m=[*xy,.6872,0,0,0,1])})
  self.grasp.start_z=self.marker_initial[2]
  self.waypoints=[np.r_[self.marker_initial+[0,0,h],0,j] for h,j in ((.0145,.5),(.0095,.5),(.0095,-.5),(.0145,-.5))]
  self.waypoints.append(np.r_[self.goal+[0,0,.0102],0,-.5])
  return o,info
 def step(self,action):
  a=np.array(action,copy=True);a[3]=0
  return super().step(a)
 def oracle(self,obs):
  for i,wp in enumerate(self.waypoints):
   if wp is None:continue
   d=(wp[:3]-obs['observation'][:3]/5)/.01
   d=d/max(1,abs(d).max())
   if np.linalg.norm(d)<.01:self.waypoints[i]=None
   return np.r_[d*.6,0.,wp[4]]
  return np.array([0.,0.,0.,0.,-.5])


