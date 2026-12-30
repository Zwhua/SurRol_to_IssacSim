"""Native peg task with four independently moving VHACD blocks."""
from pathlib import Path
from org_task import OrgNeedlePick,np,NEEDLE,Rotation,wrap
import xml.etree.ElementTree as ET
A=Path(__file__).resolve().parent/'extra_assets'
def meshes():
 vertices=[];parts=[]
 for line in (A/'block/meshes/block_vhacd.obj').read_text().splitlines():
  w=line.split()
  if not w:continue
  if w[0]=='o':parts.append([])
  if w[0]=='v':vertices.append(tuple(map(float,w[1:4])))
  if w[0]=='f':parts[-1].append([int(x.split('/')[0])-1 for x in w[1:]])
 for faces in parts:
  used=sorted({v for f in faces for v in f})
  idx={v:i for i,v in enumerate(used)}
  yield [vertices[i] for i in used],list(map(len,faces)),[idx[v] for f in faces for v in f]
class Peg(OrgNeedlePick):
 placement=True
 def __init__(self):
  super().__init__(lambda x:None)
  from pxr import UsdPhysics,UsdGeom,UsdShade,PhysxSchema,Gf
  stage=self.stage;prim=stage.GetPrimAtPath(NEEDLE)
  for child in list(prim.GetChildren()):stage.RemovePrim(child.GetPath())
  stage.RemovePrim('/World/Tray')
  mat=UsdShade.Material.Get(stage,'/World/Materials/NeedleTray')
  def collider(p):
   UsdPhysics.CollisionAPI.Apply(p)
   UsdShade.MaterialBindingAPI.Apply(p).Bind(mat,materialPurpose='physics')
   api=PhysxSchema.PhysxCollisionAPI.Apply(p);api.CreateContactOffsetAttr(.0004);api.CreateRestOffsetAttr(0.)
  origin=np.array([.55,0,.6861])
  base=UsdGeom.Cube.Define(stage,'/World/Board');base.CreateSizeAttr(1.)
  base.AddTranslateOp().Set(Gf.Vec3d(*origin));base.AddScaleOp().Set(Gf.Vec3d(.103,.154,.022));collider(base.GetPrim())
  tree=ET.fromstring((A/'peg_board/peg_board_org.urdf').read_text().split('?>')[-1])
  self.pegs=np.array([origin+np.fromstring(q.find('origin').attrib['xyz'],sep=' ') for q in tree.findall('joint')])
  assert len(self.pegs)==12
  for i,xyz in enumerate(self.pegs):
   peg=UsdGeom.Cylinder.Define(stage,'/World/Peg%d'%i)
   peg.CreateAxisAttr('Z');peg.CreateHeightAttr(.028);peg.CreateRadiusAttr(.001)
   peg.AddTranslateOp().Set(Gf.Vec3d(*xyz));collider(peg.GetPrim())
  parts=list(meshes())
  self.paths=[NEEDLE]+['/World/Other%d'%i for i in range(3)]
  for j,path in enumerate(self.paths):
   if j:
    block=UsdGeom.Xform.Define(stage,path);block.AddTranslateOp().Set(Gf.Vec3d(.51+.02*j,0,.760))
    prim=block.GetPrim();UsdPhysics.RigidBodyAPI.Apply(prim)
   mass=UsdPhysics.MassAPI.Apply(prim);mass.CreateMassAttr(.01)
   mass.CreateCenterOfMassAttr(Gf.Vec3f(0));mass.CreateDiagonalInertiaAttr(Gf.Vec3f(5e-7))
   for i,(v,n,ind) in enumerate(parts):
    m=UsdGeom.Mesh.Define(stage,path+'/Hull%d'%i)
    m.CreatePointsAttr([Gf.Vec3f(*xyz) for xyz in v])
    m.CreateFaceVertexCountsAttr(n);m.CreateFaceVertexIndicesAttr(ind)
    collider(m.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
 def observe(self):
  o=super().observe();x=o['observation'];p=self.needle.get_transforms()[0]
  x[7:10]=p[:3]*5;x[10:13]=x[7:10]-x[:3];o['achieved_goal']=x[7:10].copy()
  return o
 def needle_state(self):
  p=self.needle.get_transforms()[0].copy();r=Rotation.from_quat(p[3:])
  return p,p[:3]+r.apply([.0025,.004330,0]),(r*Rotation.from_euler('z',-2.094395)).as_euler('xyz')
 @staticmethod
 def compute_reward(a,g,info=None):
  d=a-g
  return ((np.linalg.norm(d[...,:2],axis=-1)<.025)&(np.abs(d[...,2])<.02)).astype(np.float32)-1
 def reset(self,*,seed=None,options=None):
  r=np.random.RandomState(seed);idx=np.arange(12);r.shuffle(idx[:6]);r.shuffle(idx[6:])
  poses=[np.r_[self.pegs[j]+[0,0,.006],Rotation.from_euler('z',(r.rand()-.5)*np.pi/3).as_quat()] for j in idx[6:10]]
  order=np.arange(4);r.shuffle(order)
  goal=self.pegs[idx[0]]
  super().reset(seed=seed,options=dict(layout=dict(layout_id=str(seed),goal_m=goal,source_pose_unsettled_m=poses[order[0]])))
  from needle_pick import INITIAL_ORIENTATION
  for _ in range(28):
   self.servo(np.array([.5,.05,.7552]),INITIAL_ORIENTATION,0);self.advance(24)
  for j,path in enumerate(self.paths):
   b=self.needle if not j else self.view.create_rigid_body_view(path)
   b.set_transforms(poses[order[j]][None].astype(np.float32),self.ix);b.set_velocities(np.zeros((1,6),dtype=np.float32),self.ix)
  self.advance(60)
  pose,m,angles=self.needle_state();self.marker_initial=m.copy()
  yaw=angles[2];now=Rotation.from_quat(self.eef_pose()[3:]).as_euler('xyz')[2]
  if abs(wrap(yaw+np.pi-now))<abs(wrap(yaw-now)):yaw=wrap(yaw+np.pi)
  self.waypoints=[np.r_[m+[0,0,h],yaw,j] for h,j in ((.045,.5),(.0132,.5),(.0132,-.5),(.045,-.5))]
  place=m+goal-self.pegs[idx[6+order[0]]];place[2]=m[2]+.045
  self.waypoints.extend([np.r_[place,yaw,j] for j in [-.5,.5]])
  return self.observe(),dict(peg=int(idx[0]),source=int(idx[6+order[0]]))
 def oracle(self,o):
  x=o['observation']
  for i,w in enumerate(self.waypoints):
   if w is None:continue
   d=(w[:3]-x[:3]/5)/.01;d=d/max(1,abs(d).max())
   yaw=np.clip(w[3]-x[5],-.4,.4)
   if np.linalg.norm(d)<.2 and abs(yaw)<np.deg2rad(2):self.waypoints[i]=None
   return np.r_[d*.7,yaw,w[4]]
  return np.zeros(5)

