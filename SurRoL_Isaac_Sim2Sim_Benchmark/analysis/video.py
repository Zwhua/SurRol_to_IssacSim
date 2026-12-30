from results import *
import pybullet as pb, subprocess
from PIL import Image, ImageFont,ImageDraw
pb.connect(pb.DIRECT)
assets='../毕业设计/SurRoL_code/Benchmark/state_based/surrol/assets/'
def robot(file,pos,yaw=0):return pb.loadURDF(assets+file+'.urdf',pos,pb.getQuaternionFromEuler([0,0,yaw]),useFixedBase=True)
arm=robot('psm/psm',[.05,.24,.8524],np.deg2rad(-110))
tray=robot('tray/tray_pad',[.55,0,.6751])
pin=robot('needle/needle_40mm',[.55,0,.6872])
for j in [-1,0,1]:pb.changeVisualShape(pin,j,rgbaColor=[.94,.24,.05,1])
for j in [6,7]:pb.changeVisualShape(arm,j,rgbaColor=[.14,.38,.59,1])
goal=pb.createMultiBody(baseVisualShapeIndex=pb.createVisualShape(pb.GEOM_SPHERE,radius=.002,rgbaColor=[.05,.7,.3,1]))
V=pb.computeViewMatrix([.608,-.145,.822],[.54,0,.707],[0,0,1])
proj=pb.computeProjectionMatrixFOV(42,640/462,.01,2)
names=load('../Isaac-Surgical-Research/runs/local/source-control-05/source_control.json')['names']
def frame(x,isaac):
 q=x['q'][:]
 if not isaac:q[2]/=5
 for j in range(16):
  key=pb.getJointInfo(arm,j)[1].decode()
  if key in names:pb.resetJointState(arm,j,q[names.index(key)] if isaac else q[j])
 obj=x['obj'];p=np.array(obj[:3])
 if isaac:p+=Rot.from_quat(obj[3:]).apply([-.0127,0,0])
 pb.resetBasePositionAndOrientation(pin,p,obj[3:])
 pb.resetBasePositionAndOrientation(goal,np.array(x['desired_goal'])/5,[0,0,0,1])
 diff=np.linalg.norm(np.array(pb.getLinkState(arm,5)[4])-np.array(x['observation'][:3])/5)
 errors.append(diff)
 return Image.fromarray(np.array(pb.getCameraImage(640,462,V,proj,renderer=pb.ER_TINY_RENDERER)[2],dtype=np.uint8)[:,:,:3])
font=lambda n:ImageFont.truetype('/mnt/c/Windows/Fonts/arial.ttf',n)
h,b,f=map(font,[29,23,19])
def video(cid,name,tags=['BA','IA']):
 series=[read(cid,k) for k in tags]
 path='videos/'+name+'_'+cid+'.mp4'
 proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1280x720','-pix_fmt','rgb24','-r','5','-i','-','-threads','2','-pix_fmt','yuv420p','-c:v','libx264','-crf','16',path],stdin=subprocess.PIPE)
 for k in range(51):
  pic=Image.new('RGB',(1280,720),'#102634');draw=ImageDraw.Draw(pic)
  draw.text((25,18),labels[cid[0]]+'    /    '+cid+'    /    Step %02d of 50'%k,font=h,fill='white')
  draw.text((25,655),'Recorded states  /  shared offline URDF renderer  /  5 Hz     Green: goal     Orange: needle',font=f,fill='white')
  for j,(r,tag) in enumerate(zip(series,tags)):
   x=r[k];left=640*j
   title=('PyBullet' if tag[0]=='B' else 'Isaac Sim')+'    '+('M1 supervised' if tag=='IM' else 'Frozen '+dict(R='71254',F='72411',P='73501')[cid[0]])
   draw.text((left+25,69),title,font=b,fill=['#81ccff','#ffb876'][j])
   pic.paste(frame(x,tag[0]=='I'),(left,110))
   stage='Reach' if cid[0]=='R' else ('Transport' if x['gr'] else 'Contact' if any(x['touch']) else 'Close' if k and x['a'][4]<0 else 'Approach')
   status='Success' if metrics(r,cid[0])['success'] else 'Failure'
   draw.text((left+25,596),'%s    %.2f mm    Final: %s'%(stage,x['err'],status),font=b,fill='white')
  proc.stdin.write(pic.tobytes())
  if k==9:pic.save('videos/'+name+'.png')
 proc.stdin.close();assert proc.wait()==0
 print(path,max(errors),flush=True)
errors=[]
for t in ([] if __import__('sys').argv[1:] else 'RFP'):
 for hit in [1,0]:
  found=next((p['case'] for p in pairs if p['case'].startswith(t) and p['B']==1 and p['I']==hit),None)
  if found:video(found,t+str(hit))
for p in recovery:
 if p['case'][0]=='P' and p['adapt'] and not p['base']:
  video(p['case'],'recovery',['IA','IM']);break
P('videos/verification'+('M' if __import__('sys').argv[1:] else '')+'.txt').write_text('Max FK deviation in m '+str(max(errors)))

