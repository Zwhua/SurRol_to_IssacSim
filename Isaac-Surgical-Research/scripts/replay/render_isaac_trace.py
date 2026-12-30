"""Render a measured Isaac episode using the original URDF visual assets."""
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as pb
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

project=Path(__file__).resolve().parents[2]
assets=project.parent/"SurRoL_code/Benchmark/state_based/surrol/assets"
out=project/"videos/isaac-replay"
out.mkdir(exist_ok=True)
key="oracle:org3b-720001"
with (project/"runs/lp4/development/steps.jsonl").open() as f:
    rows=[r for r in map(json.loads,f) if r["key"]==key]
assert [r["step"] for r in rows]==list(range(51)) and all(r["stable_step"] for r in rows[-5:])

def matrix(xyz,rot):
    m=np.eye(4)
    m[:3,:3]=rot.as_matrix()
    m[:3,3]=xyz
    return m

def vector(element, key, fallback):
    return np.fromstring(element.get(key,fallback) if element is not None else fallback,sep=" ")

def nq(joint):
    origin=joint.find("origin")
    return (joint.get("name"),joint.get("type"),matrix(vector(origin,"xyz","0 0 0"),
            Rotation.from_euler("xyz",vector(origin,"rpy","0 0 0"))),
            vector(joint.find("axis"),"xyz","1 0 0"))

chain=[nq(j) for j in ET.parse(assets/"psm/psm.urdf").getroot().findall("joint")[:6]]
base=matrix([.05,.24,.8524],Rotation.from_euler("z",-110,degrees=True))
assert chain[-1][0]=="psm_tool_yaw_joint"
init=dict(zip(rows[0]["reset"]["q_names"],rows[0]["reset"]["q"]))
q=np.array([init[n] for n,_,_,_ in chain])
poses=[]
errors=[]
for row in rows:
    obs=row["observation"]["observation"]
    target=np.array(obs[:3])/5
    rot=Rotation.from_euler("xyz",obs[3:6])
    def error(values):
        result=base
        for (_,kind,origin,axis),a in zip(chain,values):
            motion=matrix(a*axis,Rotation.identity()) if kind=="prismatic" else matrix(
                np.zeros(3),Rotation.from_rotvec(a*axis))
            result=result@origin@motion
        return np.r_[30*(result[:3,3]-target),(rot.inv()*Rotation.from_matrix(result[:3,:3])).as_rotvec()]
    q=least_squares(error,q,max_nfev=45).x
    poses.append(q.copy())
    errors.append(float(np.linalg.norm(error(q)[:3])/30))
assert max(errors)<.001, max(errors)
needles=np.array([rows[0]["reset"]["settled_pose_m"]]+[r["needle_pose"] for r in rows[1:]])
needle_rotation=Slerp(np.arange(51),Rotation.from_quat(needles[:,3:]))
pb.connect(pb.DIRECT)
psm=pb.loadURDF(str(assets/"psm/psm.urdf"),[.05,.24,.8524],pb.getQuaternionFromEuler([0,0,-110*np.pi/180]),
               useFixedBase=True,flags=pb.URDF_MAINTAIN_LINK_ORDER)
needle=pb.loadURDF(str(assets/"needle/needle_40mm.urdf"),useFixedBase=True)
tray=pb.loadURDF(str(assets/"tray/tray_pad.urdf"),[.55,0,.6751],useFixedBase=True)
table=pb.createVisualShape(pb.GEOM_BOX,halfExtents=[1,1,.02],rgbaColor=[.16,.24,.31,1])
pb.createMultiBody(baseVisualShapeIndex=table,basePosition=[.55,0,.65])
local_pos,local_quat=pb.getDynamicsInfo(needle,-1)[3:5]
indices={pb.getJointInfo(psm,i)[1].decode():i for i in range(pb.getNumJoints(psm))}
for i in range(-1,pb.getNumJoints(psm)):
    pb.changeVisualShape(psm,i,rgbaColor=[.39,.47,.54,1] if i<4 else [.65,.74,.80,1])
pb.changeVisualShape(needle,-1,rgbaColor=[.95,.64,.16,1])
goal=np.array(rows[0]["observation"]["desired_goal"])/5
dot=pb.createVisualShape(pb.GEOM_SPHERE,radius=.002,rgbaColor=[.05,.78,.61,.7])
pb.createMultiBody(baseVisualShapeIndex=dot,basePosition=goal)
width,height=960,540
view=pb.computeViewMatrix([.77,.24,.91],[.54,.007,.706],[0,0,1])
proj=pb.computeProjectionMatrixFOV(33,width/height,.015,2)
font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans"
font=ImageFont.truetype(font_path+".ttf",16)
title=ImageFont.truetype(font_path+"-Bold.ttf",23)
small=ImageFont.truetype(font_path+".ttf",13)

def frame(x):
    a=min(int(x),49)
    t=x-a
    interp=lambda first,last:(1-t)*np.asarray(first)+t*np.asarray(last)
    arm=interp(poses[a],poses[a+1])
    state=dict(zip([j[0] for j in chain],arm))
    for n,k in (("back",1),("top",-1),("bottom",-1),("front",1)):
        state[f"psm_pitch_{n}_joint"]=k*arm[1]
    jaw=float(interp(rows[a]["observation"]["observation"][6],rows[a+1]["observation"]["observation"][6]))
    state.update(psm_tool_gripper1_joint=-jaw/2,psm_tool_gripper2_joint=jaw/2)
    for n,value in state.items():
        if n in indices:
            pb.resetJointState(psm,indices[n],float(value))
    xyz=interp(needles[a,:3],needles[a+1,:3])
    xyzw=needle_rotation(x).as_quat()
    com,orient=pb.multiplyTransforms(xyz,xyzw,local_pos,local_quat)
    pb.resetBasePositionAndOrientation(needle,com,orient)
    _,_,pixels,_,_=pb.getCameraImage(width,height,view,proj,renderer=pb.ER_TINY_RENDERER,shadow=1,
                        lightDirection=[-.3,-.45,1],lightAmbientCoeff=.58,lightDiffuseCoeff=.55)
    im=Image.fromarray(np.asarray(pixels,dtype=np.uint8).reshape(height,width,4)[:,:,:3])
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,width,64),fill="#111e2a")
    draw.text((23,10),"ISAAC SIM  /  NEEDLE PICK",font=title,fill="#f4f8fc")
    draw.text((24,40),"Recorded PhysX run  |  Offline 3D replay  |  Layout 720001",font=small,fill="#acc0d0")
    draw.rectangle((0,height-45,width,height),fill="#111e2a")
    r=rows[min(round(x),50)]
    state_label=("Stable hold" if r.get("stable_step") else "Transport" if r.get("ever_lift") else
                 "Grasp" if r.get("grasp_constraint_exists") else "Approach and align")
    draw.text((24,height-31),f"{x/5:04.1f} s  /  10.0 s    {state_label}",font=font,fill="#f4f8fc")
    draw.text((690,height-30),"Gold: needle    Green: goal",font=small,fill="#acc0d0")
    return im

try:
    poster=frame(38)
    poster.save(out/"needlepick-preview.png")
    if "--preview" not in sys.argv:
        path=out/"needlepick-isaac-replay.mp4"
        cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
             "-s",f"{width}x{height}","-r","25","-i","-","-c:v","libx264","-threads","2",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(275):
                proc.stdin.write(frame(min(i/5,50)).tobytes())
            proc.stdin.close()
            assert proc.wait()==0
        (out/"replay-metadata.json").write_text(json.dumps(dict(source="runs/lp4/development/steps.jsonl",
            key=key,pose_source="Isaac PhysX needle pose and measured EEF/jaw; arm joints reconstructed by IK",
            render="Offline original URDF visual assets; no Bullet physics stepping",max_eef_error_m=max(errors)),indent=2))
finally:
    pb.disconnect()
