"""Measure layout geometry and compare paired source/Isaac development outcomes."""
from collections import Counter
import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from analyze import OUT, ROOT, REPORT, full_step_logs, raw, read, reduce_run, save

def classify(r):
    for key in ("approach","same_object_contact","ever_grasp","ever_lift","is_success"):
        if not r[key]:
            return key
    return "hold5"

def main():
    result={}
    info=read(REPORT/"LP4_LAYOUT_MANIFEST.json",[])
    root=ROOT.parent
    assets=root/"SurRoL_code/Benchmark/state_based/surrol/assets"
    tree=ET.parse(assets/"tray/tray_pad.urdf").getroot()
    offsets={j.find("child").get("link"):np.fromstring(j.find("origin").get("xyz"),sep=" ") for j in tree.findall("joint")}
    floor=[]
    for link in tree.findall("link"):
        c=link.find("collision")
        xyz=np.fromstring(c.find("origin").get("xyz"),sep=" ")+offsets.get(link.get("name"),0)+[.55,0,.6751]
        half=np.fromstring(c.find("geometry/box").get("size"),sep=" ")/2
        if half[0]>.025 and half[1]>.025 and np.allclose(np.fromstring(c.find("origin").get("rpy"),sep=" "),0):
            floor.append((xyz,half,link.get("name")))
    vertices=np.asarray([[float(x) for x in line.split()[1:4]] for line in (
        assets/"needle/meshes/needle_40mm_vhacd.obj").read_text().splitlines() if line.startswith("v ")])
    clearance=[]
    for r in info:
        target=r["isaac_reset"]
        if not target:
            continue
        pose=target["settled_pose_m"]
        v=Rotation.from_quat(pose[3:]).apply(vertices)+pose[:3]
        support=[(name,float(v[np.all(abs(v[:,:2]-center[:2])<=half[:2],axis=1),2].min()-center[2]-half[2]))
            for center,half,name in floor if np.any(np.all(abs(v[:,:2]-center[:2])<=half[:2],axis=1))]
        clearance.append(dict(layout=r["layout_id"],gap_m_by_support=dict(support)))
    result["settling_geometry"]=clearance
    ref=root/"3C-RandomLayout-Extension/evaluation/seed_73501_030000.json"
    history={r["seed"]:r for r in read(ref)["rows"]}
    historical=[]
    for r in reduce_run("policies")[0]:
        if r["policy"]!="historical_trained":
            continue
        old=history[r["seed"]]
        manifest=next(x for x in info if x["seed"]==r["seed"])
        assert old["layout"]["signature"]==manifest["source_settled_observation"]["signature"]
        historical.append(dict(seed=r["seed"],category=r["category"],
            bullet_full=old["stages"]["stable"],isaac_full=r["full"],bullet_final_mm=old["final_mm"],
            isaac_final_mm=r["final_mm"],bullet_first=old["first"],
            isaac_first=dict(grasp=r["first_grasp"],goal=r["first_goal"]),
            isaac_first_missing=None if r["full"] else classify(r), 
            initial_marker_error_mm=1000*manifest["isaac_marker_error_vs_source_m"]))
    result["historical_matched_development"]={"rows":historical,
        "paired_counts":dict(Counter(f"{int(r['bullet_full'])}_to_{int(r['isaac_full'])}" for r in historical))}
    oracle=[]
    for r in raw(OUT/"development/episodes.jsonl"):
        if r["policy"]!="oracle" or r["full"]:
            continue
        key=f"oracle:{r['layout']}"
        telemetry=[s for s in raw(OUT/"development/steps.jsonl") if s["key"]==key and s["step"]>0]
        ctx=[s for s in telemetry if s["same_object_contact"] or s["grasp_activated"]][:5]
        oracle.append(dict(seed=r["seed"],failure=classify(r),rows=[
            {k:s[k] for k in ("step","frame","left_contact","right_contact","grasp_activated",
                "grasp_constraint_exists","yaw_error_deg","lift_m")} for s in ctx]))
    result["oracle_failures"]=oracle
    stage_diagnostics={}
    for run in ("development","policies","bc-evaluation","correction-evaluation"):
        trajectories=full_step_logs(run)
        for name,rows in trajectories.items():
            policy,layout=name.split(":",1)
            end=rows[1:]
            close=next((r for r in end if r["jaw_closed"]),None)
            aligned=next((r for r in end if r["aligned"]),None)
            both=next((r for r in end if r["same_object_contact"]),None)
            group=stage_diagnostics.setdefault(policy,[])
            group.append(dict(layout=layout,first_close=close["step"] if close else None,
                first_close_error_mm=1000*close["grasp_error_m"] if close else None,
                first_alignment=aligned["step"] if aligned else None,first_bilateral=both["step"] if both else None,
                closed_without_alignment=sum(r["jaw_closed"] and not r["aligned"] for r in end)))
    result["phase_diagnostics"]=stage_diagnostics
    fingers=[f"/World/Mount/PSM/psm_tool_gripper{i}_link" for i in (1,2)]
    other_examples=[]
    for name in ("development","pilot","policies","mechanism","mechanism-loss","demonstrations",
                 "bc-evaluation","correction","correction-evaluation","mechanism-other"):
        for key, episode in full_step_logs(name).items():
            for row in episode[1:]:
                if not row["jaw_closed"] or row["same_object_contact"]:
                    continue
                contacts=[set() for _ in fingers]
                for pair in row["contact_pairs"]:
                    for i,finger in enumerate(fingers):
                        if finger in pair["actors"]:
                            contacts[i].update(p for p in pair["actors"] if p!=finger)
                shared=(contacts[0]&contacts[1])-set(fingers)-{"/World/Needle"}
                if shared and not row["grasp_constraint_exists"]:
                    other_examples.append(dict(run=name,key=key,step=row["step"],other_bodies=sorted(shared)))
    result["physical_wrong_body_negatives"]=other_examples
    save(OUT/"extended-evidence.json",result)

if __name__=="__main__":
    main()
