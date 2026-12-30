"""Source-order grasp lifecycle for LP1's physical validation fixture."""
import numpy as np
from scipy.spatial.transform import Rotation

JOINT_PATH = "/World/LP1NeedleGrasp"


def crosses_lift_threshold(lift_m):
    return lift_m > 0.005


class Grasp:
    def __init__(self, stage, needle, parent, emit):
        self.stage = stage
        self.needle = needle
        self.parent = parent
        self.emit = emit
        self.activated = False
        self.closed = False
        self.exists = False

    def start_step(self, closed, both, frame):
        self.closed = closed
        if not closed:
            self.release("open", frame)
        elif not self.activated and both:
            self.activated = True
            self.emit(dict(event="activate", frame=frame, closed=closed))

    def finish_step(self, frame, lift, eef, needle, touches):
        if not self.activated:
            return
        if self.exists:
            if not any(touches):
                self.release("lost_both_contacts", frame)
            return
        if not crosses_lift_threshold(lift):
            return
        from pxr import Gf, UsdPhysics
        q = Rotation.from_quat(eef[3:]).inv()
        xyz = q.apply(needle[:3] - eef[:3])
        rot = (q * Rotation.from_quat(needle[3:])).as_quat()
        joint = UsdPhysics.FixedJoint.Define(self.stage, JOINT_PATH)
        joint.CreateBody0Rel().SetTargets([self.parent])
        joint.CreateBody1Rel().SetTargets([self.needle])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*xyz))
        joint.CreateLocalRot0Attr(Gf.Quatf(float(rot[3]), Gf.Vec3f(*rot[:3])))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateCollisionEnabledAttr(True)
        joint.CreateExcludeFromArticulationAttr(True)
        self.exists = True
        self.emit(dict(event="joint_authored", frame=frame, first_eligible_frame=frame+1,
                       lift_m=lift, joint=JOINT_PATH, touches=touches,
                       parent_local_xyz_m=xyz.tolist(), parent_local_quat_xyzw=rot.tolist(),
                       break_force="USD default infinity", break_torque="USD default infinity"))

    def release(self, reason, frame):
        if self.exists:
            if not self.stage.RemovePrim(JOINT_PATH):
                raise RuntimeError("Unable to remove grasp joint")
            self.emit(dict(event="joint_removed", reason=reason, frame=frame, joint=JOINT_PATH))
        self.exists = False
        self.activated = False


def check_boundary():
    for _ in range(3):
        assert not crosses_lift_threshold(0.00499)
        assert not crosses_lift_threshold(0.005)
        assert crosses_lift_threshold(0.00501)

