"""Fingerprint and compose the frozen ORBIT USD. Return 2 for an unresolved closure."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORBIT = "6e47534f7d412e4be523116f250c992a63146883"


def fingerprint(data):
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    return dict(
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        git_blob=blob,
        format_magic=data[:8].decode("ascii", errors="replace"),
    )


def inventory(stage, out):
    from pxr import UsdPhysics

    joints, bodies, roots = [], [], []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(path)
        if prim.IsA(UsdPhysics.Joint):
            fields = {
                a.GetName(): str(a.Get())
                for a in prim.GetAttributes()
                if a.GetName().startswith(("physics:", "drive:", "physxJoint:"))
            }
            j = UsdPhysics.Joint(prim)
            joints.append(
                [
                    path,
                    prim.GetTypeName(),
                    str(j.GetBody0Rel().GetTargets()),
                    str(j.GetBody1Rel().GetTargets()),
                    json.dumps(fields, sort_keys=True),
                ]
            )
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            fields = {
                a.GetName(): str(a.Get())
                for a in prim.GetAttributes()
                if a.GetName().startswith("physics:")
            }
            bodies.append([path, json.dumps(fields, sort_keys=True)])
    for name, header, rows in [
        (
            "joint",
            ["path", "type", "body0", "body1", "authored_or_schema_values"],
            joints,
        ),
        ("rigid_body", ["path", "authored_or_schema_values"], bodies),
    ]:
        with (out / f"usd_static_{name}_inventory.csv").open("x") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    return dict(
        articulation_roots=roots, joint_prims=len(joints), rigid_body_prims=len(bodies)
    )


def verify(path, out):
    from pxr import Usd, UsdUtils, UsdGeom

    expected = next(
        x
        for x in json.loads((ROOT / "evidence/orbit_assets.json").read_text())
        if x["path"].endswith("/psm_col.usd")
    )
    fields = fingerprint(path.read_bytes())
    match = all(expected[k] == v for k, v in fields.items())
    result = dict(
        **fields,
        fingerprint_match=match,
        commit=ORBIT,
        source=expected["url"],
        license="ORBIT repository BSD-3-Clause; external MDL terms separate",
        usd_version=Usd.GetVersion(),
    )
    if match:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(
            str(path.resolve())
        )
        stage = Usd.Stage.Open(str(path.resolve()), Usd.Stage.LoadAll)
        result.update(
            layers=[x.identifier for x in layers],
            assets=assets,
            unresolved=unresolved,
            default_prim=str(stage.GetDefaultPrim().GetPath()),
            meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
            up_axis=UsdGeom.GetStageUpAxis(stage),
            **inventory(stage, out),
        )
        result["authored_asset_values"] = sorted(
            {
                str(a.Get())
                for p in stage.Traverse()
                for a in p.GetAttributes()
                if str(a.GetTypeName()) in ("asset", "asset[]") and a.Get()
            }
        )
        result["closure_complete"] = not unresolved and bool(stage.GetDefaultPrim())
    with (out / "asset-lock.json").open("x") as f:
        json.dump(result, f, indent=2)
    return 0 if result.get("closure_complete") else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(verify(args.asset, args.output))
