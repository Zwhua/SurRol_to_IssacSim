"""Import the actual source PSM into a local Windows USD for comparison."""
import json
import os
from pathlib import Path
import sys

from physics_only import open_app


def main(out):
    app = open_app(["--enable", "isaacsim.asset.importer.urdf"])
    try:
        import omni.kit.commands
        from isaacsim.asset.importer.urdf import _urdf
        from pxr import Usd, UsdGeom, UsdPhysics

        source = Path(os.environ["SURROL_LOCAL_URDF"])
        destination = source.parent / "surrol_psm.usd"
        config = _urdf.ImportConfig()
        config.merge_fixed_joints = False
        config.fix_base = True
        config.distance_scale = 1.0
        success, path = omni.kit.commands.execute(
            "URDFParseAndImportFile", urdf_path=str(source), import_config=config,
            dest_path=str(destination), get_articulation_root=True,
        )
        if not success or not path:
            raise RuntimeError(f"URDF import failed: {success}, {path}")
        stage = Usd.Stage.Open(str(destination))
        joints = [
            dict(name=str(p.GetName()), path=str(p.GetPath()), type=str(p.GetTypeName()))
            for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if p.IsA(UsdPhysics.Joint)
        ]
        collisions = [str(p.GetPath()) for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
                      if p.HasAPI(UsdPhysics.CollisionAPI)]
        rigid_bodies = [str(p.GetPath()) for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
                        if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        print("USD inventory", path, len(joints), len(collisions), len(rigid_bodies), flush=True)
        if not joints or not collisions or not rigid_bodies:
            raise RuntimeError("Imported USD lacks joints, rigid bodies, or collision shapes")
        (out / "urdf_import_summary.json").write_text(json.dumps(
            dict(root=path, meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                 joints=joints, collision_shapes=collisions, rigid_bodies=rigid_bodies), indent=2))
        stage.Export(str(out / "surrol_psm_flattened.usdc"))
    finally:
        app.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))



