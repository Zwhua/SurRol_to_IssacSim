"""Bounded D3D12 render-only diagnostic in a separate Kit process."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from isaacsim import SimulationApp

out=Path(sys.argv[1])
del sys.argv[1:]
clock=perf_counter()
app=SimulationApp(dict(headless=True,width=320,height=240,multi_gpu=False,limit_cpu_threads=4,
    anti_aliasing=0,denoiser=False,fast_shutdown=False,extra_args=["--/app/vulkan=false"]),
    experience=str(Path(os.environ["EXP_PATH"])/"isaacsim.exp.base.python.kit"))
try:
    import numpy as np
    import omni.replicator.core as rep
    from PIL import Image
    print("LP1 render application ready",flush=True)
    with rep.new_layer():
        rep.create.cube(position=(0,0,0),scale=0.5)
        rep.create.light(light_type="dome",intensity=900)
        camera=rep.create.camera(position=(2,2,1.1),look_at=(0,0,0))
        product=rep.create.render_product(camera,(320,240))
        rgb=rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product])
        rep.orchestrator.step(rt_subframes=4,delta_time=0,pause_timeline=True)
        data=np.asarray(rgb.get_data())
        if data.shape[:2]!=(240,320) or np.ptp(data[:,:,:3])==0:
            raise RuntimeError(f"Invalid render: {data.shape}")
        Image.fromarray(data[:,:,:3]).save(out/"minimal_scene.png")
        (out/"render.json").write_text(json.dumps(dict(api="D3D12",size=[320,240],
            wall_s=perf_counter()-clock,spatial_std=float(data[:,:,:3].std())),indent=2))
finally:
    app.close()

