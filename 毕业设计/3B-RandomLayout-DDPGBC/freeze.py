"""Record the locked code, assets, layouts and collected dataset."""
from pathlib import Path
import json
import platform
from pkg_resources import get_distribution

from common import digest,dump,torch,bullet

old=json.loads(Path('../2D-Checkpoint/configs/locked_sha256.json').read_text())
tracked={k:h for k,h in old.items()
         if k.startswith(('../SurRoL_code/','../1A/','../1B/','../1B-HER/','../2-NeedlePick/','../2C-NeedlePick-Demo/'))
         and Path(k).exists()}
for name,h in tracked.items():
    assert digest(Path(name))==h,name
local=['train_org.py','prepare.py','org_adapter.py','evaluate_org.py','freeze.py','run.sh','env.sh',
       'configs/protocol.json','configs/development_layouts.json','configs/sealed_final_layouts.json',
       'demonstrations/manifest.json','EXPERIMENT_PROTOCOL.md']
manifest=json.loads(Path('demonstrations/manifest.json').read_text())
assert manifest['full_success']==manifest['unique_layouts']==30
assert all(digest(Path(k))==h for k,h in manifest['files'].items())
runtime=Path('configs/runtime.json')
dump(runtime,dict(python=platform.python_version(),platform=platform.platform(),
                  torch=torch.__version__,bullet_api=bullet.getAPIVersion(),
                  packages={k:get_distribution(k).version for k in ('gym','numpy','pybullet','matplotlib')}))
local.append(str(runtime))
dump(Path('configs/locked_sha256.json'),{**tracked,**manifest['files'],**{k:digest(Path(k)) for k in local}})
