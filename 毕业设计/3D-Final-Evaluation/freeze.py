from pathlib import Path
import json
from common import digest,dump,torch

b=Path('../3B-RandomLayout-DDPGBC')
c=Path('../3C-RandomLayout-Extension')
def read(p):return json.loads(Path(p).read_text())
for base in (b,c):
    for key,h in read(base/'configs/locked_sha256.json').items():
        assert digest(base/key)==h,key
sealed=read(b/'configs/sealed_final_layouts.json')
dev=read(c/'configs/development_layouts.json')
seeds=list(range(730001,730101))
assert list(map(int,sealed))==seeds
signatures={key:{x['signature'] for x in group.values()} for key,group in dict(**dev,sealed=sealed).items()}
assert len(signatures['sealed'])==100 and len(signatures['train'])==600 and len(signatures['validation'])==30
assert all(signatures['sealed'].isdisjoint(v) for k,v in signatures.items() if k!='sealed')
assert read(c/'evaluation/results.json')['best']==30000
models={}
for key,base,step in [('initial',b,0),('trained',c,30000)]:
    path=base/f'checkpoints/seed_73501/step_{step:06d}.pt'
    ck=torch.load(str(path),map_location='cpu',weights_only=True)
    assert ck['environment_steps']==step
    for n in ck['normalizers'].values():
        assert torch.isfinite(n['mean']).all() and (torch.isfinite(n['std']) & (n['std']>0)).all()
    models[key]=dict(path=str(path),sha256=digest(path),step=step,normalizers={k:{a:v.tolist() for a,v in n.items()} for k,n in ck['normalizers'].items()})
assert models['trained']['sha256']==read(c/'evaluation/checkpoint_states.json')['30000']['inference_sha256']
source_files=['EXPERIMENT_PROTOCOL.md','freeze.py','run.py','org_adapter.py','env.sh',
              str(b/'configs/locked_sha256.json'),str(c/'configs/locked_sha256.json'),
              str(b/'configs/sealed_final_layouts.json'),str(c/'configs/development_layouts.json'),
              str(c/'evaluation/results.json'),'../2-NeedlePick/evaluate_pick.py','../2-NeedlePick/instrument.py']
dump(Path('TEST_LAYOUT_MANIFEST.json'),dict(seeds=seeds,layouts=sealed,unique_layouts=100,
     disjoint_from={k:len(v) for k,v in signatures.items() if k!='sealed'},
     original_sha256=digest(b/'configs/sealed_final_layouts.json')))
cfg=read(c/'configs/protocol.json')
dump(Path('MODEL_FREEZE_MANIFEST.json'),dict(models=models,environment=cfg['env'],config=cfg,
    policies=['random','oracle','initial','trained'],random_offset=700000,horizon=50,
    layout_manifest_sha256=digest(Path('TEST_LAYOUT_MANIFEST.json')),
    sources={p:digest(Path(p)) for p in source_files}))
