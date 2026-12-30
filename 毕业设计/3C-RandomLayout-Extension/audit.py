"""Check why full training resume is unavailable and prepare the new layout split."""
from pathlib import Path
import json
from common import digest,dump,initialize,torch
from org_adapter import Episodes
from instrument import layout

OLD=Path('../3B-RandomLayout-DDPGBC')
cfg=json.loads(Path('configs/protocol.json').read_text())
prior=json.loads((OLD/'configs/protocol.json').read_text())
assert {k:v for k,v in cfg.items() if k not in ('stage','train_budget')}=={k:v for k,v in prior.items() if k not in ('stage','train_budget')}
assert cfg['train_budget']==30000
for name,h in json.loads((OLD/'configs/locked_sha256.json').read_text()).items():
    assert digest(OLD/name)==h,name
model=OLD/'checkpoints/seed_73501/step_020000.pt'
ckpt=torch.load(str(model),map_location='cpu',weights_only=True)
assert ckpt['environment_steps']==20000 and ckpt['optimizer_updates']==15200
assert len(ckpt['model']) and {'observation','goal'}==set(ckpt['normalizers'])
assert not {'actor_optimizer','critic_optimizer','random_state','training_state'} & set(ckpt)
dump(Path('evaluation/resume_audit.json'),dict(archive_keys=sorted(ckpt),
    model_groups=sorted({k.split('.')[0] for k in ckpt['model']}),
    normalizer_fields={k:sorted(v) for k,v in ckpt['normalizers'].items()},
    checkpoint_sha256=digest(model),actual_steps=ckpt['environment_steps'],
    update_cycles=ckpt['optimizer_updates'],exact_resume=False))
maps=json.loads((OLD/'configs/development_layouts.json').read_text())
sealed=json.loads((OLD/'configs/sealed_final_layouts.json').read_text())
signatures={v['signature'] for group in [*maps.values(),sealed] for v in group.values()}
for file in Path('../3A-RandomLayout/evaluation').glob('org_50_*.json'):
    signatures.add(json.loads(file.read_text())['layout']['signature'])
compat=json.loads(Path('../3A-RandomLayout/evaluation/compatibility.json').read_text())
signatures.update(r['signature'] for r in compat['attempts'])
initialize(73501,cfg['torch_threads'])
m=Episodes()
new={}
try:
    for seed in range(735010400,735010600):
        env,obs=m.start(seed)
        state=layout(env,obs)
        assert state['signature'] not in signatures,seed
        signatures.add(state['signature'])
        maps['train'][str(seed)]=state
        new[str(seed)]=state
finally:
    m.close()
dump(Path('configs/development_layouts.json'),maps)
dump(Path('configs/extension_layouts.json'),new)
files=['audit.py','state.py','train_org.py','evaluate_org.py','org_adapter.py','env.sh','EXPERIMENT_PROTOCOL.md',
       'configs/protocol.json','configs/development_layouts.json','configs/extension_layouts.json',
       'demonstrations/manifest.json']
manifest=json.loads(Path('demonstrations/manifest.json').read_text())
for name,h in manifest['files'].items():
    assert digest(Path(name))==h,name
dump(Path('configs/locked_sha256.json'),{**manifest['files'],**{name:digest(Path(name)) for name in files}})
print('Locked 200 new layouts',flush=True)
