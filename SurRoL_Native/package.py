from pathlib import Path
import shutil,hashlib,json,zipfile
D=Path(__file__).resolve().parent
out=D/'IsaacNative'
out.mkdir(exist_ok=True)
files='native_env.py demos.ps1 extensions.py collect.ps1 standalone.py standalone.ps1 evaluate_local.py gauze.py peg.py psm.usdc random.json fixed.json reach.json peg.json gauze.json replay_native.py replay.ps1 verified.csv 使用说明.md'.split()
for name in files:shutil.copy2(D/name,out/name)
for folder in ['models','framework','environments','assets','demo/I','extra_assets/block','extra_assets/peg_board']:
 for p in (D/folder).rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':
   rel=p.relative_to(D);(out/rel).parent.mkdir(parents=True,exist_ok=True)
   shutil.copy2(p,out/rel)
files=[p for p in out.rglob('*') if p.is_file() and p.name!='SHA256.json' and p.relative_to(out).parts[0] not in ('recheck','standalone') and p.suffix not in ('.log','.pyc')]
manifest={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(out/'SHA256.json').write_text(json.dumps(manifest,indent=1))
with zipfile.ZipFile(D/'IsaacNative.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in files+[out/'SHA256.json']:z.write(p,p.relative_to(D))
with zipfile.ZipFile(D/'IsaacNative.zip') as z:assert z.testzip() is None
print(len(files),(D/'IsaacNative.zip').stat().st_size)
