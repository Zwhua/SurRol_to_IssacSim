from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parent
files=[D/n for n in ['kit.py','native_env.py','isaac.ps1','psm.usdc','demos.ps1']]
for folder in ('assets','environments'):
 files.extend(p for p in (D/folder).rglob('*') if p.is_file() and p.suffix!='.pyc')
out={p.relative_to(D).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(D/'kit_manifest.json').write_text(json.dumps(out,sort_keys=True,indent=1))
