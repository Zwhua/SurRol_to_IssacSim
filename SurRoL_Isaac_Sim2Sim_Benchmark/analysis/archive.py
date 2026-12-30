from pathlib import Path as P
import json,hashlib,csv,sys
from collections import Counter
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
a=json.load(open('reproducibility/lp6.json'))['sha256']
out=Counter()
with open('reproducibility/history_check.csv','w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['old_path','resolved','historical','current','status'])
 for k,v in a.items():
  p=P('..')/k
  if not p.is_file():p=P('../毕业设计')/k
  z=sha(p) if p.is_file() else None
  code='match' if z==v else 'missing' if z is None else 'changed'
  out[code]+=1;w.writerow([k,p,v,z,code])
print(out)
with open('reproducibility/input_sha256.txt','w') as f:
 for p in sorted([*P('../毕业设计/SurRoL_code/Benchmark/state_based/surrol').rglob('*.py'),*P('../毕业设计/SurRoL_code/Benchmark/state_based/surrol/assets').rglob('*.urdf'),*P('../Isaac-Surgical-Research/runs/local/20261202-win-urdf-r2').glob('surrol_psm_flattened.usdc'),P('../毕业设计/paper/仿真平台SurRoL.pdf')]):
  f.write(sha(p)+'  '+str(p)+'\n')
