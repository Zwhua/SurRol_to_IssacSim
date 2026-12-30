"""Compare the local snapshot against the upstream branch by Git blob ID."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

root=Path('../SurRoL_code/Benchmark/state_based/surrol')
base='https://api.github.com/repos/med-air/SurRoL/'
def get(url):
    with urlopen(Request(url,headers={'User-Agent':'SurRoL-reproduction-audit'}),timeout=12) as response:
        return json.load(response)
commit=get(base+'commits/SR-VPPV')['sha']
groups={'tasks':['needle_pick_RL.py','needle_pick_RL_2.py','needle_pick.py','needle_pick_org.py','psm_env_RL.py','psm_env_RL_2.py','psm_env.py','psm_env_full.py'],'gym':['__init__.py'],'robots':['psm.py','psm_RL.py']}
rows={}
for directory,names in groups.items():
    items=get(base+'contents/Benchmark/state_based/surrol/'+directory+'?ref='+commit)
    remote={i['name']:i['sha'] for i in items}
    for name in names:
        path=directory+'/'+name
        b=(root/path).read_bytes()
        h=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        rows[path]=dict(local=h,upstream=remote.get(name),identical=h==remote.get(name))
Path('evaluation/source_provenance.json').write_text(json.dumps(dict(commit=commit,files=rows),indent=2))
