# Unit exercise of PyBullet side only. No Isaac samples or synthetic transitions.
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
src=(D/'pick_learner.py').read_text(encoding='utf-8-sig')
src=src[:src.index("if '--prefill-check' in sys.argv:")].replace("out=D/('pick_preflight' if '--prefill-check' in sys.argv else 'pick_runs')/str(seed)","out=D/'pick_unit'/str(seed)")
assert "D/'pick_unit'" in src
exec(compile(src,str(D/'pick_learner.py'),'exec'))
try:
 assert smoke
 for ep in (1,2):
  z=run('B',seed*10000+ep-1,'train',ep)
  assert z['contact'].shape==(50,5)
 assert A['B'].n==80 and A['I'].n==0
 assert A['B'].agent.audit['critic']==160 and A['B'].agent.audit['bc_actor']==80
 assert A['B'].digest()!=A['I'].digest()
 print('Bullet unit OK',seed,A['B'].agent.audit)
finally:manager.close()
