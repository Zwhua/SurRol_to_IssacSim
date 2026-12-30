from pathlib import Path
import numpy as np
from dual_her_check import check_draws
import sys
D=Path(__file__).resolve().parent
src=(D/'pick_learner.py').read_text(encoding='utf-8-sig')
src=src[:src.index("if '--prefill-check' in sys.argv:")].replace("out=D/('pick_preflight' if '--prefill-check' in sys.argv else 'pick_runs')/str(seed)","out=D/'pick_unit'/str(seed)")
assert "D/'pick_unit'" in src
exec(compile(src,str(D/'pick_learner.py'),'exec'))
try:
 assert smoke
 online=[run('B',seed*10000+ep-1,'train',ep) for ep in (1,2)]
 tape=np.stack([r for r in A['B'].sampler.records if len(r)==128])
 with np.load(stage/'demonstrations/oracle_numeric_transitions.npz') as z:
  print(seed,check_draws(tape,z,online,0))
  tape[0,0,3]=-1-tape[0,0,3]
  try:check_draws(tape,z,online,0)
  except AssertionError:print('tampered reward rejected')
  else:raise RuntimeError('undetected change')
finally:manager.close()
