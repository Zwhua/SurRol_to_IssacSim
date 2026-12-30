from pathlib import Path as P
import hashlib,json,csv,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def rows(f):return list(csv.DictReader(open(f+'.csv',encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for x in rows('EXPERIMENT_MANIFEST'):
 assert x['trace_sha256']==sha(P(x['file']))
for x in rows('reproducibility/history_check'):
 if x['status']!='match':
  assert hashlib.sha256(P(x['resolved']).read_bytes().replace('../毕业设计/'.encode(),b'../')).hexdigest()==x['historical']
for f in [*P().glob('*.docx'),*P().glob('*.xlsx'),*P('presentation').glob('*.pptx'),*P('presentation').glob('*.docx')]:
 assert zipfile.ZipFile(f).testzip() is None
g=rows('FINAL_RESULTS')+rows('evaluation_results/fixed_extra')
fig,ax=plt.subplots(figsize=(8,3.2))
for i,j in enumerate([0,2,4]):
 x=g[j];lo,hi=map(float,x['PRR95'].split('–'));v=float(x['PRR_pct'])
 ax.errorbar(v,2-i,xerr=[[v-lo],[hi-v]],fmt='o',color='#166693',lw=2.5,capsize=5)
 ax.text(v,2.14-i,'%.1f%%'%v,ha='center')
ax.set_yticks([0,1,2],['Fixed + perturbation (20)','Randomized Pick (200)','Reach (200)'])
ax.set_xlim(0,110);ax.set_ylim(-.5,2.55);ax.set_xlabel('PRR (%) with 95% paired bootstrap interval')
ax.grid(axis='x',alpha=.25);plt.tight_layout()
for ext in ('pdf','png','svg'):plt.savefig('figures/18_PRR_interval.'+ext,dpi=220)
for x in g:
 assert int(x['both'])+int(x['lost'])==int(x['B'])
 assert int(x['both'])+int(x['gained'])==int(x['I'])
 assert int(x['n'])==sum(int(x[k]) for k in ['both','lost','gained','neither'])
print('Validated',len(rows('EXPERIMENT_MANIFEST')),'episodes and',len(rows('evaluation_results/train')),'training runs')
