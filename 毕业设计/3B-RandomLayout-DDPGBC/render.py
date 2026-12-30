"""Rerun representative archived rollouts and verify their physical traces."""
import json
from pathlib import Path
import subprocess
import sys

import org_adapter
from common import np, digest, dump
from matplotlib import pyplot as plt

root=Path('evaluation')
cases=json.loads((root/'video_selection.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(10,3.4),layout='constrained')
verified=[]
for i,case in enumerate(cases):
    source,seed=case['source'],case['seed']
    kind='successful' if case['complete'] else 'incomplete'
    ident=f'{source.lower()}_{seed}_{kind}'
    output=root/f'video_{ident}.json'
    movie=Path('videos')/f'{ident}.mp4'
    original_file=root/(f'seed_73501_{int(source):06d}.json' if source.isdigit() else f'baseline_{source.lower()}.json')
    original=next(row for row in json.loads(original_file.read_text())['rows'] if row['seed']==seed)
    cmd=[sys.executable,'-u','evaluate_org.py','trained' if source.isdigit() else source.lower(),
         str(output),'--seed',str(seed),'--video',str(movie),'--label',f'3B {source} {kind}']
    if source.isdigit():cmd.extend(['--model',f'checkpoints/seed_73501/step_{int(source):06d}.pt'])
    if not output.exists():
        with Path('logs',f'video_{ident}.log').open('w') as logfile:
            subprocess.run(cmd,stdout=logfile,stderr=subprocess.STDOUT,check=True)
    observed=json.loads(output.read_text())['rows'][0]
    assert observed==original,ident
    frames=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                 'stream=nb_frames','-of','csv=p=0',str(movie)]).decode().strip()
    assert frames=='51',ident
    trace=original['trace']
    point=original['layout']['desired_goal']
    color=['#007a75','#a35735'][i]
    tip=(np.asarray([r['tip_world'] for r in trace])-point)*200
    needle=(np.asarray([r['waypoint_world'] for r in trace])-point)*200
    axes[0].plot(tip[:,0],tip[:,1],c=color,ls=':',label=f'{source} {seed} tip')
    axes[0].plot(needle[:,0],needle[:,1],c=color,label=f'{source} {seed} needle')
    axes[1].plot(range(1,51),[r['lift_mm'] for r in trace],c=color,label=f'{source} {seed}')
    axes[2].plot(range(1,51),[r['goal_mm'] for r in trace],c=color,label=f'{source} {seed}')
    verified.append(dict(**case,record=str(output),video=str(movie),sha256=digest(movie),frames=51,trace_exact=True))
axes[0].set(xlabel='X relative to goal (mm)',ylabel='Y relative to goal (mm)',title='Tip and needle paths')
axes[0].scatter(0,0,c='k',marker='+',label='Goal')
axes[0].set_aspect('equal',adjustable='datalim')
axes[1].set(xlabel='Control step',ylabel='Needle lift (mm)',title='Lift and hold')
axes[2].set(xlabel='Control step',ylabel='Goal error (mm)',title='Target accuracy')
for ax in axes[1:]:ax.axhline(5,ls=':',c='gray')
for ax in axes:
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
for ext in ('png','pdf'):fig.savefig(f'figures/representative_trajectories.{ext}',dpi=200,bbox_inches='tight')
dump(root/'video_verification.json',verified)
