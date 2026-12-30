"""Verify the original development trajectory while recording each case video."""
import json
from pathlib import Path
import subprocess
import sys

from common import digest,dump,np
from matplotlib import pyplot as plt

root=Path('evaluation')
cases=json.loads((root/'video_selection.json').read_text())
points=list(dict.fromkeys(case['point'] for case in cases))
fig,axes=plt.subplots(len(points),3,figsize=(10,3.5*len(points)),squeeze=False,layout='constrained')
records=[]
for case in cases:
    point,seed=case['point'],case['seed']
    success=case['complete']
    kind='successful' if success else 'incomplete'
    ident=f'{point}_{seed}_{kind}'
    output=root/f'video_{ident}.json'
    movie=Path('videos')/f'{ident}.mp4'
    reference=root/f'seed_73501_{point:06d}.json'
    if point<20000:
        reference=Path('../3B-RandomLayout-DDPGBC')/reference
    original=next(r for r in json.loads(reference.read_text())['rows'] if r['seed']==seed)
    if not output.exists():
        model=f'checkpoints/seed_73501/step_{point:06d}.pt'
        args=[sys.executable,'-u','constraint_eval.py','trained',str(output),'--seed',str(seed),
              '--model',model,'--video',str(movie),'--label',f'3C {point} {kind}']
        with Path('logs',f'video_{ident}.log').open('w') as log:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    telemetry=json.loads(output.with_suffix('.constraints.json').read_text())
    assert len(telemetry)==51
    actual=json.loads(output.read_text())['rows'][0]
    assert original==actual,ident
    frames=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                 'stream=nb_frames','-of','csv=p=0',str(movie)]).decode().strip()
    assert frames=='51',ident
    records.append(dict(**case,record=str(output),video=str(movie),sha256=digest(movie),frames=51,trace_exact=True,
                        constraint_enumeration=str(output.with_suffix('.constraints.json'))))
    ax=axes[points.index(point)]
    trace=original['trace']
    goal=original['layout']['desired_goal']
    c='#008679' if success else '#a86537'
    label=f'{seed} {kind}'
    tip=(np.asarray([r['tip_world'] for r in trace])-goal)*200
    needle=(np.asarray([r['waypoint_world'] for r in trace])-goal)*200
    ax[0].plot(tip[:,0],tip[:,1],c=c,ls=':',label=f'{label}, tip')
    ax[0].plot(needle[:,0],needle[:,1],c=c,label=f'{label}, needle')
    ax[1].plot(range(1,51),[r['lift_mm'] for r in trace],c=c,label=label)
    ax[2].plot(range(1,51),[r['goal_mm'] for r in trace],c=c,label=label)
for point,ax in zip(points,axes):
    ax[0].set(title=f'{point:,} steps | XY paths',xlabel='X relative to goal (mm)',ylabel='Y relative to goal (mm)')
    ax[0].scatter(0,0,c='k',marker='+',label='Goal')
    ax[1].set(title='Needle elevation',xlabel='Control step',ylabel='Lift (mm)')
    ax[2].set(title='Original goal error',xlabel='Control step',ylabel='Error (mm)')
    for a in ax[1:]:a.axhline(5,ls=':',c='gray')
    for a in ax:
        a.legend(fontsize=7)
        a.grid(alpha=.18)
for ext in ('png','pdf'):fig.savefig(f'figures/representative_trajectories.{ext}',dpi=200,bbox_inches='tight')
dump(root/'video_verification.json',records)

checks=[]
for point in (20000,25000,30000):
    ref=json.loads((root/f'seed_73501_{point:06d}.json').read_text())
    row=max(ref['rows'],key=lambda e:(e['constraints_removed'],e['constraints_created']))
    seed=row['seed']
    path=root/f'constraint_probe_{point}_{seed}.json'
    logpath=Path('logs')/f'constraint_probe_{point}_{seed}.log'
    if not path.exists():
        cmd=[sys.executable,'-u','constraint_eval.py','trained',str(path),'--seed',str(seed),
             '--model',f'checkpoints/seed_73501/step_{point:06d}.pt']
        with logpath.open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert json.loads(path.read_text())['rows'][0]==row
    telemetry=path.with_suffix('.constraints.json')
    assert len(json.loads(telemetry.read_text()))==50
    checks.append(dict(point=point,seed=seed,removed=row['constraints_removed'],
                       warnings=logpath.read_text().count('removeConstraint failed'),trace_exact=True,
                       telemetry=str(telemetry)))
dump(root/'constraint_probe.json',checks)
with Path('FAILURE_ANALYSIS.md').open('a') as report:
    report.write('\n## 约束删除补充复核\n\n')
    for r in checks:
        report.write(f"- {r['point']:,} 步模型，种子 {r['seed']}，轨迹记录解除 {r['removed']} 次，重跑日志含 {r['warnings']} 条删除警告。逐步枚举的实际约束与任务记录一致。 [逐步枚举]({r['telemetry']})\n")
