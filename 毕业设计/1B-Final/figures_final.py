"""Create publication figures from archived measurements."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT=Path('figures')
COLORS=('#1b6c87','#00836b','#a05d23')
BASE='#7b818a'


def save(fig, name):
    fig.savefig(OUT/(name+'.png'),dpi=240,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)


def learning(experiments, selection, diagnostic):
    fig, ax=plt.subplots(1,2,figsize=(10.6,4.2),layout='constrained')
    aggregated=[]
    for color,(seed,(_, episodes)) in zip(COLORS,experiments.items()):
        returns=np.asarray([r['episode_return'] for r in episodes])
        smooth=np.convolve(returns,np.ones(20)/20,mode='valid')
        steps=np.array([r['step'] for r in episodes])[19:]
        aggregated.append(smooth)
        ax[0].plot(steps,smooth,color=color,label=seed)
        val=selection['models'][seed]['validation']
        ax[1].plot([int(step) for step in val],[100*d['final_success']/d['trials'] for d in val.values()],
                   color=color,label=seed,marker='o',alpha=.85)
    ax[0].set(ylabel='Original-goal return (20-episode mean)',title='Training return by seed')
    ax[1].set(ylabel='Validation endpoint success (%)',title='Fixed validation layouts',ylim=(-3,104))
    for panel in ax:
        panel.set_xlabel('Training environment steps')
        panel.legend(title='Training seed')
        panel.grid(alpha=.22)
    save(fig,'learning_by_seed')

    a=np.asarray(aggregated)
    avg=a.mean(axis=0)
    std=a.std(axis=0,ddof=1)
    fig,ax=plt.subplots(figsize=(7.2,4.1),layout='constrained')
    ax.plot(steps,avg,color=COLORS[0],label='Mean of three seeds')
    ax.fill_between(steps,avg-std,avg+std,color=COLORS[0],alpha=.18,label='±1 seed SD')
    ax.set(xlabel='Training environment steps',ylabel='20-episode mean return',title='Original-goal training return')
    ax.grid(alpha=.22)
    ax.legend()
    save(fig,'learning_mean_variability')

    fig,ax=plt.subplots(1,2,figsize=(9.8,4.0),layout='constrained')
    for key,label,color in [('pure_validation','DDPG',BASE),('her_validation','DDPG + HER',COLORS[1])]:
        series=diagnostic[key]
        steps=[int(step) for step in series]
        ax[0].plot(steps,[v['final_success']/30*100 for v in series.values()],marker='o',label=label,color=color)
        ax[1].plot(steps,[v['median_final_mm'] for v in series.values()],marker='o',label=label,color=color)
    ax[0].set(ylabel='Validation endpoint success (%)',ylim=(-3,104),title='Seed 71251 diagnostic')
    ax[1].set(ylabel='Median endpoint error (mm)',title='Seed 71251 diagnostic')
    ax[1].axhline(5,color='black',linestyle=':',label='5 mm threshold')
    for panel in ax:
        panel.set_xlabel('Training environment steps')
        panel.grid(alpha=.22)
        panel.legend()
    save(fig,'historical_diagnostics')


def test_plots(tests, metrics, seeds):
    labels=['Random','Oracle']+[f'Initial\n{s}' for s in seeds]+[f'HER\n{s}' for s in seeds]
    keys=['random','oracle']+[f'untrained_{s}' for s in seeds]+[f'trained_{s}' for s in seeds]
    colors=[BASE,'#454d5b']+[BASE]*3+list(COLORS)
    x=np.arange(len(keys))
    p=np.array([metrics[k]['final_success'] for k in keys])
    ci=np.array([metrics[k]['wilson95'] for k in keys])*100
    fig,ax=plt.subplots(figsize=(9.2,4.2),layout='constrained')
    ax.bar(x,p,color=colors)
    ax.errorbar(x,p,yerr=np.maximum(np.array([p-ci[:,0],ci[:,1]-p]),0),fmt='none',capsize=4,color='#232a33')
    ax.set(xticks=x,xticklabels=labels,ylabel='Endpoint successes / 100',ylim=(0,110),
           title='Held-out NeedleReach layouts · Wilson 95% intervals')
    ax.grid(axis='y',alpha=.22)
    save(fig,'test_success_comparison')

    fig,ax=plt.subplots(figsize=(9.2,4.2),layout='constrained')
    boxes=ax.boxplot([[r['final_error_mm'] for r in tests[k]['rows']] for k in keys],
                     patch_artist=True,labels=labels,medianprops={'color':'#161616'})
    for patch,color in zip(boxes['boxes'],colors):
        patch.set_facecolor(color)
        patch.set_alpha(.55)
    ax.axhline(5,color='black',linestyle=':',label='5 mm threshold')
    ax.set(ylabel='Endpoint error (physical mm)',title='Test endpoint error distributions')
    ax.legend()
    ax.grid(axis='y',alpha=.22)
    save(fig,'test_final_error_distribution')

    fig,ax=plt.subplots(figsize=(6.5,4.1),layout='constrained')
    x=np.arange(len(seeds))
    end=[metrics[f'trained_{s}']['final_success'] for s in seeds]
    hold=[metrics[f'trained_{s}']['hold_last5'] for s in seeds]
    ax.bar(x-.18,end,width=.35,color=COLORS[0],label='Endpoint success')
    ax.bar(x+.18,hold,width=.35,color=COLORS[1],label='All of last five steps')
    ax.set(xticks=x,xticklabels=seeds,ylim=(0,111),ylabel='Successful episodes / 100',
           xlabel='Training seed',title='Endpoint success and final stability')
    ax.legend(loc='lower center')
    ax.grid(axis='y',alpha=.22)
    save(fig,'test_success_and_hold')


def trajectory(tests, evidence):
    seed=evidence['matched_layout']
    member=evidence['matched_member']
    selected=[(f'DDPG + HER {member}',f'trained_{member}',COLORS[1]),
              ('Scripted Oracle','oracle',COLORS[0]),('Random','random',BASE),
              ('Initial Actor',f'untrained_{member}',COLORS[2])]
    fig,ax=plt.subplots(1,2,figsize=(10.2,4.2),layout='constrained')
    for label,key,color in selected:
        row=next(r for r in tests[key]['rows'] if r['seed']==seed)
        points=[row['layout']['achieved_goal']]+[t['tip_world'] for t in row['trace']]
        mm=(np.asarray(points)-row['layout']['desired_goal'])*200
        for panel, vertical, height in ((ax[0],1,'Y'),(ax[1],2,'Z')):
            panel.plot(mm[:,0],mm[:,vertical],label=label,color=color,linewidth=1.25)
            panel.scatter(mm[-1,0],mm[-1,vertical],color=color,s=20)
            panel.set(xlabel='X relative to target (mm)',ylabel=f'{height} relative to target (mm)')
    for panel in ax:
        panel.scatter(0,0,marker='+',color='black',s=75,label='Target')
        panel.add_patch(plt.Circle((0,0),5,fill=False,linestyle=':',edgecolor='black'))
        panel.set_aspect('equal',adjustable='datalim')
        panel.grid(alpha=.22)
    ax[0].legend(fontsize=8)
    fig.suptitle(f'End-effector trajectory · sealed test layout {seed}')
    save(fig,'test_end_effector_trajectory')
