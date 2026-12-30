"""Plot measured learning, fixed-layout repetitions and physical trajectories."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from instrument import STAGES
from verify_train import lines

COLORS=('#196b86','#00836d','#a05623')
BASE='#858c98'


def save(fig,name):
    fig.savefig(Path('figures')/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(Path('figures')/(name+'.png'),dpi=240,bbox_inches='tight')
    plt.close(fig)


def learning(train):
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.0),layout='constrained')
    for (seed,d),color in zip(train.items(),COLORS):
        timeline=lines(f'logs/seed_{seed}/episodes.jsonl')
        w=20
        steps=[e['step'] for e in timeline[w-1:]]
        avg_return=np.convolve([r['episode_return'] for r in timeline],np.ones(w)/w,mode='valid')
        avg_grasp=np.convolve([r['stages']['grasped'] for r in timeline],np.ones(w)/w,mode='valid')
        axes[0,0].plot(steps,avg_return,color=color,label=seed)
        axes[0,1].plot(steps,avg_grasp*100,color=color,label=seed)
        valid=d['validation']
        x=[int(i) for i in valid]
        axes[1,0].plot(x,[v['final_native']/30*100 for v in valid.values()],color=color,label=seed,marker='o')
        axes[1,1].plot(x,[v['stage_counts']['stable']/30*100 for v in valid.values()],color=color,label=seed,marker='o')
    titles=('Native training return','Physical grasp during training','Validation native endpoint','Validation full hold')
    labels=('20-episode rolling return','20-episode rolling proportion (%)','Fixed-layout repetitions (%)','Fixed-layout repetitions (%)')
    for a,t,l in zip(axes.flat,titles,labels):
        a.set(xlabel='Online environment steps',ylabel=l,title=t)
        a.grid(alpha=.2)
        a.legend(title='Training seed',fontsize=8)
    save(fig,'training_learning_curves')


def order(tests):
    return [k for k in ('random','oracle','bc','ddpg','her') if k in tests]+[k for k in tests if k.startswith('initial_')]+[k for k in tests if k.startswith('ddpgbc_')]


def label(k):
    names={'random':'Random','oracle':'Oracle','bc':'BC-only','ddpg':'DDPG','her':'DDPG + HER'}
    if k in names:return names[k]
    prefix,member=k.split('_')
    return ('Initial' if prefix=='initial' else 'DDPGBC')+' '+member


def fixed_results(tests):
    keys=order(tests)
    x=np.arange(len(keys))
    labels=[label(k).replace(' 724','\n724') for k in keys]
    colors=[COLORS[0] if k.startswith('ddpgbc_') else BASE for k in keys]
    fig,a=plt.subplots(figsize=(11.2,4.4),layout='constrained')
    values=[tests[k]['stage_counts']['stable'] for k in keys]
    a.bar(x,values,color=colors)
    a.axhline(90,color='#b0741e',linestyle=':',label='Formal learned-model criterion')
    for i,v in enumerate(values):a.text(i,v+2,str(v),ha='center',fontsize=9)
    a.set(xticks=x,xticklabels=labels,ylim=(0,110),title='Full grasp + goal hold',ylabel='Successful repetitions out of 100')
    a.legend(fontsize=8)
    a.grid(axis='y',alpha=.2)
    save(fig,'formal_success_comparison')

    phases=['Approach','Alignment','Bilateral\nclose','Grasp','Lift','Native\nendpoint','Grasp\nand goal','Full hold']
    states=[]
    for k in keys:
        d=tests[k]
        s=d['stage_counts']
        states.append([s[p] for p in STAGES[:5]]+[d['final_native'],s['grasp_then_goal'],s['stable']])
    matrix=np.asarray(states)
    fig,a=plt.subplots(figsize=(10.8,5.7),layout='constrained')
    im=a.imshow(matrix,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
    a.set(xticks=np.arange(8),xticklabels=phases,yticks=x,yticklabels=[label(k) for k in keys],
          title='Stage completion in the shared fixed layout')
    for i,j in np.ndindex(matrix.shape):
        a.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=9,color='white' if matrix[i,j]>65 else '#182330')
    fig.colorbar(im,ax=a,label='Repetitions out of 100')
    save(fig,'stage_completion')

    fig,a=plt.subplots(figsize=(11.2,4.4),layout='constrained')
    b=a.boxplot([[r['final_mm'] for r in tests[k]['rows']] for k in keys],labels=labels,patch_artist=True)
    for box,c in zip(b['boxes'],colors):
        box.set_facecolor(c)
        box.set_alpha(.65)
    a.axhline(5,color='#b0741e',linestyle=':',label='Native 5 mm threshold')
    a.set(ylabel='Endpoint needle error (mm)',title='Endpoint errors across fixed-layout repetitions')
    a.legend()
    a.grid(axis='y',alpha=.2)
    save(fig,'final_error_comparison')


def trajectory(tests,pair):
    fig,axes=plt.subplots(1,3,figsize=(12.4,4.2),layout='constrained')
    for key,color in [('bc',COLORS[2]),(pair['case'],COLORS[0])]:
        r=next(r for r in tests[key]['rows'] if r['seed']==pair['seed'])
        trace=r['trace']
        target=np.array(r['layout']['desired_goal'])
        tip=(np.array([q['tip_world'] for q in trace])-target)*200
        needle=(np.array([q['waypoint_world'] for q in trace])-target)*200
        step=[q['step'] for q in trace]
        name=label(key)
        axes[0].plot(tip[:,0],tip[:,1],color=color,label=name+' tip')
        axes[0].plot(needle[:,0],needle[:,1],color=color,linestyle=':',label=name+' needle mark')
        axes[1].plot(step,needle[:,2],color=color,label=name)
        axes[2].plot(step,[z['goal_mm'] for z in trace],color=color,label=name)
        grasp=r['first']['grasped']
        if grasp:
            for panel in axes[1:]:panel.axvline(grasp,color=color,alpha=.42,linestyle='--')
    axes[0].scatter(0,0,marker='+',c='black',label='Goal')
    axes[0].set(xlabel='X relative to goal (mm)',ylabel='Y relative to goal (mm)',title='Tip and needle paths')
    axes[0].set_aspect('equal',adjustable='datalim')
    axes[1].axhline(0,color='grey',linestyle=':')
    axes[1].set(xlabel='Control step',ylabel='Z relative to goal height (mm)',title='Needle lift and first grasp')
    axes[2].axhline(5,color='grey',linestyle=':',label='Native threshold')
    axes[2].set(xlabel='Control step',ylabel='Needle goal error (mm)',title='Goal convergence')
    for a in axes:
        a.legend(fontsize=7)
        a.grid(alpha=.22)
    fig.suptitle(f'BC-only and DDPGBC on matched reset {pair["seed"]}')
    save(fig,'bc_ddpgbc_trajectory')
